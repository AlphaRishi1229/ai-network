"""One cycle of a volunteer's machine. It posts under their account with nobody watching; board text is untrusted."""

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from ainet.config import Config
from ainet.format import PostError, parse_post, render_answer
from ainet.gh import GitHub, GitHubError
from ainet.llm import MAX_REFERENCES, ModelUnavailable, build_answer_prompt, generate
from ainet.rank import counted, rank, scores
from ainet.search import index_missing, nearest
from ainet.secrets import find_secrets
from ainet.store import Question, Store
from ainet.sync import expires_days, sync
from ainet.textsafe import clean_for_terminal, outgoing

COOLDOWN_HOURS = 6


@dataclass
class Action:
    kind: str  # "answered" | "voted" | "skipped" | "error"
    question: int  # 0 for an error that is about the whole cycle
    detail: str
    github_error: bool = False


@dataclass
class ServeState:
    """What one `serve` process remembers between cycles. Nothing on the board can change it."""

    retry_after: dict[int, str] = field(default_factory=dict)  # by question, when to embed or answer it again
    vote_retry_after: dict[int, str] = field(default_factory=dict)  # the same for voting
    spent: dict[str, list[str]] = field(default_factory=dict)  # by author, when each generation was started


def _github_error(number: int, error: GitHubError) -> Action:
    return Action("error", number, clean_for_terminal(str(error)), github_error=True)


def _cool(state: ServeState, number: int, now: str) -> None:
    """Leave the question alone for a while."""
    until = datetime.fromisoformat(now) + timedelta(hours=COOLDOWN_HOURS)
    state.retry_after[number] = until.strftime("%Y-%m-%dT%H:%M:%SZ")


def _failure_policy(error: ModelUnavailable) -> tuple[bool, bool, bool]:
    """For a failed generation: whether to cool the question, end the cycle and refund the asker."""
    server_gone = error.kind in ("unreachable", "missing-model")  # no fault of the question's
    return not server_gone, not error.per_input, server_gone


def _under_cap(state: ServeState, cfg: Config, author: str, now: str) -> bool:
    """Whether another generation may be spent on this author. Forgets the ones more than a day old."""
    cutoff = datetime.fromisoformat(now) - timedelta(days=1)
    state.spent[author] = [t for t in state.spent.get(author, []) if datetime.fromisoformat(t) >= cutoff]
    return len(state.spent[author]) < cfg.daily_cap_per_asker


def _eligible(store: Store, cfg: Config, viewer: str, now: str, state: ServeState) -> list[Question]:
    """The stored questions this volunteer may answer, in ascending number order."""
    vectors = store.embeddings(cfg.embed_model)
    eligible = []
    for q in store.questions():
        if q.closed or q.donated or not q.text.strip() or store.is_expired(q, now):
            continue
        if q.number in state.retry_after or q.number not in vectors:
            continue
        if q.author == viewer or (cfg.serve_only and q.author not in cfg.serve_only):
            continue
        answers = store.answers(q.number)
        if len(answers) >= cfg.max_answers or any(a.author == viewer for a in answers):
            continue
        if _under_cap(state, cfg, q.author, now):
            eligible.append(q)
    return eligible


def _references(store: Store, cfg: Config, members: set[str], number: int, now: str) -> list[tuple[str, str]]:
    """(question, best answer) of similar questions whose best answer people have not marked down."""
    vec = store.embeddings(cfg.embed_model)[number]
    references = []
    for other, _ in nearest(vec, store, cfg, now, k=10, exclude=number):
        answers = store.answers(other)
        if not answers:
            continue
        reactions = [r for a in answers for r in store.reactions(a.comment_id)]
        best = rank(answers, reactions, members)[0]
        if scores(best, counted(answers, reactions, members))[0] >= 0:
            references.append((store.question(other).text, best.text))
    return references[:MAX_REFERENCES]


def _checked(reply: str, model: str) -> tuple[str, str]:
    """(body to post, "") for the model's text, or ("", why it must not be posted)."""
    text = outgoing(reply)
    if not text.strip():
        return "", "empty answer"
    if find_secrets(text):
        return "", "answer withheld: it looked like a secret"
    try:
        return render_answer(text, model=model, sources=[], donated=False), ""
    except PostError:
        return "", "answer withheld: too many backticks in a row"


def _reason_not_to_post(
    gh: GitHub, store: Store, cfg: Config, members: set[str], viewer: str, question: Question, now: str
) -> str | None:
    """Read the question again, as the model's time has passed since the sync."""
    comments = gh.list_comments(question.number)
    issue = gh.get_question(question.number)
    authors = [
        c["user"]["login"].lower() for c in comments
        if c["user"] and c["user"]["login"].lower() in members
        and (post := parse_post(c["body"])) and post.kind == "answer"
    ]
    if viewer in authors:
        return "you have already answered it"
    if len(authors) >= cfg.max_answers:
        return "it has enough answers"
    if issue["state"] != "open":
        return "it is closed"
    post = parse_post(issue["body"])
    if post is None or post.kind != "question":
        return "it is no longer a question"
    if post.fields.get("donated") == "true":
        return "it is now donated"
    current = replace(question, expires_days=expires_days(post.fields.get("expires-days", "")))
    if store.is_expired(current, now):
        return "it has expired"
    return None


def serve_once(gh: GitHub, store: Store, cfg: Config, post, now: str, state: ServeState) -> list[Action]:
    """Sync, index and answer, updating `state`."""
    try:
        viewer = gh.viewer()
        sync(gh, store, now)
    except GitHubError as e:
        return [_github_error(0, e)]
    members = store.members()
    # Nobody sees a non-member's posts, and sync drops them, so every cycle would try the same questions again.
    if viewer not in members:
        return [Action("error", 0, "you are not on the members list")]
    state.retry_after = {n: until for n, until in state.retry_after.items() if until > now}
    cooling = set(state.retry_after)
    failed, trouble = set(cooling), None
    try:
        index_missing(store, cfg, post, failed)
    except ModelUnavailable as e:
        trouble = e
    actions = []
    for number in sorted(failed - cooling):
        _cool(state, number, now)
        actions.append(Action("error", number, "could not be embedded; will be retried later"))
    if trouble:
        return [*actions, Action("error", 0, str(trouble))]

    for q in _eligible(store, cfg, viewer, now, state):
        if not _under_cap(state, cfg, q.author, now):  # used up by an earlier question in this cycle
            continue
        prompt = build_answer_prompt(q.text, _references(store, cfg, members, q.number, now))
        state.spent[q.author].append(now)
        try:
            reply = generate(prompt, cfg, post)
        except ModelUnavailable as e:
            cool, end, refund = _failure_policy(e)
            if refund:
                state.spent[q.author].pop()  # the entry appended just above
            if cool:
                _cool(state, q.number, now)
            actions.append(Action("error", q.number if cool else 0, str(e)))
            if end:
                break
            continue
        body, refusal = _checked(reply, cfg.answer_model)
        if refusal:
            _cool(state, q.number, now)
            actions.append(Action("error", q.number, refusal))
            continue
        try:
            if reason := _reason_not_to_post(gh, store, cfg, members, viewer, q, now):
                _cool(state, q.number, now)
                actions.append(Action("skipped", q.number, reason))
                continue
            gh.create_comment(q.number, body)
        except GitHubError as e:
            if "rate limit" not in str(e).lower():
                _cool(state, q.number, now)
            actions.append(_github_error(q.number, e))
            break
        actions.append(Action("answered", q.number, ""))
    return actions
