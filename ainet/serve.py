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

PROBE_PROMPT = "Reply with the single word: ok"  # fixed, so no member has a say in whether it works


@dataclass
class Action:
    kind: str  # "answered" | "voted" | "skipped" | "error"
    question: int  # 0 for an error that is about the whole cycle
    detail: str
    github_error: bool = False


@dataclass
class ServeState:
    """What one `serve` process remembers between cycles. Nothing on the board can change it."""

    skip: set[int] = field(default_factory=set)  # questions not to try again
    skip_votes: set[int] = field(default_factory=set)
    strikes: dict[int, int] = field(default_factory=dict)  # by question
    spent: dict[str, list[str]] = field(default_factory=dict)  # by author, when each generation was started
    unembeddable: set[int] = field(default_factory=set)


def _github_error(number: int, error: GitHubError) -> Action:
    return Action("error", number, clean_for_terminal(str(error)), github_error=True)


def _set_aside(state: ServeState, known: set[int]) -> list[Action]:
    """One report for each question that indexing has just given up on."""
    return [Action("error", n, "could not be embedded; set aside") for n in sorted(state.unembeddable - known)]


def _server_trouble(error: ModelUnavailable, model_works: bool, cfg: Config, post) -> ModelUnavailable | None:
    """The failure that shows the server is in trouble, or None if the question is the suspect."""
    if error.kind in ("unreachable", "missing-model"):
        return error
    if error.per_input and not model_works:
        try:
            generate(PROBE_PROMPT, cfg, post)
        except ModelUnavailable as probe_error:
            return probe_error
    return None


def _under_cap(state: ServeState, cfg: Config, author: str, now: str) -> bool:
    """Whether another generation may be spent on this author. Forgets the ones more than a day old."""
    cutoff = datetime.fromisoformat(now) - timedelta(days=1)
    state.spent[author] = [t for t in state.spent.get(author, []) if datetime.fromisoformat(t) >= cutoff]
    return len(state.spent[author]) < cfg.daily_cap_per_asker


def _strike(state: ServeState, number: int) -> None:
    """Two generations for one question that led to no post, and it is left alone."""
    state.strikes[number] = state.strikes.get(number, 0) + 1
    if state.strikes[number] >= 2:
        state.skip.add(number)


def _eligible(store: Store, cfg: Config, viewer: str, now: str, state: ServeState) -> list[Question]:
    """The stored questions this volunteer may answer, in ascending number order."""
    vectors = store.embeddings(cfg.embed_model)
    eligible = []
    for q in store.questions():
        if q.closed or q.donated or not q.text.strip() or store.is_expired(q, now):
            continue
        if q.number in state.skip or q.number not in vectors:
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
    known = set(state.unembeddable)
    try:
        index_missing(store, cfg, post, state.unembeddable)
    except ModelUnavailable as e:
        return [*_set_aside(state, known), Action("error", 0, str(e))]

    actions = _set_aside(state, known)
    model_works = False  # a generation has succeeded in this cycle
    for q in _eligible(store, cfg, viewer, now, state):
        if not _under_cap(state, cfg, q.author, now):  # used up by an earlier question in this cycle
            continue
        prompt = build_answer_prompt(q.text, _references(store, cfg, members, q.number, now))
        state.spent[q.author].append(now)
        try:
            reply = generate(prompt, cfg, post)
        except ModelUnavailable as e:
            if trouble := _server_trouble(e, model_works, cfg, post):
                state.spent[q.author].pop()
                actions.append(Action("error", 0, str(trouble)))
                break
            model_works = model_works or e.per_input  # it already had, or the probe just did
            _strike(state, q.number)
            actions.append(Action("error", q.number, str(e)))
            continue
        model_works = True
        body, refusal = _checked(reply, cfg.answer_model)
        if refusal:
            state.skip.add(q.number)
            actions.append(Action("error", q.number, refusal))
            continue
        try:
            if reason := _reason_not_to_post(gh, store, cfg, members, viewer, q, now):
                _strike(state, q.number)
                actions.append(Action("skipped", q.number, reason))
                continue
            gh.create_comment(q.number, body)
        except GitHubError as e:
            if "rate limit" not in str(e).lower():
                state.skip.add(q.number)
            actions.append(_github_error(q.number, e))
            break
        actions.append(Action("answered", q.number, ""))
    return actions
