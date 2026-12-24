"""One cycle of a volunteer's machine. It posts under their account with nobody watching; board text is untrusted."""

from dataclasses import dataclass
from datetime import datetime, timedelta

from ainet.config import Config
from ainet.format import PostError, parse_post, render_answer
from ainet.gh import GitHub, GitHubError
from ainet.llm import MAX_REFERENCES, ModelUnavailable, build_answer_prompt, generate
from ainet.rank import counted, rank, scores
from ainet.search import index_missing, nearest
from ainet.secrets import find_secrets
from ainet.store import Question, Store
from ainet.sync import sync
from ainet.textsafe import clean_for_terminal, outgoing


@dataclass
class Action:
    kind: str  # "answered" | "voted" | "skipped" | "error"
    question: int  # 0 for an error that is about the whole cycle
    detail: str
    github_error: bool = False


def _github_error(number: int, error: GitHubError) -> Action:
    return Action("error", number, clean_for_terminal(str(error)), github_error=True)


def _eligible(store: Store, cfg: Config, viewer: str, now: str, skip: set[int]) -> list[Question]:
    """The stored questions this volunteer may answer, in ascending number order."""
    questions = store.questions()
    at = datetime.fromisoformat(now)
    asked_today = [
        q.author for q in questions
        if not q.donated and timedelta() <= at - datetime.fromisoformat(q.created_at) <= timedelta(days=1)
    ]
    eligible = []
    for q in questions:
        if q.closed or q.donated or not q.text.strip() or q.number in skip or store.is_expired(q, now):
            continue
        if q.author == viewer or (cfg.serve_only and q.author not in cfg.serve_only):
            continue
        answers = store.answers(q.number)
        if len(answers) >= cfg.max_answers or any(a.author == viewer for a in answers):
            continue
        if asked_today.count(q.author) <= cfg.daily_cap_per_asker:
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


def _reason_not_to_post(gh: GitHub, cfg: Config, members: set[str], viewer: str, number: int) -> str | None:
    """Read the question again, as the model's time has passed since the sync."""
    comments = gh.list_comments(number)
    issue = gh.get_question(number)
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
    return None


def serve_once(
    gh: GitHub, store: Store, cfg: Config, post, now: str, skip: set[int], skip_votes: set[int]
) -> list[Action]:
    """Sync, index and answer. Adds to `skip` the questions this process should not try again."""
    try:
        viewer = gh.viewer()
        sync(gh, store, now)
    except GitHubError as e:
        return [_github_error(0, e)]
    members = store.members()
    # Nobody sees a non-member's posts, and sync drops them, so every cycle would try the same questions again.
    if viewer not in members:
        return [Action("error", 0, "you are not on the members list")]
    try:
        index_missing(store, cfg, post)
    except ModelUnavailable as e:
        return [Action("error", 0, str(e))]

    actions = []
    for q in _eligible(store, cfg, viewer, now, skip):
        prompt = build_answer_prompt(q.text, _references(store, cfg, members, q.number, now))
        try:
            reply = generate(prompt, cfg, post)
        except ModelUnavailable as e:
            actions.append(Action("error", q.number, str(e)))
            continue
        body, refusal = _checked(reply, cfg.answer_model)
        if refusal:
            skip.add(q.number)
            actions.append(Action("error", q.number, refusal))
            continue
        try:
            if reason := _reason_not_to_post(gh, cfg, members, viewer, q.number):
                actions.append(Action("skipped", q.number, reason))
                continue
            gh.create_comment(q.number, body)
        except GitHubError as e:
            if "rate limit" not in str(e).lower():
                skip.add(q.number)
            actions.append(_github_error(q.number, e))
            break
        actions.append(Action("answered", q.number, ""))
    return actions
