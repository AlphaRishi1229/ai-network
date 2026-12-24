"""One cycle of a volunteer's machine. It posts under their account with nobody watching; board text is untrusted."""

import itertools
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import TextIO

from ainet.config import Config
from ainet.format import PostError, parse_post, render_answer
from ainet.gh import GitHub, GitHubError
from ainet.llm import (
    MAX_REFERENCES, ModelUnavailable, build_answer_prompt, build_vote_prompt, generate, generate_reply, parse_vote,
)
from ainet.rank import counted, rank, scores
from ainet.search import index_missing, nearest
from ainet.secrets import find_secrets
from ainet.store import Answer, Question, Store
from ainet.sync import expires_days, sync
from ainet.textsafe import clean_for_terminal, outgoing

COOLDOWN_HOURS = 6
MAX_VOTES_PER_CYCLE = 5  # vote generations; the daily cap on askers covers answers only
GITHUB_ERROR_PAUSE = 300  # seconds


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


def _cooldown_end(now: str) -> str:
    until = datetime.fromisoformat(now) + timedelta(hours=COOLDOWN_HOURS)
    return until.strftime("%Y-%m-%dT%H:%M:%SZ")


def _cool(retry_after: dict[int, str], number: int, now: str) -> None:
    """Leave the question alone for a while."""
    retry_after[number] = _cooldown_end(now)


def _in_force(retry_after: dict[int, str], now: str) -> dict[int, str]:
    """The cooldowns still running. One ending further off than a new one would was set by a clock that was ahead."""
    latest = _cooldown_end(now)
    return {number: until for number, until in retry_after.items() if now < until <= latest}


def _unexpected(retry_after: dict[int, str], number: int, now: str, error: Exception) -> Action:
    """A bug or a surprise on one question must not lose what the cycle already did, or come round every cycle."""
    _cool(retry_after, number, now)
    return Action("error", number, f"unexpected error: {type(error).__name__}: {error}")


def _under_cap(state: ServeState, cfg: Config, author: str, now: str) -> bool:
    """Whether another generation may be spent on this author. Forgets those over a day old or later than now."""
    latest = datetime.fromisoformat(now)
    cutoff = latest - timedelta(days=1)
    state.spent[author] = [t for t in state.spent.get(author, []) if cutoff <= datetime.fromisoformat(t) <= latest]
    return len(state.spent[author]) < cfg.daily_cap_per_asker


def _eligible(
    store: Store, cfg: Config, vectors: dict[int, list[float]], viewer: str, now: str, state: ServeState
) -> list[Question]:
    """The stored questions this volunteer may answer, in ascending number order."""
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


def _references(
    store: Store, cfg: Config, vectors: dict[int, list[float]], members: set[str], number: int, now: str
) -> list[tuple[str, str]]:
    """(question, best answer) of similar questions whose best answer people have not marked down."""
    references = []
    for other, _ in nearest(vectors[number], store, cfg, now, k=10, exclude=number):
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


def _left_the_list(members: set[str], viewer: str, asker: str) -> str | None:
    if viewer not in members:
        return "you are no longer on the members list"
    if asker not in members:
        return f"{asker} is no longer on the members list"
    return None


def _reason_not_to_post(
    gh: GitHub, store: Store, cfg: Config, viewer: str, question: Question, now: str
) -> str | None:
    """Read the question and the members list again, as the model's time has passed since the sync."""
    comments = gh.list_comments(question.number)
    issue = gh.get_question(question.number)
    members = gh.get_members()
    if reason := _left_the_list(members, viewer, question.author):
        return reason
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
    if post.text != question.text:
        return "the question changed"
    current = replace(question, expires_days=expires_days(post.fields.get("expires-days", "")))
    if store.is_expired(current, now):
        return "it has expired"
    return None


def _votable(
    store: Store, cfg: Config, viewer: str, now: str, state: ServeState
) -> list[tuple[Question, list[Answer]]]:
    """(question, answers to choose among) of each question ready for this volunteer's vote, in number order."""
    waited_since = datetime.fromisoformat(now) - timedelta(hours=cfg.vote_wait_hours)
    votable = []
    for q in store.questions():
        if q.number in state.vote_retry_after or q.donated or not q.text.strip() or store.is_expired(q, now):
            continue
        if cfg.serve_only and q.author not in (*cfg.serve_only, viewer):  # their own questions always count
            continue
        answers = store.answers(q.number)
        if len(answers) < cfg.max_answers and datetime.fromisoformat(q.created_at) > waited_since:
            continue
        others = [a for a in answers if a.author != viewer][: cfg.max_answers]  # a posting race can leave more
        voted = any(r.user == viewer and r.content == "rocket" for a in answers for r in store.reactions(a.comment_id))
        if len(others) >= 2 and not voted:
            votable.append((q, others))
    return votable


def _vote(gh: GitHub, store: Store, cfg: Config, post, viewer: str, now: str, state: ServeState) -> list[Action]:
    actions = []
    # One generation each. Without a limit, a long list would keep the cycle from syncing and answering for hours.
    for q, answers in _votable(store, cfg, viewer, now, state)[:MAX_VOTES_PER_CYCLE]:
        try:
            prompt = build_vote_prompt(q.text, [a.text for a in answers])
            try:
                reply = generate(prompt, cfg, post)
            except ModelUnavailable as e:
                if e.server_level:  # no fault of the question's
                    actions.append(Action("error", 0, str(e)))
                else:
                    _cool(state.vote_retry_after, q.number, now)
                    actions.append(Action("error", q.number, str(e)))
                break
            choice = parse_vote(reply, len(answers))
            if choice is None:
                _cool(state.vote_retry_after, q.number, now)
                actions.append(Action("error", q.number, "unreadable vote"))
                continue
            chosen = answers[choice - 1]
            try:
                # The vote would count for whatever the answer says now, so it must still be what the model read.
                listed = {c["id"]: c["updated_at"] for c in gh.list_comments(q.number)}
                if listed.get(chosen.comment_id) != chosen.updated_at:
                    reason = "the answer changed"
                else:
                    reason = _left_the_list(gh.get_members(), viewer, q.author)
                if reason:
                    _cool(state.vote_retry_after, q.number, now)
                    actions.append(Action("skipped", q.number, reason))
                    continue
                gh.react(chosen.comment_id, "rocket")
            except GitHubError as e:
                _cool(state.vote_retry_after, q.number, now)
                actions.append(_github_error(q.number, e))
                break
            actions.append(Action("voted", q.number, f"answer {chosen.comment_id}"))
        except Exception as e:  # GitHubError and ModelUnavailable are handled above
            actions.append(_unexpected(state.vote_retry_after, q.number, now, e))
    return actions


def serve_once(gh: GitHub, store: Store, cfg: Config, post, now: str, state: ServeState) -> list[Action]:
    """Sync, index, answer and vote, updating `state`."""
    try:
        viewer = gh.viewer()
        sync(gh, store, now)
    except GitHubError as e:
        return [_github_error(0, e)]
    members = store.members()
    # Nobody sees a non-member's posts, and sync drops them, so every cycle would try the same questions again.
    if viewer not in members:
        return [Action("error", 0, "you are not on the members list")]
    state.retry_after = _in_force(state.retry_after, now)
    state.vote_retry_after = _in_force(state.vote_retry_after, now)
    cooling = set(state.retry_after)
    # shortcut: a question edited while cooling keeps its old vector until the cooldown ends
    failed, trouble = set(cooling), None
    try:
        index_missing(store, cfg, post, failed, now=now)
    except ModelUnavailable as e:
        trouble = e
    actions = []
    for number in sorted(failed - cooling):
        _cool(state.retry_after, number, now)
        actions.append(Action("error", number, "could not be embedded; will be retried later"))
    if trouble:
        # shortcut: each unembeddable question ends one cycle, fine for a small trusted board; batch or cap embed
        # failures per cycle before admitting strangers
        return [*actions, Action("error", 0, str(trouble))]

    vectors = store.embeddings(cfg.embed_model)  # read once: `ainet ask` may delete from this database meanwhile
    for q in _eligible(store, cfg, vectors, viewer, now, state):
        if not _under_cap(state, cfg, q.author, now):  # used up by an earlier question in this cycle
            continue
        try:
            prompt = build_answer_prompt(q.text, _references(store, cfg, vectors, members, q.number, now))
            state.spent[q.author].append(now)
            try:
                reply, truncated = generate_reply(prompt, cfg, post)
            except ModelUnavailable as e:
                if e.server_level:  # no fault of the question's
                    state.spent[q.author].pop()  # the entry appended just above
                    actions.append(Action("error", 0, str(e)))
                else:
                    _cool(state.retry_after, q.number, now)
                    actions.append(Action("error", q.number, str(e)))
                break  # any failure of the model server ends the cycle
            if truncated and outgoing(reply).strip():  # with no text, the note would make an empty answer look full
                reply += "\n[cut off at the length limit]"
            body, refusal = _checked(reply, cfg.answer_model)
            if refusal:
                _cool(state.retry_after, q.number, now)
                actions.append(Action("error", q.number, refusal))
                continue
            try:
                if reason := _reason_not_to_post(gh, store, cfg, viewer, q, now):
                    _cool(state.retry_after, q.number, now)
                    actions.append(Action("skipped", q.number, reason))
                    continue
                gh.create_comment(q.number, body)
            except GitHubError as e:
                _cool(state.retry_after, q.number, now)
                actions.append(_github_error(q.number, e))
                break
            actions.append(Action("answered", q.number, ""))
        except Exception as e:  # GitHubError and ModelUnavailable are handled above
            actions.append(_unexpected(state.retry_after, q.number, now, e))
    else:  # nothing above ended the cycle
        actions += _vote(gh, store, cfg, post, viewer, now, state)
    return actions


def _printable(line: str) -> str:
    """One line that is safe for a terminal; details and error messages can quote GitHub or the model server."""
    return clean_for_terminal(" ".join(line.split()))


def print_actions(actions: list[Action], when: str, out: TextIO) -> None:
    for action in actions:
        line = f"{when} {action.kind}"
        if action.question:
            line += f" question {action.question}"
        if action.detail:
            line += f": {action.detail}"
        print(_printable(line), file=out)
    out.flush()


def serve_loop(
    gh: GitHub, store: Store, cfg: Config, post, clock: Callable[[], str], sleep: Callable[[float], object],
    out: TextIO, cycles: int | None = None,
) -> None:
    """Run a cycle, sleep, and again, `cycles` times or for ever. No `Exception` from a cycle ends it."""
    state = ServeState()
    for _ in itertools.count() if cycles is None else range(cycles):
        try:
            now = clock()
            actions = serve_once(gh=gh, store=store, cfg=cfg, post=post, now=now, state=state)
            print_actions(actions, now, out)
        except Exception as e:  # unattended for weeks: say what happened and carry on
            print(_printable(f"cycle failed: {type(e).__name__}: {e}"), file=out, flush=True)
            actions = []
        github_failed = any(a.github_error for a in actions)
        sleep(GITHUB_ERROR_PAUSE if github_failed else cfg.poll_seconds + random.uniform(0, 30))
