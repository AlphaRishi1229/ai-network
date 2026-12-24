"""The ainet command line."""

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO
from unicodedata import east_asian_width

from ainet.config import Config, ConfigError, load_config
from ainet.format import PostError, render_answer, render_question, title_for
from ainet.gh import GitHub, GitHubError
from ainet.llm import MAX_QUESTION_CHARS, ModelUnavailable, default_post, embed
from ainet.rank import counted, rank, scores
from ainet.search import index_missing, nearest
from ainet.secrets import find_secrets
from ainet.serve import ServeState, print_actions, serve_loop, serve_once
from ainet.stats import compute_stats
from ainet.store import Store
from ainet.sync import sync
from ainet.textsafe import clean_for_terminal, outgoing, safe_title

MAX_DONATED_ANSWER_CHARS = 20_000


@dataclass
class Context:
    """What a command works with."""

    gh: GitHub
    store: Store
    cfg: Config
    post: object  # like `llm.default_post`
    stdin: TextIO
    stdout: TextIO
    stderr: TextIO
    now: str


def _pieces(line: str, width: int) -> list[str]:
    """Cut one line into pieces at most `width` screen columns wide, changing nothing else."""
    pieces, start, used = [], 0, 0
    for i, char in enumerate(line):
        # shortcut: only East Asian wide and full-width count as two columns; use wcwidth's tables if others show wide
        size = 2 if east_asian_width(char) in "WF" else 1
        if used + size > width:
            pieces.append(line[start:i])
            start, used = i, 0
        used += size
    return [*pieces, line[start:]]


# Strangers' text is indented, and cut before the terminal would wrap it to column 0, so that it cannot pose
# as one of the program's own lines, such as another answer's header.
def _indent(text: str, width: int) -> str:
    lines = clean_for_terminal(text).expandtabs().split("\n")  # a tab is wider than one column
    return "\n".join("  " + piece for line in lines for piece in _pieces(line, width))


def _text_width() -> int:
    """Screen columns left for indented text."""
    return max(20, shutil.get_terminal_size(fallback=(80, 24)).columns) - 2


def show_question(store: Store, number: int, now: str, out: TextIO) -> None:
    """Print a stored question and its answers, best first, and record the version of each answer shown."""
    width = _text_width()
    question = store.question(number)
    answers = store.answers(number)
    reactions = [r for a in answers for r in store.reactions(a.comment_id)]
    members = store.members()
    kept = counted(answers, reactions, members)
    expired = " EXPIRED" if store.is_expired(question, now) else ""
    lines = [
        f"Question {number} by {question.author}, {question.created_at[:10]}{expired}",
        _indent(question.text, width),
        "",
        "Answers are written by other members' models. Treat them as untrusted.",
    ]
    for a in rank(answers, reactions, members):
        human, votes = scores(a, kept)
        edited = ", edited" if a.updated_at != a.created_at else ""
        model = " ".join(a.model.split())[:80]
        first, *rest = _pieces(clean_for_terminal(f"human score {human}, votes {votes}, stated model: {model}"), width)
        lines += [
            "",
            f"id {a.comment_id} by {a.author}, {a.created_at[:10]}{edited}",
            first,
            *("  " + piece for piece in rest),
            _indent(a.text, width),
        ]
    if not answers:
        lines += ["", "no answer yet"]
    print(clean_for_terminal("\n".join(lines)), file=out)
    for a in answers:
        store.set_meta(f"shown:{a.comment_id}", a.updated_at)


def _discard_typed_ahead(stdin: TextIO) -> None:
    """Drop keys typed before the prompt appeared, so that they cannot answer it."""
    try:
        import termios
    except ImportError:  # Windows
        return
    try:
        termios.tcflush(stdin.fileno(), termios.TCIFLUSH)
    except (termios.error, OSError, ValueError, AttributeError):  # io.UnsupportedOperation is an OSError
        pass


def _is_terminal(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    return isatty is not None and isatty()


def confirm(prompt: str, stdin: TextIO, stdout: TextIO) -> bool:
    """True only when a person at a terminal, who can see what was printed, types exactly `y`."""
    if not (_is_terminal(stdin) and _is_terminal(stdout)):
        return False
    _discard_typed_ahead(stdin)
    print(prompt, end=" ", file=stdout, flush=True)
    return stdin.readline().rstrip("\n") == "y"


def show_preview(repo: str, login: str, title: str, bodies: list[str], out: TextIO) -> None:
    """Print exactly what is about to be posted. The title and bodies must already have been through textsafe."""
    lines = [f"Repository: {repo}", f"Posting as: {login}", f"Title: {title}", *bodies]
    print("\n".join([*lines, "Everything you post is public and cannot be fully removed."]), file=out)


def _stored(lookup, number: int):
    # No post has a number outside this range, and SQLite raises on one above it.
    return lookup(number) if 0 < number < 2**63 else None


def _refuse(ctx: Context, message: str) -> int:
    print(message, file=ctx.stderr)
    return 1


def _refuse_secret(ctx: Context, found: list[str]) -> int:
    return _refuse(
        ctx,
        f"This looks like it holds a secret ({', '.join(found)}). Check the text, then add --allow-flagged to continue.",
    )


def _one_line(error: Exception) -> str:
    """An error as one printable line; `gh` error text can quote GitHub."""
    return clean_for_terminal(" ".join(str(error).split()))


def _ask_to_post(
    ctx: Context, login: str, members: set[str], title: str, bodies: list[str], not_member: str
) -> int | None:
    """Show the preview and ask. None means post; otherwise the exit code."""
    show_preview(ctx.cfg.repo, login, title, bodies, ctx.stdout)
    if login not in members:
        print(not_member, file=ctx.stdout)
    if confirm("Post? [y/N]", ctx.stdin, ctx.stdout):
        return None
    if _is_terminal(ctx.stdin) and _is_terminal(ctx.stdout):
        return 0
    return _refuse(ctx, "Refusing to post: confirmation needs a terminal.")


def _sync(ctx: Context, args: argparse.Namespace) -> int:
    done = sync(ctx.gh, ctx.store, ctx.now)
    questions, answers = done.removed
    print(
        f"Kept {done.questions} questions and {done.answers} answers."
        f" Removed {questions} questions and {answers} answers.",
        file=ctx.stdout,
    )
    return 0


def _check(ctx: Context, args: argparse.Namespace) -> int:
    sync(ctx.gh, ctx.store, ctx.now)
    if not _stored(ctx.store.question, args.number):
        return _refuse(ctx, f"{args.number} is not a question on the board.")
    show_question(ctx.store, args.number, ctx.now, ctx.stdout)
    return 0


def _verdict(ctx: Context, args: argparse.Namespace) -> int:
    sync(ctx.gh, ctx.store, ctx.now)
    answer = _stored(ctx.store.answer, args.answer_id)
    if not answer:
        return _refuse(ctx, f"{args.answer_id} is not an answer on the board.")
    viewer = ctx.gh.viewer()
    if answer.author == viewer:
        return _refuse(ctx, "You cannot give a verdict on your own answer.")
    if viewer not in ctx.store.members():
        return _refuse(ctx, "Your verdict would not count: you are not on the members list.")
    # A verdict must not land on text the member has not seen.
    if ctx.store.get_meta(f"shown:{answer.comment_id}") != answer.updated_at:
        return _refuse(
            ctx, f'Read this answer first: run "ainet check {answer.question_number}", then give your verdict.'
        )
    content = {"worked": "+1", "didnt": "-1"}[args.verdict]
    reactions = ctx.store.reactions(answer.comment_id)
    standing = [
        r.content
        for r in counted([answer], reactions, ctx.store.members())
        if r.user == viewer and r.content != "rocket"
    ]
    if standing == [content]:
        print("Already recorded.", file=ctx.stdout)
        return 0
    # GitHub keeps one reaction of each kind per user, so reacting again would return the old one unchanged.
    for reaction in reactions:
        if (reaction.user, reaction.content) != (viewer, content):
            continue
        if reaction.created_at < answer.updated_at:
            return _refuse(
                ctx,
                "Your earlier verdict was given before this answer was edited and no longer counts."
                " Remove your reaction on GitHub, then run this again.",
            )
        return _refuse(
            ctx,
            "You have given both verdicts on this answer and the later one counts."
            " Remove your reactions on GitHub, then run this again.",
        )
    ctx.gh.react(answer.comment_id, content)
    print("Recorded.", file=ctx.stdout)
    return 0


def _excerpt(text: str, width: int) -> str:
    """The first three screen lines of a stranger's text, indented."""
    lines = _indent(text, width).split("\n")
    if len(lines) > 3:
        lines[3:] = ["  ..."]
    return "\n".join(lines)


def _show_matches(ctx: Context, matches: list[tuple[int, float]]) -> None:
    width, members = _text_width(), ctx.store.members()
    for number, similarity in matches:
        question = ctx.store.question(number)
        header = f"{number}: similarity {similarity:.2f}, asked by {question.author}, {question.created_at[:10]}"
        print(clean_for_terminal(header), file=ctx.stdout)
        print("Question:", _excerpt(question.text, width), "Answer:", sep="\n", file=ctx.stdout)
        answers = ctx.store.answers(number)
        reactions = [r for a in answers for r in ctx.store.reactions(a.comment_id)]
        if not answers:
            print("  no answer yet", file=ctx.stdout)
            continue
        print(_excerpt(rank(answers, reactions, members)[0].text, width), file=ctx.stdout)


def _search_and_post(ctx: Context, title: str, body: str, matches: list[tuple[int, float]], entry: dict) -> int:
    """Offer the matches, else offer to post. Record in `entry` what happened."""
    if matches:
        _show_matches(ctx, matches)
        print("Use one of these? [number / n]", end=" ", file=ctx.stdout, flush=True)
        choice = ctx.stdin.readline().strip()
        for number, _ in matches:
            if choice == str(number):
                entry.update(outcome="matched", question=number, answered=bool(ctx.store.answers(number)))
                show_question(ctx.store, number, ctx.now, ctx.stdout)
                return 0
    status = _ask_to_post(
        ctx, ctx.gh.viewer(), ctx.store.members(), title, [body],
        "You are not on the members list, so volunteers will not answer this.",
    )
    if status is not None:
        return status
    entry["outcome"] = "failed"  # stands unless the call returns
    number = ctx.gh.create_question(title, body)
    entry.update(outcome="posted", question=number)
    print(f"Posted question {number}.", file=ctx.stdout)
    return 0


def _index_what_can_be(ctx: Context) -> int:
    """Index the board, passing over questions the model server fails on. Return how many it failed on."""
    failed: set[int] = set()
    while True:
        try:
            index_missing(ctx.store, ctx.cfg, ctx.post, failed=failed, now=ctx.now)
        except ModelUnavailable as e:
            if e.server_level:
                raise
            if e.kind != "timeout":  # a hung server would cost one wait for every question left
                continue
        return len(failed)


def _ask(ctx: Context, args: argparse.Namespace) -> int:
    text = outgoing(args.text.strip())
    if not text.strip():
        return _refuse(ctx, "The question is blank.")
    if len(text) > MAX_QUESTION_CHARS:
        return _refuse(ctx, f"The question is longer than {MAX_QUESTION_CHARS} characters.")
    title = safe_title(title_for(text))
    try:
        body = render_question(text, expires_days=ctx.cfg.expiry_days)
    except PostError:
        return _refuse(ctx, "The question has too many backticks in a row to be posted.")
    found = find_secrets(title + "\n" + body)
    if found and not args.allow_flagged:
        return _refuse_secret(ctx, found)

    sync(ctx.gh, ctx.store, ctx.now)
    vec = embed(text, ctx.cfg, ctx.post)  # first: once it works, a later failure is about one stored question
    unindexed = _index_what_can_be(ctx)
    matches = nearest(vec, ctx.store, ctx.cfg, ctx.now)
    closest = nearest(vec, ctx.store, ctx.cfg, ctx.now, k=1, min_similarity=-math.inf)
    entry = {
        "ts": ctx.now, "outcome": "declined", "question": None, "answered": None,
        "top_similarity": closest[0][1] if closest else None,
    }
    if unindexed:
        print(f"{unindexed} question(s) on the board could not be indexed and were not searched.", file=ctx.stdout)
    try:
        return _search_and_post(ctx, title, body, matches, entry)
    finally:  # exactly one line, however the rest went
        # A failed write must not turn a successful post into a failure, which would invite posting it again.
        try:
            ctx.cfg.asks_log.parent.mkdir(parents=True, exist_ok=True)
            with ctx.cfg.asks_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")
        except OSError as e:
            print(clean_for_terminal(f"Could not write the asks log: {e}"), file=ctx.stderr)


def _donate(ctx: Context, args: argparse.Namespace) -> int:
    texts = []
    for name, path in (("question", args.question_file), ("answer", args.answer_file)):
        try:
            text = Path(path).read_text(encoding="utf-8-sig")  # an editor's byte order mark is not part of the text
        except (OSError, UnicodeDecodeError) as e:
            return _refuse(ctx, f"Could not read the {name} file: {_one_line(e)}")
        texts.append(outgoing(text.strip()))
    question, answer = texts
    if not question.strip():
        return _refuse(ctx, "The question is blank.")
    if len(question) > MAX_QUESTION_CHARS:
        return _refuse(ctx, f"The question is longer than {MAX_QUESTION_CHARS} characters.")
    if not answer.strip():
        return _refuse(ctx, "The answer is blank.")
    if len(answer) > MAX_DONATED_ANSWER_CHARS:
        return _refuse(ctx, f"The answer is longer than {MAX_DONATED_ANSWER_CHARS} characters.")
    if not outgoing(args.model).strip():
        return _refuse(ctx, "The model name is blank.")
    title = safe_title(title_for(question))
    try:
        question_body = render_question(question, expires_days=ctx.cfg.expiry_days, donated=True)
        answer_body = render_answer(answer, outgoing(args.model), [outgoing(s) for s in args.source], donated=True)
    except PostError:
        return _refuse(ctx, "The donation has too many backticks in a row to be posted.")
    found = find_secrets("\n".join([title, question_body, answer_body]))
    if found and not args.allow_flagged:
        return _refuse_secret(ctx, found)

    status = _ask_to_post(
        ctx, ctx.gh.viewer(), ctx.gh.get_members(), title, [question_body, answer_body],
        "You are not on the members list, so this donation will not be counted.",
    )
    if status is not None:
        return status
    number = ctx.gh.create_question(title, question_body)
    try:
        ctx.gh.create_comment(number, answer_body)
    except GitHubError as e:
        return _refuse(ctx, f"The question was posted as #{number} but the answer was not: {_one_line(e)}")
    print(f"Posted question {number}.", file=ctx.stdout)
    return 0


def _rate(pair: tuple[int, int]) -> str:
    n, d = pair
    return f"{n}/{d}" if d else "n/a"


def _stats(ctx: Context, args: argparse.Namespace) -> int:
    sync(ctx.gh, ctx.store, ctx.now)
    s = compute_stats(ctx.store, ctx.cfg.asks_log, ctx.store.members(), ctx.now)
    judged, answered = s.judged_of_answered
    median = "n/a" if s.median_minutes is None else math.floor(s.median_minutes + 0.5)  # half up; never negative
    weeks = [(date.fromisoformat(first) + timedelta(days=7), q, a) for first, q, a in s.weekly]
    lines = [
        f"Your searches where you chose an existing answer: {_rate(s.your_hits)} (this machine only)",
        f"posted {s.posted}, declined {s.declined}, failed {s.failed}",
        "Board figures are a snapshot of the posts that exist now.",
        f"Pool questions with a working answer: {_rate(s.questions_worked)}",
        f"judged {judged} of {answered} answered pool questions",
        f"Pool answers marked worked (of pool answers someone judged): {_rate(s.pool_answers_worked)}",
        f"Donated answers marked worked (of donated answers someone judged): {_rate(s.donated_answers_worked)}",
        "Model votes agreeing with people (questions where someone marked an answer as working"
        f" and the models had one favourite): {_rate(s.agreement)}",
        f"Median minutes to first answer: {median}",
        f"unanswered pool questions: {s.unanswered_pool}",
        f"Volunteers in the last 7 days: {s.volunteers_7d}",
        f"Donors: {s.donors}",
        *(f"7 days to {last}: pool questions posted {q}, distinct askers {a}" for last, q, a in weeks),
        "Credit:" if s.credit else "Credit: none",
        *(f"  {login}: {count}" for login, count in s.credit.items()),
    ]
    print(clean_for_terminal("\n".join(lines)), file=ctx.stdout)
    return 0


def _serve(ctx: Context, args: argparse.Namespace) -> int:
    viewer = ctx.gh.viewer()
    if viewer not in ctx.gh.get_members():
        return _refuse(ctx, "You are not on the members list, so your answers would not count.")
    if args.once:
        print_actions(serve_once(ctx.gh, ctx.store, ctx.cfg, ctx.post, ctx.now, ServeState()), ctx.now, ctx.stdout)
        return 0
    print(
        "serve posts your model's answers and votes without asking. Stop it with Ctrl-C.",
        file=ctx.stdout, flush=True,
    )
    try:
        serve_loop(ctx.gh, ctx.store, ctx.cfg, ctx.post, clock=_utc_now, sleep=time.sleep, out=ctx.stdout)
    except KeyboardInterrupt:
        print("stopped", file=ctx.stdout)
    return 0


_ALLOW_FLAGGED = ("--allow-flagged", {"action": "store_true", "help": "continue although it looks like a secret"})

# name: (function, help, [(argument, add_argument keywords)])
COMMANDS = {
    "ask": (
        _ask,
        "look for an answer, then offer to post the question",
        [_ALLOW_FLAGGED, ("text", {})],
    ),
    "donate": (
        _donate,
        "publish a question of yours and the answer you got",
        [
            _ALLOW_FLAGGED,
            ("--question-file", {"required": True, "help": "UTF-8 file holding the question"}),
            ("--answer-file", {"required": True, "help": "UTF-8 file holding the answer"}),
            ("--model", {"required": True, "help": "the model that wrote the answer"}),
            ("--source", {"action": "append", "default": [], "help": "a source for the answer; may be repeated"}),
        ],
    ),
    "serve": (
        _serve,
        "answer other members' questions with your local model and vote, posting without asking",
        [("--once", {
            "action": "store_true",
            "help": "run one cycle, to try it; not for scheduling, as each run forgets what earlier runs did",
        })],
    ),
    "sync": (_sync, "refresh your copy of the board", []),
    "stats": (_stats, "show the trial's counters", []),
    "check": (_check, "show a question and its answers", [("number", {"type": int})]),
    "verdict": (
        _verdict,
        "say whether an answer worked",
        [("answer_id", {"type": int}), ("verdict", {"choices": ["worked", "didnt"]})],
    ),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ainet", description="Ask and answer questions on a shared GitHub board.")
    commands = parser.add_subparsers(metavar="command", required=True)
    for name, (run, summary, arguments) in COMMANDS.items():
        command = commands.add_parser(name, help=summary, description=summary)
        for argument, options in arguments:
            command.add_argument(argument, **options)
        command.set_defaults(run=run)
    return parser


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(
    argv: list[str] | None = None, *, gh=None, store=None, cfg=None, post=None,
    stdin=None, stdout=None, stderr=None, now=None,
) -> int:
    args = _parser().parse_args(argv)
    stderr = sys.stderr if stderr is None else stderr
    try:
        if cfg is None:
            path = os.environ.get("AINET_CONFIG")
            cfg = load_config(Path(path) if path else None)
        ctx = Context(
            gh=GitHub(cfg.repo) if gh is None else gh,
            store=Store(cfg.db_path) if store is None else store,
            cfg=cfg,
            post=default_post if post is None else post,
            stdin=sys.stdin if stdin is None else stdin,
            stdout=sys.stdout if stdout is None else stdout,
            stderr=stderr,
            now=_utc_now() if now is None else now,
        )
        return args.run(ctx, args)
    except (GitHubError, ModelUnavailable, ConfigError) as e:
        print("ainet: " + _one_line(e), file=stderr)
        return 1
