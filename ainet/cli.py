"""The ainet command line."""

import argparse
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO
from unicodedata import east_asian_width

from ainet.config import (
    DEFAULT_EMBED_MODEL, DEFAULT_REPO, Config, ConfigError, check_repo, config_path, is_cloud, load_config,
)
from ainet.format import QUESTION_TYPES, PostError, render_answer, render_question, title_for
from ainet.gh import GitHub, GitHubError
from ainet.llm import MAX_QUESTION_CHARS, ModelUnavailable, default_post, embed, generate, list_models
from ainet.rank import counted, rank, scores
from ainet.search import index_missing, nearest
from ainet.secrets import find_secrets
from ainet.serve import ServeState, print_actions, serve_loop, serve_once
from ainet.stats import compute_stats
from ainet.store import Answer, Question, Store
from ainet.sync import read_members, sync, unchanged
from ainet.textsafe import clean_for_terminal, one_line, outgoing, safe_title

MAX_DONATED_ANSWER_CHARS = 20_000

# What `setup` says to do to move up a path. It never edits an existing file itself.
_SEARCH_STEPS = (
    f"  Install Ollama from https://ollama.com and start it, then run `ollama pull {DEFAULT_EMBED_MODEL}`.\n"
    f'  Add this line to the file: embed_model = "{DEFAULT_EMBED_MODEL}"\n'
    "  Run `ainet setup` again to check."
)
_ANSWER_STEPS = (
    "  Run `ollama pull gemma4:12b` (the model the trial was tested with, about 8 GB), or pull another model that"
    " writes text.\n"
    '  Set this line in the file, with the name you pulled: answer_model = "gemma4:12b"\n'
    "  Run `ainet setup` again to check."
)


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


def _columns(char: str) -> int:
    # shortcut: only East Asian wide and full-width count as two columns; use wcwidth's tables if others show wide
    return 2 if east_asian_width(char) in "WF" else 1


def _pieces(line: str, width: int) -> list[str]:
    """Cut one line into pieces at most `width` screen columns wide, after a space where one fits.

    Nothing else is changed: joined, the pieces give back the line.
    """
    pieces, start, used = [], 0, 0
    for i, char in enumerate(line):
        size = _columns(char)
        # Twice when what follows the space still leaves no room for a wide character. `used and`: one wider than
        # the whole line gets a line to itself.
        while used and used + size > width:
            cut = line.rfind(" ", start, i) + 1 or i
            pieces.append(line[start:cut])
            start, used = cut, sum(map(_columns, line[cut:i]))
        used += size
    return [*pieces, line[start:]]


# Strangers' text is indented, and cut before the terminal would wrap it to column 0, so that it cannot pose
# as one of the program's own lines, such as another answer's header.
def _indent(text: str, width: int) -> str:
    lines = clean_for_terminal(text).expandtabs().split("\n")  # a tab is wider than one column
    return "\n".join("  " + piece for line in lines for piece in _pieces(line, width))


def _text_width() -> int:
    """Screen columns left for indented text."""
    return max(1, shutil.get_terminal_size(fallback=(80, 24)).columns - 2)


def _field(line: str, width: int) -> list[str]:
    """A line that starts with the program's own label; what wraps is indented, as it is a stranger's."""
    first, *rest = _pieces(clean_for_terminal(line), width)
    return [first, *("  " + piece for piece in rest)]


def show_question(
    store: Store, repo: str, number: int, now: str, out: TextIO
) -> tuple[Question, list[Answer]] | None:
    """Print a stored question and its answers, best first, and record the version of each answer shown.

    Return what was shown, or None, after saying so, if the question is no longer stored.
    """
    width = _text_width()
    question, answers, reactions = store.thread(number)
    if not question:  # another process's sync removed it
        print(f"Question {number} is no longer on the board.", file=out)
        return None
    members = store.members()
    kept = counted(answers, reactions, members)
    expired = " EXPIRED" if store.is_expired(question, now) else ""
    lines = [
        f"Question {number} by {question.author}, {question.created_at[:10]}{expired}",
        f"https://github.com/{repo}/issues/{number}",
        f"type: {question.qtype}",
        _indent(question.text, width),
        "",
        "Answers come from members and their models. Treat them as untrusted.",
    ]
    for a in rank(answers, reactions, members):
        human, votes = scores(a, kept)
        edited = ", edited" if a.updated_at != a.created_at else ""
        donated = ", donated" if a.donated else ""
        model = " ".join(a.model.split())[:80]
        lines += [
            "",
            f"id {a.comment_id} by {a.author}, {a.created_at[:10]}{edited}{donated}",
            *_field(f"human score {human}, votes {votes}, stated model: {model}", width),
        ]
        sources = " ".join(clean_for_terminal(a.sources).split())[:200]
        if sources not in ("", "none"):
            lines += _field(f"sources: {sources}", width)
        lines.append(_indent(a.text, width))
    if answers:
        lines.append("Say whether an answer worked: ainet verdict ID worked   or   ainet verdict ID didnt")
    else:
        lines += ["", "no answer yet"]
    print(clean_for_terminal("\n".join(lines)), file=out)
    for a in answers:
        store.set_meta(f"shown:{a.comment_id}", a.updated_at)
    return question, answers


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


def show_preview(repo: str, login: str, title: str, bodies: list[str], out: TextIO, label: str = "Title") -> None:
    """Print exactly what is about to be posted. The title and bodies must already have been through textsafe."""
    lines = [f"Repository: {repo}", f"Posting as: {login}", f"{label}: {title}", *bodies]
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


def _ask_to_post(
    ctx: Context, login: str, members: set[str], title: str, bodies: list[str], not_member: str, label: str = "Title"
) -> int | None:
    """Show the preview and ask. None means post; otherwise the exit code."""
    show_preview(ctx.cfg.repo, login, title, bodies, ctx.stdout, label)
    if login not in members:
        print(not_member, file=ctx.stdout)
    if confirm("Post? [y/N]", ctx.stdin, ctx.stdout):
        return None
    if _is_terminal(ctx.stdin) and _is_terminal(ctx.stdout):
        print("Not posted.", file=ctx.stdout)
        return 0
    return _refuse(ctx, "Refusing to post: confirmation needs a terminal.")


def _missing_models(ctx: Context, command: str, *keys: str) -> int | None:
    """None if every model the command needs is set; otherwise say which is not, and the exit code."""
    missing = [key for key in keys if not getattr(ctx.cfg, key)]
    if not missing:
        return None
    return _refuse(ctx, f"`ainet {command}` needs {' and '.join(missing)} in your settings file. Run ainet setup.")


def _sync(ctx: Context, args: argparse.Namespace) -> int:
    done = sync(ctx.gh, ctx.store)
    questions, answers = done.removed
    print(
        f"Kept {done.questions} questions and {done.answers} answers."
        f" Removed {questions} questions and {answers} answers.",
        file=ctx.stdout,
    )
    return 0


def _check(ctx: Context, args: argparse.Namespace) -> int:
    sync(ctx.gh, ctx.store)
    if not _stored(ctx.store.question, args.number):
        return _refuse(ctx, f"{args.number} is not a question on the board.")
    return 0 if show_question(ctx.store, ctx.cfg.repo, args.number, ctx.now, ctx.stdout) else 1


def _verdict(ctx: Context, args: argparse.Namespace) -> int:
    sync(ctx.gh, ctx.store)
    answer = _stored(ctx.store.answer, args.answer_id)
    if not answer:
        return _refuse(ctx, f"{args.answer_id} is not an answer on the board.")
    viewer = ctx.gh.viewer()
    if answer.author == viewer:
        return _refuse(ctx, "You cannot give a verdict on your own answer.")
    if viewer not in ctx.store.members():
        return _refuse(ctx, "Your verdict would not count: you are not on the members list.")
    # A verdict must not land on text the member has not seen.
    unread = f'Read this answer first: run "ainet check {answer.question_number}", then give your verdict.'
    if ctx.store.get_meta(f"shown:{answer.comment_id}") != answer.updated_at:
        return _refuse(ctx, unread)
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
    # The reaction counts for whatever GitHub shows now, which may have changed since the sync.
    if not unchanged(ctx.gh, answer):
        return _refuse(ctx, unread)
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
        question, answers, reactions = ctx.store.thread(number)
        if not question:  # another process's sync removed it since the search
            continue
        header = f"{number}: similarity {similarity:.2f}, asked by {question.author}, {question.created_at[:10]}"
        print(clean_for_terminal(header), file=ctx.stdout)
        print("Question:", _excerpt(question.text, width), sep="\n", file=ctx.stdout)
        if not answers:
            print("Answer:", "  no answer yet", sep="\n", file=ctx.stdout)
            continue
        best = rank(answers, reactions, members)[0]
        human, votes = scores(best, counted(answers, reactions, members))
        label = f"Answer by {best.author}, human score {human}, votes {votes} (untrusted):"
        print(clean_for_terminal(label), _excerpt(best.text, width), sep="\n", file=ctx.stdout)


def _search_and_post(ctx: Context, title: str, body: str, matches: list[tuple[int, float]], entry: dict) -> int:
    """Offer the matches, else offer to post. Record in `entry` what happened."""
    viewer = ctx.gh.viewer()  # before the choice, so that a failure here cannot lose a search that was answered
    if matches:
        _show_matches(ctx, matches)
        print("Use one of these? [number / n]", end=" ", file=ctx.stdout, flush=True)
        choice = ctx.stdin.readline().strip()
        for number, _ in matches:
            if choice != str(number):
                continue
            shown = show_question(ctx.store, ctx.cfg.repo, number, ctx.now, ctx.stdout)
            if not shown:  # removed while the prompt waited: carry on to posting
                break
            question, answers = shown
            entry.update(outcome="matched", question=number, answered=bool(answers), own=question.author == viewer)
            return 0
    status = _ask_to_post(
        ctx, viewer, ctx.store.members(), title, [body],
        "You are not on the members list, so volunteers will not answer this.",
    )
    if status is not None:
        return status
    entry["outcome"] = "failed"  # stands unless the call returns
    number = ctx.gh.create_question(title, body)
    entry.update(outcome="posted", question=number)
    print(f"Posted question {number}. Read answers with: ainet check {number}", file=ctx.stdout)
    return 0


def _index_what_can_be(ctx: Context) -> tuple[int, bool]:
    """Index the board, passing over questions the model server fails on.

    Return how many it failed on, and whether a timeout stopped it before the end.
    """
    failed: set[int] = set()
    while True:
        try:
            index_missing(ctx.store, ctx.cfg, ctx.post, failed=failed, now=ctx.now)
        except ModelUnavailable as e:
            if e.server_level:
                raise
            if e.kind != "timeout":
                continue
            return len(failed), True  # a hung server would cost one wait for every question left
        return len(failed), False


def _ask(ctx: Context, args: argparse.Namespace) -> int:
    if (status := _missing_models(ctx, "ask", "embed_model")) is not None:
        return status
    text = outgoing(args.text.strip())
    if not text.strip():
        return _refuse(ctx, "The question is blank.")
    if len(text) > MAX_QUESTION_CHARS:
        return _refuse(ctx, f"The question is longer than {MAX_QUESTION_CHARS} characters.")
    title = safe_title(title_for(text))
    try:
        body = render_question(text, expires_days=ctx.cfg.expiry_days, qtype=args.type)
    except PostError:
        return _refuse(ctx, "The question has too many backticks in a row to be posted.")
    found = find_secrets(title + "\n" + body)
    if found and not args.allow_flagged:
        return _refuse_secret(ctx, found)

    sync(ctx.gh, ctx.store)
    vec = embed(text, ctx.cfg, ctx.post)  # first: once it works, a later failure is about one stored question
    unindexed, stopped_early = _index_what_can_be(ctx)
    ranked = []
    for number, similarity in nearest(vec, ctx.store, ctx.cfg, ctx.now, k=None, min_similarity=-math.inf):
        question, answers, _ = ctx.store.thread(number)
        # Volunteers pass over a closed or donated question, so one with no answer now gets none from them.
        if question and (answers or not (question.closed or question.donated)):
            ranked.append((number, similarity))
    matches = [m for m in ranked if m[1] >= ctx.cfg.match_threshold][:3]
    entry = {
        "ts": ctx.now, "outcome": "declined", "question": None, "answered": None, "own": None,
        "top_similarity": ranked[0][1] if ranked else None,
    }
    if stopped_early:
        print(
            "Indexing stopped early because the model server was slow; some questions were not searched.",
            file=ctx.stdout,
        )
    elif unindexed:
        print(f"{unindexed} question(s) on the board could not be indexed and were not searched.", file=ctx.stdout)
    try:
        return _search_and_post(ctx, title, body, matches, entry)
    finally:  # exactly one line, however the rest went
        # A failed write must not turn a successful post into a failure, which would invite posting it again.
        try:
            ctx.cfg.asks_log.parent.mkdir(parents=True, exist_ok=True)
            with ctx.cfg.asks_log.open("a+b") as log:  # appending: every write goes to the end
                if log.seek(0, os.SEEK_END):
                    log.seek(-1, os.SEEK_END)
                    if log.read(1) != b"\n":  # a torn line would swallow this one
                        log.write(b"\n")
                log.write(json.dumps(entry).encode() + b"\n")
        except OSError as e:
            print(clean_for_terminal(f"Could not write the asks log: {e}"), file=ctx.stderr)


def _already_posted(ctx: Context, number: int, login: str, body: str) -> bool:
    """Whether `login` has posted exactly `body` on the question, as after a post that failed only in reporting back."""
    wanted = body.replace("\r\n", "\n")
    return any(
        c["user"] and c["user"]["login"].lower() == login and (c["body"] or "").replace("\r\n", "\n") == wanted
        for c in ctx.gh.list_comments(number)
    )


def _donate(ctx: Context, args: argparse.Namespace) -> int:
    texts = []
    for name, path in (("question", args.question_file), ("answer", args.answer_file)):
        try:
            text = Path(path).read_text(encoding="utf-8-sig")  # an editor's byte order mark is not part of the text
        except (OSError, UnicodeDecodeError) as e:
            return _refuse(ctx, f"Could not read the {name} file: {one_line(e)}")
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
        question_body = render_question(
            question, expires_days=ctx.cfg.expiry_days, donated=True, qtype=args.type
        )
        answer_body = render_answer(answer, outgoing(args.model), [outgoing(s) for s in args.source], donated=True)
    except PostError:
        return _refuse(ctx, "The donation has too many backticks in a row to be posted.")
    found = find_secrets("\n".join([title, question_body, answer_body]))
    if found and not args.allow_flagged:
        return _refuse_secret(ctx, found)

    login = ctx.gh.viewer()
    status = _ask_to_post(
        ctx, login, read_members(ctx.gh), title, [question_body, answer_body],
        "You are not on the members list, so this donation will not be counted.",
    )
    if status is not None:
        return status
    number = ctx.gh.create_question(title, question_body)
    # Said at once: after a Ctrl-C or a crash the member must still know that the issue exists.
    print(f"Question posted as #{number}. Posting the answer...", file=ctx.stdout, flush=True)
    try:
        ctx.gh.create_comment(number, answer_body)
    except GitHubError:
        try:
            if not _already_posted(ctx, number, login, answer_body):
                ctx.gh.create_comment(number, answer_body)
        except GitHubError as e:
            return _refuse(
                ctx,
                f"The question was posted as #{number} but the answer was not: {one_line(e)}."
                f" Add it with ainet answer {number}, giving the same --answer-file, --model and any --source.",
            )
    print(f"Posted question {number}.", file=ctx.stdout)
    return 0


def _answer(ctx: Context, args: argparse.Namespace) -> int:
    try:
        text = Path(args.answer_file).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        return _refuse(ctx, f"Could not read the answer file: {one_line(e)}")
    answer = outgoing(text.strip())
    if not answer.strip():
        return _refuse(ctx, "The answer is blank.")
    if len(answer) > MAX_DONATED_ANSWER_CHARS:
        return _refuse(ctx, f"The answer is longer than {MAX_DONATED_ANSWER_CHARS} characters.")
    if not outgoing(args.model).strip():
        return _refuse(ctx, "The model name is blank.")
    try:
        body = render_answer(answer, outgoing(args.model), [outgoing(s) for s in args.source], donated=True)
    except PostError:
        return _refuse(ctx, "The answer has too many backticks in a row to be posted.")
    found = find_secrets(body)
    if found and not args.allow_flagged:
        return _refuse_secret(ctx, found)

    sync(ctx.gh, ctx.store)
    number = args.number
    question = _stored(ctx.store.question, number)
    if not question:
        return _refuse(ctx, f"{number} is not a question on the board.")
    viewer = ctx.gh.viewer()
    # Only their own: a paid assistant's terms do not allow answering other people with it.
    if question.author != viewer:
        return _refuse(
            ctx,
            "You can only add an answer to a question you asked."
            " Other members' questions are answered by ainet serve with a local model.",
        )
    if question.closed:
        return _refuse(ctx, f"Question {number} is closed.")
    if ctx.store.is_expired(question, ctx.now):
        return _refuse(ctx, f"Question {number} has expired.")
    if _already_posted(ctx, number, viewer, body):
        print(f"This answer is already on question {number}.", file=ctx.stdout)
        return 0
    status = _ask_to_post(
        ctx, viewer, ctx.store.members(), safe_title(question.title), [body],
        "You are not on the members list, so this answer will not be counted.",
        label=f"Answer to question {number}",
    )
    if status is not None:
        return status
    # The local copy authorised this, but the post goes to GitHub, which may differ by now.
    issue = ctx.gh.get_question(number)
    author = issue["user"] and issue["user"]["login"].lower()
    if author != viewer or issue["state"] != "open":
        return _refuse(
            ctx, f"Question {number} changed on GitHub while you were reading. Nothing was posted. Run this again."
        )
    ctx.gh.create_comment(number, body)
    print(f"Posted your answer on question {number}. See it with: ainet check {number}", file=ctx.stdout)
    return 0


def _rate(pair: tuple[int, int]) -> str:
    n, d = pair
    return f"{n}/{d}" if d else "n/a"


def _stats(ctx: Context, args: argparse.Namespace) -> int:
    sync(ctx.gh, ctx.store)
    s = compute_stats(ctx.store, ctx.cfg.asks_log, ctx.store.members(), ctx.now)
    judged, answered = s.judged_of_answered
    median = "n/a" if s.median_minutes is None else math.floor(s.median_minutes + 0.5)  # half up; never negative
    weeks = [(date.fromisoformat(first) + timedelta(days=7), q, a) for first, q, a in s.weekly]
    lines = [
        f"Your searches where you chose an existing answer: {_rate(s.your_hits)} (this machine only)",
        "Your searches that matched an existing question, answered or not:"
        f" {_rate(s.your_matches)} (this machine only)",
        f"posted {s.posted}, declined {s.declined}, failed {s.failed}",
        "Board figures are a snapshot of the posts that exist now.",
        f"Pool questions with a working answer: {_rate(s.questions_worked)}",
        f"judged {judged} of {answered} answered pool questions",
        "Pool questions by type (worked: of those someone judged):" if s.by_type else "Pool questions by type: none",
        *(f"  {kind}: asked {count}, worked {_rate(worked)}" for kind, (count, worked) in s.by_type.items()),
        f"Pool answers marked worked (of pool answers someone judged): {_rate(s.pool_answers_worked)}",
        f"Donated answers marked worked (of donated answers someone judged): {_rate(s.donated_answers_worked)}",
        "Model votes agreeing with people (questions where someone marked an answer as working"
        f" and the models had one favourite): {_rate(s.agreement)}",
        f"Median minutes to first answer: {median}",
        f"unanswered pool questions: {s.unanswered_pool}",
        f"Volunteers in the last 7 days: {s.volunteers_7d}",
        f"Donors: {s.donors}",
        f"Donated questions: {s.donated_questions}",
        *(f"7 days to {last}: pool questions posted {q}, distinct askers {a}" for last, q, a in weeks),
        "Credit:" if s.credit else "Credit: none",
        *(f"  {login}: {count}" for login, count in s.credit.items()),
        f"Asks log: {ctx.cfg.asks_log}",
    ]
    print(clean_for_terminal("\n".join(lines)), file=ctx.stdout)
    return 0


def _serve(ctx: Context, args: argparse.Namespace) -> int:
    if (status := _missing_models(ctx, "serve", "answer_model", "embed_model")) is not None:
        return status
    viewer = ctx.gh.viewer()
    if viewer not in read_members(ctx.gh):
        return _refuse(ctx, "You are not on the members list, so your answers would not count.")
    # A broken set-up shows now, not as a line in every cycle: both models are tried once.
    embed("ainet", ctx.cfg, ctx.post)
    generate("Reply with the single word: ok", ctx.cfg, ctx.post)
    if args.once:
        actions = serve_once(ctx.gh, ctx.store, ctx.cfg, ctx.post, ctx.now, ServeState())
        print_actions(actions, ctx.now, ctx.stdout)
        if not actions:
            print("nothing to do", file=ctx.stdout)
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


def settings_text(values: dict[str, str]) -> str:
    """A settings file holding these values, one to a line."""
    # A JSON string is a TOML basic string; escaping to ASCII would write surrogate pairs, which TOML refuses.
    return "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in values.items())


def _is_plain(name: str) -> bool:
    """Whether `setup` will offer, write or print in a command this model name: none a shell reads as more than text."""
    return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/_-]*", name) is not None


def _is_embed_model(name: str, wanted: str) -> bool:
    return name == wanted or name.startswith(wanted + ":")


def _listed_as(names, model: str) -> str | None:
    """The one of `names` Ollama would use for `model`, if any: it reads a name without a tag as `:latest`."""
    return next((name for name in (model, f"{model}:latest") if name in names), None)


def _typed(ctx: Context) -> str:
    try:
        return ctx.stdin.readline().strip()
    except UnicodeDecodeError:
        return ""  # not one of the choices


def _installed_models(ctx: Context, cfg: Config) -> list[tuple[str, list | None]] | None:
    """What Ollama has, or None after saying why it could not be asked."""
    try:
        return list_models(cfg, ctx.post)
    except ModelUnavailable as e:
        if e.kind == "unreachable":
            problem = f"Ollama is not running at {cfg.ollama_url}. Install it from https://ollama.com and start it"
        else:
            problem = f"{one_line(e)}. Check Ollama"
        _refuse(ctx, one_line(f"{problem}, then run `ainet setup` again."))  # the address is from the file
        return None


def _report_settings(ctx: Context, path: Path, cfg: Config) -> int:
    """Say which path an existing settings file gives, and whether Ollama has its models. The file is only read.

    Nothing here says that the path is ready: `_setup` says that last, when the members list is known too.
    """
    print(one_line(f"You already have a settings file: {path}"), file=ctx.stdout)
    print("setup never changes it. To start over from an empty file, move it aside and run `ainet setup`.",
          file=ctx.stdout)
    if not cfg.embed_model:
        if not cfg.answer_model:
            print("It is path 3 (donate only): donate, answer, check, verdict, sync and stats.", file=ctx.stdout)
            print(f"To search as well:\n{_SEARCH_STEPS}", file=ctx.stdout)
            return 0
        print(
            "It has answer_model but no embed_model: only donating (and reading) can be done with it.\n"
            f"To use `ask` and `serve`:\n{_SEARCH_STEPS}",
            file=ctx.stdout,
        )
        return 1
    if cfg.answer_model:
        print("It is path 1 (volunteer): serve, search and donate.", file=ctx.stdout)
    else:
        print("It is path 2 (search and donate): search and donate, without serve.", file=ctx.stdout)
    models = _installed_models(ctx, cfg)
    if models is None:
        return 1
    installed, status, cannot_write = dict(models), 0, False
    for key, model, needed, kind in (
        ("embed_model", cfg.embed_model, "embedding", f"the matching model, {DEFAULT_EMBED_MODEL}"),
        ("answer_model", cfg.answer_model, "completion", "a model that writes text"),
    ):
        if not model:
            continue
        name = _listed_as(installed, model)
        if not _is_plain(model):
            result, status = "the name in the settings file is not a usable model name. Correct that line.", 1
            model = key  # the name itself is not repeated
        elif name is None:
            result, status = f"missing. Run `ollama pull {model}`.", 1
        elif installed[name] is not None and needed not in installed[name]:  # None: Ollama does not say
            result, status = f"cannot be the {key}, which needs {kind}.", 1
            cannot_write = key == "answer_model"
        else:
            result = "installed."
        print(one_line(f"{model}: {result}"), file=ctx.stdout)
    if cannot_write:
        print(f"To volunteer:\n{_ANSWER_STEPS}", file=ctx.stdout)
    elif not cfg.answer_model:
        print(f"To volunteer as well:\n{_ANSWER_STEPS}", file=ctx.stdout)
    return status


def _new_settings(ctx: Context, path: Path, repo: str, listed: bool | None) -> int:
    """Ask which path, check that Ollama has what it needs, and write the settings file."""
    print(
        "What do you want to do?\n"
        "  1  Volunteer: everything. Needs the matching model (about 620 MB) and an answering model"
        " (the trial's is about 8 GB).\n"
        "  2  Search and donate: all but serve. Needs the matching model (about 620 MB).\n"
        "  3  Donate only: donate answers you already have. Needs no model.\n"
        "Type 1, 2 or 3:",
        end=" ", file=ctx.stdout, flush=True,
    )
    choice = _typed(ctx)
    if choice not in ("1", "2", "3"):
        return _refuse(ctx, "Nothing was written.")
    values = {"repo": repo}
    if choice != "3":
        models = _installed_models(ctx, Config(repo))  # there is no file yet, so the server is at its usual address
        if models is None:
            return 1
        matching = [
            name for name, capabilities in models
            if _is_plain(name) and not is_cloud(name) and _is_embed_model(name, DEFAULT_EMBED_MODEL)
            and (capabilities is None or "embedding" in capabilities)
        ]
        if not matching:
            return _refuse(
                ctx, f"The matching model is missing. Run `ollama pull {DEFAULT_EMBED_MODEL}`, then `ainet setup` again."
            )
        # A copy with another tag is written by its full name: the bare name would mean `:latest`, which is not there.
        values["embed_model"] = DEFAULT_EMBED_MODEL if _listed_as(matching, DEFAULT_EMBED_MODEL) else matching[0]
    if choice == "1":
        answerers = [
            name for name, capabilities in models
            if _is_plain(name) and not is_cloud(name) and not _is_embed_model(name, DEFAULT_EMBED_MODEL)
            and (capabilities is None or "completion" in capabilities)
        ]
        if not answerers:
            return _refuse(
                ctx,
                "No model here can answer questions. Run `ollama pull gemma4:12b` (the model the trial was tested"
                " with, about 8 GB), or pull another, then run `ainet setup` again.",
            )
        print("Which model should answer?", file=ctx.stdout)
        for number, name in enumerate(answerers, 1):
            print(f"  {number}  {clean_for_terminal(name)}", file=ctx.stdout)
        print("Type its number:", end=" ", file=ctx.stdout, flush=True)
        picked = _typed(ctx)
        if picked not in map(str, range(1, len(answerers) + 1)):
            return _refuse(ctx, "Nothing was written.")
        values["answer_model"] = answerers[int(picked) - 1]
    return _write_settings(ctx, path, values, listed)


def _write_settings(ctx: Context, path: Path, values: dict[str, str], listed: bool | None) -> int:
    text = settings_text(values)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Checked under another name first, so that nothing at `path` ever has to be taken back.
        handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with open(handle, "w", encoding="utf-8") as draft:
                draft.write(text)
            load_config(Path(name))
        finally:
            os.unlink(name)
        with path.open("x", encoding="utf-8") as file:  # never over a file, or through a link, that is already there
            file.write(text)
    except (ValueError, ConfigError) as e:
        return _refuse(ctx, f"Nothing was written: {one_line(e)}")
    except OSError as e:
        return _refuse(ctx, one_line(f"Could not write {path}: {e}"))
    lines = [one_line(f"Wrote {path}"), "Next:"]
    if "embed_model" in values:
        lines.append("  ainet ask --type fix 'your question'")
    lines.append(
        '  ainet donate --type fix --question-file question.txt --answer-file answer.txt --model "name of the model"'
    )
    if "answer_model" in values:
        lines += ["  ainet serve", "      Answers others' questions and posts each answer without asking you."]
        if listed is False:
            lines.append("      `serve` will work once you are on the members list.")
    if "embed_model" not in values:
        lines += ["  ainet check NUMBER", "      Read the answers to a question."]
    print("\n".join(lines), file=ctx.stdout)
    return 0


def _setup(ctx: Context, args: argparse.Namespace) -> int:
    path = config_path()
    try:
        cfg = load_config(path) if path.exists() else None
    except OSError as e:
        return _refuse(ctx, one_line(f"Could not read {path}: {e}"))
    # An existing file names the board in use; load_config has already let AINET_REPO override it.
    repo = cfg.repo if cfg else os.environ.get("AINET_REPO") or DEFAULT_REPO
    check_repo(repo)  # now, not after the questions
    gh = GitHub(repo) if ctx.gh is None else ctx.gh
    try:
        login = gh.viewer()
    except GitHubError as e:
        return _refuse(
            ctx,
            f"GitHub: {one_line(e)}\nInstall the GitHub CLI (https://cli.github.com). Then set a token in `GH_TOKEN`"
            " (recommended, see step 4 in the README) or run `gh auth login`, and run `ainet setup` again.\n"
            "If `GH_TOKEN` is set, set it again with a working token: `gh auth login` does nothing while it is set.",
        )
    print(one_line(f"Logged in to GitHub as {login}."), file=ctx.stdout)
    listed = None  # None: the list could not be read
    try:
        listed = login in read_members(gh)
    except GitHubError as e:
        print(one_line(f"Could not read the members list of {repo}: {e}"), file=ctx.stdout)
    else:
        print(
            "You are on the members list." if listed
            else "You are not on the members list: your posts will not be counted until the repository owner adds you.",
            file=ctx.stdout,
        )
    if not cfg:
        status = _new_settings(ctx, path, repo, listed)
        if status == 0 and listed is None:
            print("The members list could not be read. Run `ainet setup` again to check it.", file=ctx.stdout)
        return status
    status = _report_settings(ctx, path, cfg)
    if listed is None:  # a wrong `repo` is the likely cause
        return _refuse(
            ctx,
            "The members list could not be read, so nothing here is confirmed. Check your connection, `AINET_REPO`"
            " if you set it, and the `repo` line in that file.",
        )
    if status == 0:
        print(
            "Nothing is missing for this path." if listed
            else "Nothing is missing on this computer, but your posts will not be counted, and `serve` will refuse,"
            " until the repository owner adds you.",
            file=ctx.stdout,
        )
    return status


_ALLOW_FLAGGED = ("--allow-flagged", {"action": "store_true", "help": "continue although it looks like a secret"})

_SOURCE = ("--source", {"action": "append", "default": [], "help": "a source for the answer; may be repeated"})

_TYPE = (
    "--type",
    {
        "required": True,
        "choices": list(QUESTION_TYPES),
        "help": "; ".join(f"{name}: {meaning}" for name, meaning in QUESTION_TYPES.items()),
    },
)

# name: (function, help, [(argument, add_argument keywords)])
COMMANDS = {
    "setup": (_setup, "write your settings file, or check the one you have", []),
    "ask": (
        _ask,
        "look for an answer, then offer to post the question",
        [_TYPE, _ALLOW_FLAGGED, ("text", {})],
    ),
    "donate": (
        _donate,
        "publish a question of yours and the answer you got",
        [
            _TYPE,
            _ALLOW_FLAGGED,
            ("--question-file", {"required": True, "help": "UTF-8 file holding the question"}),
            ("--answer-file", {"required": True, "help": "UTF-8 file holding the answer"}),
            ("--model", {"required": True, "help": "the model that wrote the answer"}),
            _SOURCE,
        ],
    ),
    "answer": (
        _answer,
        "add an answer to a question you asked",
        [
            _ALLOW_FLAGGED,
            ("number", {"type": int}),
            ("--answer-file", {"required": True, "help": "UTF-8 file holding the answer"}),
            (
                "--model",
                {"required": True, "help": 'the model that wrote the answer, or "human" if you wrote it yourself'},
            ),
            _SOURCE,
        ],
    ),
    "serve": (
        _serve,
        "answer other members' questions with your local model and vote, posting without asking",
        [("--once", {
            "action": "store_true",
            "help": "run one cycle, to try it; not for scheduling, as a new run forgets which questions the last one"
            " failed on and how much it did for each asker",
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
        if args.run is not _setup:  # `setup` writes the settings file, so it runs without one
            if cfg is None:
                cfg = load_config()
            gh = GitHub(cfg.repo) if gh is None else gh
            store = Store(cfg.db_path) if store is None else store
        ctx = Context(
            gh=gh,
            store=store,
            cfg=cfg,
            post=default_post if post is None else post,
            stdin=sys.stdin if stdin is None else stdin,
            stdout=sys.stdout if stdout is None else stdout,
            stderr=stderr,
            now=_utc_now() if now is None else now,
        )
        return args.run(ctx, args)
    except (GitHubError, ModelUnavailable, ConfigError, sqlite3.Error) as e:
        print("ainet: " + one_line(e), file=stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=stderr)  # the newline ends the line the terminal's ^C is on
        return 130
