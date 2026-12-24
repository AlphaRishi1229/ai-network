"""The ainet command line."""

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO
from unicodedata import east_asian_width

from ainet.config import Config, ConfigError, load_config
from ainet.gh import GitHub, GitHubError
from ainet.llm import ModelUnavailable, default_post
from ainet.rank import counted, rank, scores
from ainet.store import Store
from ainet.sync import sync
from ainet.textsafe import clean_for_terminal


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


def show_question(store: Store, number: int, now: str, out: TextIO) -> None:
    """Print a stored question and its answers, best first, and record the version of each answer shown."""
    width = max(20, shutil.get_terminal_size(fallback=(80, 24)).columns) - 2  # less the indent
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


def _stored(lookup, number: int):
    # No post has a number outside this range, and SQLite raises on one above it.
    return lookup(number) if 0 < number < 2**63 else None


def _refuse(ctx: Context, message: str) -> int:
    print(message, file=ctx.stderr)
    return 1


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


# name: (function, help, [(argument, add_argument keywords)])
COMMANDS = {
    "sync": (_sync, "refresh your copy of the board", []),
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
            now=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if now is None else now,
        )
        return args.run(ctx, args)
    except (GitHubError, ModelUnavailable, ConfigError) as e:
        # One line, and `gh` error text can quote GitHub.
        print("ainet: " + clean_for_terminal(" ".join(str(e).split())), file=stderr)
        return 1
