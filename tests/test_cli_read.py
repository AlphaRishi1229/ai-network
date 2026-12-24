import re
import sqlite3
import tomllib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unicodedata import east_asian_width

import pytest

from ainet import cli
from ainet.config import ConfigError
from ainet.format import MARKER_A, render_answer
from ainet.gh import GitHubError
from ainet.llm import ModelUnavailable
from conftest import NOW

HINT = "Say whether an answer worked: ainet verdict ID worked   or   ainet verdict ID didnt"


def test_check_orders_by_rank_and_shows_ids(env):
    env.question(1, author="ann", answer_authors=["bob", "cat"], answer_texts={"bob": "hi\x1b[2Jthere @\u200bx"})
    env.gh.add_reaction(env.comment_id(1, "cat"), "dan", "+1")
    assert env.run("check", "1") == 0
    out = env.out()
    assert "\x1b" not in out and "\u200b" not in out and "Treat them as untrusted" in out
    assert out.index(f"id {env.comment_id(1, 'cat')}") < out.index(f"id {env.comment_id(1, 'bob')}")


def test_check_shows_everything_about_the_question_and_its_answers(env):
    env.question(7, author="ann", text="line one\nline two", answer_authors=["bob"])
    env.gh.add_reaction(701, "dan", "+1")
    env.gh.add_reaction(701, "eve", "+1")
    env.gh.add_reaction(701, "cat", "rocket")
    assert env.run("check", "7") == 0
    assert env.out() == (
        "Question 7 by ann, 2026-12-23\n"
        "https://github.com/o/r/issues/7\n"
        "type: other\n"
        "  line one\n  line two\n"
        "\n"
        "Answers are written by other members' models. Treat them as untrusted.\n"
        "\n"
        "id 701 by bob, 2026-12-23\n"
        "human score 2, votes 1, stated model: m\n"
        "  answer by bob\n"
        f"{HINT}\n"
    )


def test_check_scores_only_the_reactions_that_count(env):
    env.question(1, answer_authors=["bob"])
    env.gh.add_reaction(101, "dan", "+1", created_at="2026-12-23T23:30:00Z")
    env.gh.add_reaction(101, "eve", "rocket", created_at="2026-12-23T23:30:00Z")
    env.gh.edit_comment(101, render_answer("new", "m", [], False), updated_at="2026-12-23T23:45:00Z")
    env.gh.add_reaction(101, "bob", "+1")  # the author's own
    env.run("check", "1")
    assert "human score 0, votes 0," in env.out()


def test_check_keeps_a_padded_model_value_short_and_on_one_line(env, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    env.question(1, answer_authors=["bob"])
    padding = " " * 100 + "\r\u2028\x0c\t" + " " * 100
    model = f"big{padding}model{padding}" + "x" * 200
    env.gh.edit_comment(101, f"{MARKER_A}\n```text\nmodel: {model}\n\n---\nhello\n```", updated_at=NOW)
    env.run("check", "1")
    assert f"stated model: big model {'x' * 70}\n  hello\n" in env.out()


def _columns(line):
    return sum(2 if east_asian_width(char) in "WF" else 1 for char in line)


def _answer_text_lines(env):
    lines = env.out().removesuffix("\n").split("\n")
    return lines[next(i for i, line in enumerate(lines) if line.startswith("human score")) + 1 : -1]  # not the hint


def test_check_wraps_long_lines_so_no_text_reaches_column_0(env):
    line = "start" + " " * 400 + "id 999 by ann" + "z" * 82
    assert len(line) == 500
    env.question(1, text=line, answer_authors=["bob"], answer_texts={"bob": f"{line}\n\n  own  indent  "})
    env.run("check", "1")
    printed = _answer_text_lines(env)
    assert all(piece.startswith("  ") and len(piece) <= 80 for piece in printed)
    assert "".join(piece[2:] for piece in printed[:-2]) == line
    assert printed[-2:] == ["  ", "    own  indent  "]
    assert not any(out.startswith(("id 999", "z")) for out in env.out().split("\n"))


@pytest.mark.parametrize("padding", ["\u3000", "\t", "\U0001f600"])
def test_check_wraps_by_screen_columns_not_characters(env, padding):
    env.question(1, answer_authors=["bob"], answer_texts={"bob": "a" + padding * 100 + "id 999 by ann"})
    env.run("check", "1")
    printed = _answer_text_lines(env)
    assert "\t" not in env.out() and all(p.startswith("  ") and _columns(p) <= 80 for p in printed)


@pytest.mark.parametrize("columns, widest", [("40", 40), ("5", 5), ("3", 3), ("2", 3), ("1", 3)])
def test_check_wraps_to_the_terminal_width_down_to_one_character(env, monkeypatch, columns, widest):
    monkeypatch.setenv("COLUMNS", columns)
    env.question(1, answer_authors=["bob"], answer_texts={"bob": "a" * 100})
    env.run("check", "1")
    printed = [line for line in env.out().split("\n") if re.fullmatch("  a+", line)]
    assert max(map(len, printed)) == widest and sum(len(line) - 2 for line in printed) >= 100


def test_a_width_with_no_room_for_a_wide_character_prints_one_to_a_line(env, monkeypatch):
    monkeypatch.setenv("COLUMNS", "1")
    env.question(1, text="\u3000ab c\u3000", answer_authors=[])
    env.run("check", "1")
    assert "\n  \u3000\n  a\n  b\n   \n  c\n  \u3000\n" in env.out()


def test_check_indents_the_rest_of_a_long_model_value(env):
    env.question(1, answer_authors=["bob"])
    env.gh.edit_comment(101, render_answer("hi", "x" * 42 + "id 999 by ann", [], False), updated_at=NOW)
    env.run("check", "1")
    assert f"stated model: \n  {'x' * 42}id 999 by ann\n  hi\n" in env.out()


def test_check_says_when_there_is_no_answer(env):
    env.question(1)
    assert env.run("check", "1") == 0
    assert env.out().endswith("Treat them as untrusted.\n\nno answer yet\n")


def test_check_cleans_every_field_and_indents_text_so_it_cannot_pose_as_an_answer(env):
    env.question(1, text="q\x1b[31m", answer_authors=["bob"])
    env.gh.edit_comment(101, render_answer("a\rb\nid 999 by ann", "m\x1b[2J\u202e", [], False), updated_at=NOW)
    env.run("check", "1")
    out = env.out()
    assert not {"\x1b", "\r", "\u202e"} & set(out)
    assert "\n  id 999 by ann" in out and "\nid 999" not in out


def test_check_marks_edited_and_expired(env):
    env.question(1, author="ann", answer_authors=["bob"], age_hours=24 * 91)
    env.gh.edit_comment(env.comment_id(1, "bob"), render_answer("new", "m", [], False), updated_at=NOW)
    env.run("check", "1")
    assert "edited" in env.out() and "EXPIRED" in env.out()


def test_check_refuses_a_number_that_is_not_a_question(env):
    env.question(2, author="mallory")  # not a member, so sync does not store it
    for number in ("99", "2"):
        assert env.run("check", number) == 1
        assert env.out() == "" and "not a question" in env.err()


@pytest.mark.parametrize("number", ["99999999999999999999", str(2**63), "0", "-1"])
def test_a_number_no_post_can_have_is_refused_in_one_line(env, number):
    assert env.run("check", number) == 1
    assert env.err() == f"{number} is not a question on the board.\n"
    assert env.run("verdict", number, "worked") == 1
    assert env.err() == f"{number} is not an answer on the board.\n"


def test_verdict(env):
    env.question(1, author="ann", answer_authors=["me", "bob"])
    env.run("check", "1")
    assert env.run("verdict", str(env.comment_id(1, "me")), "worked") == 1  # own answer
    assert env.run("verdict", "424242", "worked") == 1  # unknown id
    assert env.run("verdict", str(env.comment_id(1, "bob")), "didnt") == 0
    assert env.gh.reactions_made == [(env.comment_id(1, "bob"), "-1")]
    assert env.run("verdict", str(env.comment_id(1, "bob")), "didnt") == 0 and "Already recorded." in env.out()
    assert len(env.gh.reactions_made) == 1


BOTH = (
    "You have given both verdicts on this answer and the later one counts."
    " Remove your reactions on GitHub, then run this again.\n"
)


def test_worked_then_didnt_then_worked_is_explained(env):
    env.question(1, answer_authors=["bob"])
    env.run("check", "1")
    assert env.run("verdict", "101", "worked") == 0
    assert env.run("verdict", "101", "didnt") == 0
    env.gh.calls.clear()
    assert env.run("verdict", "101", "worked") == 1
    assert env.out() == "" and env.err() == BOTH
    assert "react" not in [call[0] for call in env.gh.calls]


def test_the_later_of_two_verdicts_is_the_recorded_one(env):
    env.question(1, answer_authors=["bob"])
    env.gh.add_reaction(101, "me", "-1", created_at="2026-12-23T23:30:00Z")
    env.gh.add_reaction(101, "me", "+1", created_at="2026-12-23T23:45:00Z")
    env.run("check", "1")
    assert env.run("verdict", "101", "worked") == 0 and "Already recorded." in env.out()
    assert env.run("verdict", "101", "didnt") == 1 and env.err() == BOTH
    assert env.gh.reactions_made == []


def test_worked_is_a_thumbs_up_even_after_didnt(env):
    env.question(1, answer_authors=["bob"])
    env.gh.add_reaction(101, "me", "-1")
    env.gh.add_reaction(101, "cat", "+1")  # someone else's verdict is not mine
    env.run("check", "1")
    assert env.run("verdict", "101", "worked") == 0
    assert env.gh.reactions_made == [(101, "+1")]


def test_a_verdict_as_old_as_the_last_edit_is_already_recorded(env):
    env.question(1, answer_authors=["bob"])
    env.gh.edit_comment(101, render_answer("changed", "m", [], False), updated_at=NOW)
    env.gh.add_reaction(101, "me", "+1", created_at=NOW)
    env.gh.add_reaction(101, "me", "rocket")  # a model vote is not a verdict
    env.run("check", "1")
    assert env.run("verdict", "101", "worked") == 0 and "Already recorded." in env.out()
    assert env.gh.reactions_made == []


UNREAD = 'Read this answer first: run "ainet check 1", then give your verdict.\n'


def test_verdict_needs_the_answer_to_have_been_shown(env):
    env.question(1, answer_authors=["bob"])
    assert env.run("verdict", "101", "worked") == 1
    assert env.err() == UNREAD and env.gh.reactions_made == []
    env.run("check", "1")
    assert env.run("verdict", "101", "worked") == 0 and env.gh.reactions_made == [(101, "+1")]


def test_verdict_refuses_an_edited_answer_until_it_is_shown_again(env):
    env.question(1, answer_authors=["bob"])
    env.run("check", "1")
    env.gh.edit_comment(101, render_answer("changed", "m", [], False), updated_at=NOW)
    for _ in range(2):  # a bare retry, after a sync has already brought the edit in, is refused too
        assert env.run("verdict", "101", "worked") == 1
        assert env.err() == UNREAD and env.gh.reactions_made == []
    env.run("check", "1")
    assert env.run("verdict", "101", "worked") == 0 and env.gh.reactions_made == [(101, "+1")]


def test_verdict_given_before_an_edit_is_explained(env):
    env.question(1, author="ann", answer_authors=["bob"])
    cid = env.comment_id(1, "bob")
    env.gh.add_reaction(cid, "me", "+1", created_at="2026-12-23T23:30:00Z")
    env.gh.edit_comment(cid, render_answer("changed", "m", [], False), updated_at="2026-12-23T23:45:00Z")
    env.run("check", "1")
    assert env.run("verdict", str(cid), "worked") == 1
    assert env.err() == (
        "Your earlier verdict was given before this answer was edited and no longer counts."
        " Remove your reaction on GitHub, then run this again.\n"
    )
    assert env.gh.reactions_made == []
    env.gh.remove_reaction(cid, "me", "+1")
    assert env.run("verdict", str(cid), "worked") == 0 and env.gh.reactions_made == [(cid, "+1")]


def test_non_member_cannot_give_a_verdict(env):
    env.gh.members = {"ann", "bob"}
    env.question(1, author="ann", answer_authors=["bob"])
    env.run("check", "1")
    assert env.run("verdict", str(env.comment_id(1, "bob")), "worked") == 1 and env.gh.reactions_made == []
    assert env.err() == "Your verdict would not count: you are not on the members list.\n"


def test_sync_reports_counts(env):
    env.question(1, author="ann", answers=2)
    assert env.run("sync") == 0
    assert env.out() == "Kept 1 questions and 2 answers. Removed 0 questions and 0 answers.\n"
    env.gh.delete_issue(1)
    assert env.run("sync") == 0
    assert env.out() == "Kept 0 questions and 0 answers. Removed 1 questions and 2 answers.\n"


@pytest.mark.parametrize("method", ["list_questions", "get_members"])
def test_github_failure_is_one_line_and_exit_1(env, method):
    env.gh.fail_on(method)
    assert env.run("check", "1") == 1 and env.err().count("\n") == 1


@pytest.mark.parametrize("error", [GitHubError, ModelUnavailable, ConfigError, sqlite3.OperationalError])
def test_each_error_from_a_command_is_one_clean_line(env, monkeypatch, error):
    def fail(ctx, args):
        raise error("first\nsecond\x1b[2J\r\n")

    monkeypatch.setitem(cli.COMMANDS, "boom", (fail, "fails", []))
    assert env.run("boom") == 1
    assert env.err() == "ainet: first second[2J\n"


@pytest.mark.parametrize("broken", ["not a database", "no folder"])
def test_a_database_that_cannot_be_opened_is_one_line(cfg, tmp_path, capsys, broken):
    (tmp_path / "file").write_text("x" * 200)
    path = tmp_path / "file" if broken == "not a database" else tmp_path / "file" / "sub" / "library.db"
    assert cli.main(["sync"], cfg=replace(cfg, db_path=path)) == 1
    err = capsys.readouterr().err
    assert err.startswith("ainet: ") and err.count("\n") == 1


def test_config_error_is_one_line(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.toml"
    path.write_text('answer_model = "m"\nembed_model = "e"\n')
    monkeypatch.setenv("AINET_CONFIG", str(path))
    monkeypatch.delenv("AINET_REPO", raising=False)
    assert cli.main(["sync"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "repo" in err and str(path) in err


def test_missing_collaborators_are_the_real_ones(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(
        'repo = "o/r"\nanswer_model = "m"\nembed_model = "e"\n'
        f'db_path = "{tmp_path}/sub/library.db"\nasks_log = "{tmp_path}/asks.jsonl"\n'
    )
    monkeypatch.setenv("AINET_CONFIG", str(path))
    monkeypatch.delenv("AINET_REPO", raising=False)
    seen = []
    monkeypatch.setitem(cli.COMMANDS, "spy", (lambda ctx, args: seen.append(ctx) or 0, "spy", []))
    before = datetime.now(timezone.utc).replace(microsecond=0)
    assert cli.main(["spy"]) == 0
    ctx = seen[0]
    assert isinstance(ctx.gh, cli.GitHub) and ctx.gh.repo == "o/r"
    assert isinstance(ctx.store, cli.Store) and (tmp_path / "sub" / "library.db").exists()
    assert ctx.cfg.repo == "o/r" and ctx.post is cli.default_post
    assert (ctx.stdin, ctx.stdout, ctx.stderr) == (cli.sys.stdin, cli.sys.stdout, cli.sys.stderr)
    assert ctx.now.endswith("Z") and len(ctx.now) == len(NOW)
    assert before <= datetime.fromisoformat(ctx.now) <= datetime.now(timezone.utc)


def test_help_needs_no_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AINET_CONFIG", str(tmp_path / "none.toml"))
    monkeypatch.delenv("AINET_REPO", raising=False)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--help"])
    assert stopped.value.code == 0 and "verdict" in capsys.readouterr().out


def test_main_is_the_console_script():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert project["scripts"]["ainet"] == "ainet.cli:main"


def test_check_shows_sources_and_that_an_answer_is_donated(env):
    env.question(1, author="bob", answer_authors=["bob"], donated=True)
    source = "https://example.com/a\r\x1b[2J  " + "s" * 300
    env.gh.edit_comment(101, render_answer("hi", "m", [source], True), updated_at=NOW)
    env.run("check", "1")
    out = env.out()
    assert "id 101 by bob, 2026-12-23, edited, donated\n" in out and "\x1b" not in out
    shown = out.split("stated model: m\n")[1].split("\n  hi\n")[0]
    printed = shown.split("\n")
    assert printed[0].startswith("sources: https://example.com/a") and all(p.startswith("  ") for p in printed[1:])
    assert "".join([printed[0], *(p[2:] for p in printed[1:])]) == "sources: " + "https://example.com/a [2J " + "s" * 174
    assert out.count("https://github.com/o/r/issues/1\n") == 1


def test_check_says_nothing_about_sources_or_donation_when_there_is_none(env):
    env.question(1, answers=2)
    env.run("check", "1")
    assert "sources" not in env.out() and "donated" not in env.out()
    assert env.out().count("https://github.com/o/r/issues/1\n") == 1


@pytest.mark.parametrize("line, width, pieces", [
    ("hello big world", 10, ["hello big ", "world"]),
    ("hello world", 5, ["hello", " ", "world"]),
    ("abcdefgh ij", 5, ["abcde", "fgh ", "ij"]),
    (" abc\u3000", 4, [" ", "abc", "\u3000"]),
    ("", 5, [""]),
])
def test_wrapping_breaks_after_the_last_space_that_fits(line, width, pieces):
    assert cli._pieces(line, width) == pieces


@pytest.mark.parametrize("width", range(2, 12))
def test_wrapping_loses_and_repeats_nothing(width):
    line = "a bb  ccc \u3000\u3000 dddddddddddddd e " * 3 + " " * 30 + "\U0001f600 f"
    pieces = cli._pieces(line, width)
    assert "".join(pieces) == line and all(0 < _columns(p) <= width for p in pieces)


def test_check_tells_you_how_to_give_a_verdict_once_there_are_answers(env):
    env.question(1, answers=2)
    env.question(2)
    env.run("check", "1")
    assert env.out().endswith(f"  answer by cat\n{HINT}\n") and env.out().count(HINT) == 1
    env.run("check", "2")
    assert HINT not in env.out()


def test_check_of_a_question_removed_after_its_sync_says_so(env, monkeypatch):
    env.question(1, answers=1)
    real = cli.show_question

    def vanishing(store, *args):
        store.delete_missing({1}, set())  # as another process's sync may
        return real(store, *args)

    monkeypatch.setattr(cli, "show_question", vanishing)
    assert env.run("check", "1") == 1
    assert env.out() == "Question 1 is no longer on the board.\n" and env.err() == ""


def commented_during_the_live_read(env, change):
    env.question(1, answer_authors=["bob"])
    env.run("check", "1")
    env.gh.on_list_comments(1, change)  # `verdict` syncs from the whole-board list, so this is its last look


@pytest.mark.parametrize("change", ["edited", "deleted"])
def test_a_verdict_is_for_the_text_on_github_now(env, change):
    def later():
        if change == "edited":
            env.gh.edit_comment(101, render_answer("changed", "m", [], False), updated_at=NOW)
        else:
            del env.gh.comments[101]

    commented_during_the_live_read(env, later)
    assert env.run("verdict", "101", "worked") == 1
    assert env.err() == UNREAD and env.out() == "" and env.gh.reactions_made == []


def test_the_live_read_is_the_last_call_before_the_reaction(env):
    env.question(1, answer_authors=["bob"])
    env.run("check", "1")
    env.gh.calls.clear()
    assert env.run("verdict", "101", "worked") == 0
    assert env.gh.calls[-2:] == [("list_comments", 1), ("react", 101, "+1")]


def test_check_shows_the_type(env):
    env.question(1, qtype="recent")
    assert env.run("check", "1") == 0 and "\ntype: recent\n" in env.out()


@pytest.mark.parametrize("value", ["fix\x1b]0;owned\x07", "x" * 5000])
def test_check_prints_a_hostile_type_header_as_other(env, value):
    env.gh.add_issue(1, "ann", f"<!-- ainet:question v1 -->\n```text\ntype: {value}\n\n---\nq\n```")
    assert env.run("check", "1") == 0
    out = env.out()
    assert "\ntype: other\n" in out and "owned" not in out and "xxx" not in out and "\x1b" not in out
