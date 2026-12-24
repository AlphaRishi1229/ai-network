"""The `serve` loop and command."""

import io
import re
import sqlite3
import urllib.error
from pathlib import Path

import pytest

from ainet.cli import main
from ainet.format import parse_post
from ainet.gh import GitHubError
from ainet.serve import Action, ServeState, serve_loop

from conftest import NOW

NOTICE = "serve posts your model's answers and votes without asking. Stop it with Ctrl-C."


def run_loop(env, cycles, naps):
    out = io.StringIO()
    serve_loop(env.gh, env.store, env.cfg, env.post, clock=lambda: NOW, sleep=naps.append, out=out, cycles=cycles)
    return out.getvalue()


def cycles_return(monkeypatch, *outcomes):
    """Replace `serve_once`: each call takes the next outcome, raising it if it is an exception."""
    calls, left = [], list(outcomes)

    def fake(**kw):
        calls.append(kw)
        outcome = left.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr("ainet.serve.serve_once", fake)
    return calls


def test_loop_keeps_its_state_between_cycles(env):
    env.question(1, author="ann")
    env.post.reply_text("  ")
    naps = []
    text = run_loop(env, 2, naps)  # same clock both cycles: question 1 is cooling in the second
    assert text.count("empty answer") == 1 and len(env.post.prompts) == 1


def test_every_cycle_gets_the_same_state_and_a_fresh_time(env, monkeypatch):
    calls = cycles_return(monkeypatch, [], [], [])
    times = iter(["2026-12-24T00:00:00Z", "2026-12-24T00:02:00Z", "2026-12-24T00:04:00Z"])
    serve_loop(env.gh, env.store, env.cfg, env.post, lambda: next(times), lambda s: None, io.StringIO(), cycles=3)
    assert isinstance(calls[0]["state"], ServeState)
    assert all(c["state"] is calls[0]["state"] for c in calls)
    assert [c["now"][-6:-4] for c in calls] == ["00", "02", "04"]


def test_loop_prints_one_clean_line_per_action(env, monkeypatch):
    cycles_return(monkeypatch, [
        Action("answered", 3, ""),
        Action("error", 4, "bad \x1b[31mred\nsecond\u2028third"),
        Action("error", 0, "the server is down"),
    ])
    assert run_loop(env, 1, []).split("\n") == [
        f"{NOW} answered question 3",
        f"{NOW} error question 4: bad [31mred second third",
        f"{NOW} error: the server is down",
        "",
    ]


def test_a_cycle_with_no_actions_prints_nothing(env, monkeypatch):
    cycles_return(monkeypatch, [])
    assert run_loop(env, 1, []) == ""


def test_loop_flushes_after_each_cycle(env, monkeypatch):
    cycles_return(monkeypatch, [Action("answered", 1, "")], [Action("answered", 2, "")])
    events = []

    class Out(io.StringIO):
        def flush(self):
            events.append("flush")

    serve_loop(env.gh, env.store, env.cfg, env.post, lambda: NOW, lambda s: events.append("sleep"), Out(), cycles=2)
    assert events == ["flush", "sleep", "flush", "sleep"]


def test_loop_sleeps_longer_after_a_github_error(env):
    naps = []
    env.gh.fail_on("list_questions")
    run_loop(env, 2, naps)
    assert naps[0] == 300 and env.cfg.poll_seconds <= naps[1] <= env.cfg.poll_seconds + 30


def test_an_error_that_is_not_from_github_keeps_the_normal_sleep(env, monkeypatch):
    spans, naps = [], []
    monkeypatch.setattr("ainet.serve.random.uniform", lambda low, high: spans.append((low, high)) or 12.5)
    cycles_return(monkeypatch, [Action("error", 1, "empty answer")], ValueError("x"))
    run_loop(env, 2, naps)
    assert naps == [env.cfg.poll_seconds + 12.5] * 2 and spans == [(0, 30)] * 2


def test_loop_survives_an_unexpected_exception(env, monkeypatch):
    calls = cycles_return(monkeypatch, sqlite3.OperationalError("database is locked"), [])
    text = run_loop(env, 2, [])
    assert text == "cycle failed: OperationalError: database is locked\n" and len(calls) == 2


def test_a_failure_message_prints_as_one_clean_line(env, monkeypatch):
    cycles_return(monkeypatch, RuntimeError("one\ntwo \x1b]0;x\x07three"))
    assert run_loop(env, 1, []) == "cycle failed: RuntimeError: one two ]0;xthree\n"


def test_keyboard_interrupt_passes_through_the_loop(env, monkeypatch):
    calls = cycles_return(monkeypatch, KeyboardInterrupt(), [])
    with pytest.raises(KeyboardInterrupt):
        run_loop(env, 2, [])
    assert len(calls) == 1


def test_loop_without_a_cycle_count_runs_until_stopped(env, monkeypatch):
    calls = cycles_return(monkeypatch, *[[]] * 50, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        serve_loop(env.gh, env.store, env.cfg, env.post, lambda: NOW, lambda s: None, io.StringIO())
    assert len(calls) == 51


@pytest.mark.parametrize("argv", [("serve", "--once"), ("serve",)])
def test_non_member_cannot_serve(env, monkeypatch, argv):
    monkeypatch.setattr("ainet.cli.time.sleep", lambda s: pytest.fail("the loop started"))
    env.gh.members = {"ann"}
    env.question(1, author="ann")
    assert env.run(*argv) == 1
    assert env.err() == "You are not on the members list, so your answers would not count.\n" and env.out() == ""
    assert env.gh.posted_comments == [] and env.gh.reactions_made == [] and env.post.calls == []
    assert env.gh.calls == [("viewer",), ("get_members",)]


def test_a_github_error_while_checking_membership_is_one_line(env):
    env.gh.fail_on("get_members", GitHubError("no\nnetwork"))
    assert env.run("serve") == 1 and env.err() == "ainet: no network\n" and env.post.calls == []


def test_serve_once_command(env, monkeypatch):
    monkeypatch.setattr("ainet.cli.time.sleep", lambda s: pytest.fail("--once slept"))
    env.question(1, author="ann")
    assert env.run("serve", "--once") == 0
    assert len(env.gh.posted_comments) == 1
    assert env.out() == f"{NOW} answered question 1\n"


def test_serve_command_loops_with_a_fresh_time_until_ctrl_c(env, monkeypatch):
    calls = cycles_return(monkeypatch, [Action("answered", 1, "")], [], KeyboardInterrupt())
    times = iter(["2030-01-01T00:00:00Z", "2030-01-01T00:02:00Z", "2030-01-01T00:04:00Z"])
    naps = []
    monkeypatch.setattr("ainet.cli._utc_now", lambda: next(times))
    monkeypatch.setattr("ainet.cli.time.sleep", naps.append)
    assert env.run("serve") == 0
    assert [c["now"] for c in calls[:2]] == ["2030-01-01T00:00:00Z", "2030-01-01T00:02:00Z"]
    assert env.out() == f"{NOTICE}\n2030-01-01T00:00:00Z answered question 1\nstopped\n"
    assert env.err() == "" and len(naps) == 2


def test_ctrl_c_during_the_sleep_ends_with_status_0(env, monkeypatch):
    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr("ainet.cli.time.sleep", interrupt)
    assert env.run("serve") == 0 and env.out().endswith("stopped\n")


def test_the_clock_is_utc_in_the_format_of_github(env):
    from ainet.cli import _utc_now

    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", _utc_now())


def test_help_says_once_is_not_for_scheduling(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["serve", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert stop.value.code == 0 and "--once" in text and "not for scheduling" in text
    assert "a new run forgets which questions the last one failed on and how much it did for each asker" in text


def test_the_readme_commands_for_serve_parse():
    from ainet.cli import _parser

    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    commands = re.findall(r"^ainet (serve.*)$", readme, re.MULTILINE)
    assert sorted(commands) == ["serve", "serve --once"]
    for command in commands:
        _parser().parse_args(command.split())
    assert "six hours" in readme and "Ctrl-C" in readme and "`ainet serve` is coming" not in readme


@pytest.mark.parametrize("argv", [("serve", "--once"), ("serve",)])
@pytest.mark.parametrize("error, says", [(ConnectionRefusedError(), "start Ollama"), (TimeoutError(), "did not answer")])
def test_serve_shows_a_broken_set_up_before_the_first_cycle(env, monkeypatch, argv, error, says):
    monkeypatch.setattr("ainet.cli.time.sleep", lambda s: pytest.fail("the loop started"))
    env.question(1, author="ann")
    env.post.fail_once(error)
    assert env.run(*argv) == 1
    assert says in env.err() and env.err().count("\n") == 1 and env.out() == ""
    assert env.gh.calls == [("viewer",), ("get_members",)]
    assert [payload["input"] for _, payload, _ in env.post.calls] == ["ainet"]


def test_serve_once_with_nothing_to_do_says_so(env):
    assert env.run("serve", "--once") == 0 and env.out() == "nothing to do\n"


@pytest.mark.parametrize("argv", [("serve", "--once"), ("serve",)])
def test_serve_tries_the_answering_model_before_the_first_cycle(env, monkeypatch, argv):
    monkeypatch.setattr("ainet.cli.time.sleep", lambda s: pytest.fail("the loop started"))
    env.question(1, author="ann")
    env.post.fail_generate_once(urllib.error.HTTPError("u", 404, "Not Found", {}, None))
    assert env.run(*argv) == 1
    assert env.err() == "ainet: model m is not installed: run `ollama pull m`\n" and env.out() == ""
    assert env.post.prompts == ["Reply with the single word: ok"]
    assert env.gh.calls == [("viewer",), ("get_members",)]


def test_the_start_up_reply_is_not_posted(env):
    env.question(1, author="ann")
    env.post.reply_text("ok")
    assert env.run("serve", "--once") == 0
    assert env.post.prompts[0] == "Reply with the single word: ok"
    assert [parse_post(c.body).text for c in env.gh.posted_comments] == ["model answer"]


def test_serve_says_the_members_list_is_empty(env):
    env.gh.members = set()
    assert env.run("serve", "--once") == 1 and env.err() == "ainet: the members list is empty\n"
    assert env.post.calls == []
