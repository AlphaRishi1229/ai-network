from dataclasses import replace

import pytest


def without_models(env, *keys):
    env.cfg = replace(env.cfg, **{key: "" for key in keys})


@pytest.mark.parametrize("argv, absent, named", [
    (("ask", "why?"), ("embed_model",), "embed_model"),
    (("ask", "why?"), ("answer_model", "embed_model"), "embed_model"),
    (("serve",), ("answer_model",), "answer_model"),
    (("serve", "--once"), ("embed_model",), "embed_model"),
    (("serve",), ("answer_model", "embed_model"), "answer_model and embed_model"),
])
def test_a_command_without_its_model_refuses_before_doing_anything(env, argv, absent, named):
    without_models(env, *absent)
    assert env.run(*argv) == 1
    line, = env.err().splitlines()
    assert named in line and line.endswith("Run ainet setup.")
    assert all(key in absent or key not in line for key in ("answer_model", "embed_model"))
    assert not env.gh.calls and not env.post.calls and not env.out()


def test_ask_works_with_only_the_matching_model(env):
    without_models(env, "answer_model")
    env.stdin("y")
    assert env.run("ask", "why?") == 0
    assert env.gh.created


@pytest.mark.parametrize("argv", [("sync",), ("stats",), ("check", "1"), ("verdict", "101", "worked")])
def test_reading_commands_work_with_no_models(env, argv):
    without_models(env, "answer_model", "embed_model")
    env.question(1, answers=1)
    if argv[0] == "verdict":
        assert env.run("check", "1") == 0
    assert env.run(*argv) == 0, env.err()
    assert not env.post.calls


def test_donate_works_with_no_models(env, tmp_path):
    without_models(env, "answer_model", "embed_model")
    (tmp_path / "q.txt").write_text("why?")
    (tmp_path / "a.txt").write_text("because")
    env.stdin("y")
    argv = ("donate", "--question-file", str(tmp_path / "q.txt"), "--answer-file", str(tmp_path / "a.txt"))
    assert env.run(*argv, "--model", "claude") == 0, env.err()
    assert env.gh.created and env.gh.posted_comments and not env.post.calls
