"""The `env` helpers that later command tasks rely on."""

import pytest

from ainet.format import parse_post
from ainet.llm import VOTE_RULES
from ainet.sync import sync
from conftest import NOW, FakePost


def test_env_stdin_is_a_terminal_with_nothing_typed_by_default(env):
    assert env._stdin.isatty() and env._stdin.read() == ""


def test_env_stdin_holds_the_typed_lines(env):
    stream = env.stdin("y", "two", tty=False)
    assert stream is env._stdin and not stream.isatty()
    assert stream.readline() == "y\n" and stream.read() == "two\n"


def test_env_run_keeps_only_the_latest_output(env):
    env.question(1)
    env.run("check", "1")
    assert env.run("check", "99") == 1
    assert env.out() == "" and "99" in env.err()


def test_env_asks_parses_the_log(env):
    assert env.asks() == []
    env.cfg.asks_log.write_text('{"number": 1}\n{"number": 2}\n')
    assert env.asks() == [{"number": 1}, {"number": 2}]


def test_env_question_writes_only_to_github(env):
    env.question(2, answers=3, age_hours=5)
    assert env.store.questions() == [] and env.gh.issues[2]["created_at"] == "2026-12-23T19:00:00Z"
    sync(env.gh, env.store, NOW)
    assert env.store.question(2).text == "question 2"
    assert [(a.comment_id, a.author, a.created_at, a.text) for a in env.store.answers(2)] == [
        (201, "bob", "2026-12-23T19:01:00Z", "answer by bob"),
        (202, "cat", "2026-12-23T19:02:00Z", "answer by cat"),
        (203, "dan", "2026-12-23T19:03:00Z", "answer by dan"),
    ]


def test_env_question_donated_marks_question_and_answers(env):
    env.question(1, author="cat", answer_authors=["bob"], donated=True, state="closed")
    sync(env.gh, env.store, NOW)
    question = env.store.question(1)
    assert question.donated and question.closed and question.author == "cat"
    assert env.store.answer(101).donated


def test_env_comment_id_and_answer_text(env):
    env.question(3, answer_authors=["cat", "bob"], answer_texts={"bob": "mine"})
    assert env.comment_id(3, "bob") == 302 and env.answer_text(3, "bob") == "mine"
    assert env.answer_text(3, "cat") == "answer by cat"


def test_env_library_entry_is_an_answered_question_two_days_old(env):
    env.library_entry("how?", "like so", 4, author="cat", answer_author="dan")
    assert env.gh.issues[4]["created_at"] == "2026-12-22T00:00:00Z"
    assert env.gh.issues[4]["user"] == {"login": "cat"}
    assert parse_post(env.gh.issues[4]["body"]).text == "how?" and env.answer_text(4, "dan") == "like so"


def test_env_vector_of_is_the_vector_of_the_question_text(env):
    env.question(1, text="why?")
    assert env.vector_of(1) == FakePost.vector("why?")


def test_env_args_are_for_serve_once_and_keep_their_state(env):
    args = env.args
    assert set(args) == {"gh", "store", "cfg", "post", "now", "state"}
    assert args["gh"] is env.gh and args["now"] == NOW
    args["state"].retry_after[1] = NOW
    assert env.args["state"].retry_after == {1: NOW} and env.args["state"].vote_retry_after == {}


def test_fake_post_fails_every_generate_until_told_to_stop(fake_post):
    fake_post.fail_every_generate(TimeoutError())
    for _ in range(2):
        with pytest.raises(TimeoutError):
            fake_post("u/api/generate", {"prompt": "p"}, 1)
    assert fake_post("u/api/embed", {"input": "x"}, 1) and fake_post.prompts == ["p", "p"]


def test_fake_post_stop_failing_lets_generate_reply_again(fake_post):
    fake_post.fail_every_generate(TimeoutError())
    fake_post.stop_failing()
    assert fake_post("u/api/generate", {"prompt": "p"}, 1) == {"response": "model answer"}


def test_fake_post_vote_reply_answers_vote_prompts_only(fake_post):
    fake_post.vote_reply("2")
    for _ in range(2):
        assert fake_post("u/api/generate", {"prompt": VOTE_RULES + "q"}, 1) == {"response": "2"}
    assert fake_post("u/api/generate", {"prompt": "p"}, 1) == {"response": "model answer"}


def test_fake_post_can_say_a_reply_was_cut_off(fake_post):
    fake_post.reply_text("half", cut_off=True)
    fake_post.reply_text("whole")
    assert fake_post("u/api/generate", {"prompt": "p"}, 1) == {"response": "half", "done_reason": "length"}
    assert fake_post("u/api/generate", {"prompt": "p"}, 1) == {"response": "whole", "done_reason": "stop"}
