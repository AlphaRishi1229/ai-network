import pytest

from ainet.cli import MAX_DONATED_ANSWER_CHARS
from ainet.format import parse_post, render_answer, render_question

POSTED = "Posted your answer on question 1. See it with: ainet check 1\n"


def answer(env, tmp_path, *extra, number="1", text="A.", model="x"):
    path = tmp_path / "answer.txt"
    path.write_text(text, encoding="utf-8")
    return env.run("answer", number, "--answer-file", str(path), "--model", model, *extra)


@pytest.mark.parametrize("extra, sources", [([], "none"), (["--source", "one", "--source", "two"], "one, two")])
def test_answer_posts_one_donated_answer_after_y(env, tmp_path, extra, sources):
    env.question(1, author="me")
    env.stdin("y")
    assert answer(env, tmp_path, *extra, text="\ufeff ask @octocat \n", model="human") == 0
    [comment] = env.gh.posted_comments
    post = parse_post(comment.body)
    assert comment.issue == 1 and post.kind == "answer" and post.text == "ask @octocat"
    assert post.fields == {"model": "human", "sources": sources, "donated": "true"}
    assert env.out().endswith(POSTED) and env.gh.created == [] and env.post.calls == []


def test_the_preview_is_exactly_what_is_posted(env, tmp_path):
    env.question(1, author="me")
    env.stdin("y")
    assert answer(env, tmp_path) == 0
    assert env.out() == (
        "Repository: o/r\nPosting as: me\nAnswer to question 1: Q: question 1\n"
        f"{env.gh.posted_comments[0].body}\n"
        "Everything you post is public and cannot be fully removed.\n"
        f"Post? [y/N] {POSTED}"
    )


def test_a_hostile_title_is_cleaned_in_the_preview(env, tmp_path):
    hostile = "why\x1b[2J\r\nPost? @bob\u202e #3"
    env.gh.add_issue(1, "me", render_question(hostile, qtype="other"), title=f"Q: {hostile}")
    env.stdin("n")
    assert answer(env, tmp_path) == 0
    assert "Answer to question 1: Q: why[2J Post? @\u200bbob #\u200b3\n" in env.out()


@pytest.mark.parametrize("question, number, message", [
    ({"author": "ann"}, "1", "You can only add an answer to a question you asked. Other members' questions are"
     " answered by ainet serve with a local model."),
    ({"author": "me"}, "2", "2 is not a question on the board."),
    ({"author": "me"}, "0", "0 is not a question on the board."),
    ({"author": "me"}, "-3", "-3 is not a question on the board."),
    ({"author": "me"}, str(2**64), f"{2**64} is not a question on the board."),
    ({"author": "me", "state": "closed"}, "1", "Question 1 is closed."),
    ({"author": "me", "age_hours": 24 * 91}, "1", "Question 1 has expired."),
])
def test_refusals_about_the_question(env, tmp_path, question, number, message):
    env.question(1, **question)
    env.stdin("y")
    assert answer(env, tmp_path, number=number) == 1
    assert env.err() == message + "\n" and env.out() == "" and env.gh.posted_comments == []


@pytest.mark.parametrize("kwargs, message", [
    ({"text": " \x00 "}, "The answer is blank."),
    ({"text": "x" * 20001}, "The answer is longer than 20000 characters."),
    ({"model": "\u200b \x1b"}, "The model name is blank."),
    ({"text": "`" * 33}, "The answer has too many backticks in a row to be posted."),
])
def test_refusals_about_the_answer_come_before_any_call(env, tmp_path, kwargs, message):
    env.stdin("y")
    assert answer(env, tmp_path, **kwargs) == 1
    assert env.err() == message + "\n" and env.out() == "" and env.gh.calls == []


@pytest.mark.parametrize("content", [None, b"\xff\xfe not UTF-8"])
def test_an_unreadable_answer_file_is_one_line(env, tmp_path, content):
    path = tmp_path / "bad.txt"
    if content is not None:
        path.write_bytes(content)
    assert env.run("answer", "1", "--answer-file", str(path), "--model", "x") == 1 and env.gh.calls == []
    assert env.err().startswith("Could not read the answer file: ") and env.err().count("\n") == 1


def test_a_secret_is_refused_unless_allowed(env, tmp_path):
    env.question(1, author="me")
    env.stdin("y")
    assert answer(env, tmp_path, text="password = hunter2hunter2") == 1 and env.gh.calls == []
    assert "--allow-flagged" in env.err() and "hunter2" not in env.err()
    env.stdin("y")
    assert answer(env, tmp_path, "--allow-flagged", text="password = hunter2hunter2") == 0
    assert len(env.gh.posted_comments) == 1


@pytest.mark.parametrize("tty, stdout_tty", [(False, True), (True, False)])
def test_answer_needs_a_terminal(env, tmp_path, tty, stdout_tty):
    env.question(1, author="me")
    env.stdin("y", tty=tty)
    path = tmp_path / "answer.txt"
    path.write_text("A.", encoding="utf-8")
    assert env.run("answer", "1", "--answer-file", str(path), "--model", "x", stdout_tty=stdout_tty) == 1
    assert env.err() == "Refusing to post: confirmation needs a terminal.\n" and env.gh.posted_comments == []


@pytest.mark.parametrize("typed", ["", "n", "Y", "yes", " y"])
def test_anything_but_y_posts_nothing(env, tmp_path, typed):
    env.question(1, author="me")
    env.stdin(typed)
    assert answer(env, tmp_path) == 0
    assert env.out().endswith("Post? [y/N] Not posted.\n") and env.gh.posted_comments == []


def test_an_answer_already_there_is_not_posted_again(env, tmp_path):
    env.question(1, author="me")
    there = render_answer("A.", "x", [], True).replace("\n", "\r\n")  # as GitHub may give it back
    env.gh.add_comment(1, 5, "Me", there)
    env.stdin("y")
    assert answer(env, tmp_path) == 0
    assert env.out() == "This answer is already on question 1.\n" and env.gh.posted_comments == []


def test_a_different_second_answer_is_allowed(env, tmp_path):
    env.question(1, author="me")
    for text in ("A.", "B."):
        env.stdin("y")
        assert answer(env, tmp_path, text=text) == 0
    assert [parse_post(c.body).text for c in env.gh.posted_comments] == ["A.", "B."]


def test_the_same_answer_by_another_account_does_not_block_the_post(env, tmp_path):
    env.question(1, author="me")
    env.gh.add_comment(1, 5, "bob", render_answer("A.", "x", [], True))
    env.stdin("y")
    assert answer(env, tmp_path) == 0 and len(env.gh.posted_comments) == 1


@pytest.mark.parametrize("argv, shown", [
    (["--help"], ["add an answer to a question you asked"]),
    (["answer", "--help"], ["--answer-file", "--source", "--allow-flagged", '"human"']),
])
def test_help_lists_the_command(env, capsys, argv, shown):
    with pytest.raises(SystemExit) as stopped:
        env.run(*argv)
    out = capsys.readouterr().out
    assert stopped.value.code == 0 and all(part in out for part in shown)


@pytest.mark.parametrize("extra", [["--source", "https://x/?t=ghp_" + "a" * 36], ["--model", "ghp_" + "a" * 36]])
def test_a_secret_in_the_source_or_the_model_is_refused(env, tmp_path, extra):
    env.question(1, author="me")
    env.stdin("y")
    assert answer(env, tmp_path, *extra) == 1
    assert "--allow-flagged" in env.err() and env.gh.calls == [] and env.out() == ""


def test_control_characters_in_the_model_and_sources_are_not_posted(env, tmp_path):
    env.question(1, author="me")
    env.stdin("y")
    assert answer(env, tmp_path, "--source", "s\x07one", "--source", "two\u200b", model="m\x1bn") == 0
    post = parse_post(env.gh.posted_comments[0].body)
    assert post.fields["model"] == "mn" and post.fields["sources"] == "sone, two" and "\x1b" not in env.out()


@pytest.mark.parametrize("over, status", [(0, 0), (1, 1)])
def test_the_length_limit(env, tmp_path, over, status):
    env.question(1, author="me")
    env.stdin("y")
    assert answer(env, tmp_path, text="x" * (MAX_DONATED_ANSWER_CHARS + over)) == status
    assert len(env.gh.posted_comments) == 1 - over


def at_the_prompt(env, do):
    """Type y, running `do` as the program reads it."""
    stream = env.stdin("y")
    read = stream.readline
    stream.readline = lambda: (do(), read())[1]


@pytest.mark.parametrize("changed", [{"state": "closed"}, {"user": {"login": "ann"}}, {"user": None}])
def test_a_question_that_changed_while_the_prompt_waited_gets_no_post(env, tmp_path, changed):
    env.question(1, author="me")
    at_the_prompt(env, lambda: env.gh.issues[1].update(changed))
    assert answer(env, tmp_path) == 1
    assert env.err() == "Question 1 changed on GitHub while you were reading. Nothing was posted. Run this again.\n"
    assert env.gh.posted_comments == []


@pytest.mark.parametrize("login", ["me", "Me"])
def test_the_question_is_read_once_between_y_and_the_post(env, tmp_path, login):
    env.gh.login = login
    env.question(1, author=login)
    before = []
    at_the_prompt(env, lambda: before.extend(env.gh.calls))
    assert answer(env, tmp_path) == 0
    assert [c[:2] for c in env.gh.calls[len(before):]] == [("get_question", 1), ("create_comment", 1)]
