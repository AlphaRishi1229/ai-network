import dataclasses
import json

import pytest

from ainet.format import parse_post, render_answer, title_for
from ainet.gh import GitHub, GitHubError
from ainet.textsafe import safe_title


def files(tmp_path, q="Q?", a="A."):
    question, answer = tmp_path / "question.txt", tmp_path / "answer.txt"
    question.write_text(q, encoding="utf-8")
    answer.write_text(a, encoding="utf-8")
    return ["--question-file", str(question), "--answer-file", str(answer)]


def test_donate_needs_y_on_a_terminal_and_calls_no_model(env, tmp_path):
    env.stdin("\n"); assert env.run("donate", *files(tmp_path), "--model", "x") == 0 and env.gh.created == []
    env.stdin("y\n", tty=False); assert env.run("donate", *files(tmp_path), "--model", "x") == 1
    assert env.gh.created == [] and env.post.calls == []
    assert env.err() == "Refusing to post: confirmation needs a terminal.\n"


def test_donate_needs_the_preview_on_a_terminal(env, tmp_path):
    env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", "x", stdout_tty=False) == 1
    assert env.gh.created == [] and env.gh.posted_comments == []
    assert env.err() == "Refusing to post: confirmation needs a terminal.\n"


def test_donate_posts_a_donated_question_and_answer(env, tmp_path):
    env.stdin("y\n")
    assert env.run("donate", *files(tmp_path, a="ask @octocat"), "--model", "big @model", "--source", "https://github.com/o/r") == 0
    title, qbody = env.gh.created[0]; abody = env.gh.posted_comments[0].body
    q, a = parse_post(qbody), parse_post(abody)
    assert q.fields["donated"] == "true" and a.fields["donated"] == "true" and a.text == "ask @octocat"
    assert a.fields["model"] == "big @model" and a.fields["sources"] == "https://github.com/o/r"
    assert title in env.out() and "o/r" in env.out() and "cannot be fully removed" in env.out()
    number = env.gh.posted_comments[0].issue
    assert number == max(env.gh.issues) and f"Posted question {number}." in env.out()
    # No sync, no model, and nothing in the asks log.
    assert [c[0] for c in env.gh.calls] == ["viewer", "get_members", "create_question", "create_comment"]
    assert env.post.calls == [] and env.asks() == [] and "not on the members list" not in env.out()


def test_preview_shows_exactly_what_is_posted_before_asking(env, tmp_path):
    env.cfg = dataclasses.replace(env.cfg, expiry_days=30)
    env.stdin("y\n")
    env.run("donate", *files(tmp_path, q="  why @bob #3?\nmore  \n", a="\n because \n"), "--model", "x")
    (title, qbody), abody, out = env.gh.created[0], env.gh.posted_comments[0].body, env.out()
    assert title == safe_title(title_for("why @bob #3?\nmore")) and "@\u200bbob" in title
    assert parse_post(qbody).text == "why @bob #3?\nmore" and parse_post(qbody).fields["expires-days"] == "30"
    assert parse_post(abody).text == "because" and parse_post(abody).fields["sources"] == "none"
    assert f"Repository: o/r\nPosting as: me\nTitle: {title}\n{qbody}\n{abody}\n" in out
    assert out.index("Everything you post is public and cannot be fully removed.") < out.index("Post? [y/N]")
    assert out.index(abody) < out.index("Post? [y/N]")


def test_everything_posted_has_control_characters_removed(env, tmp_path):
    env.stdin("y\n")
    args = files(tmp_path, q="q\x1b[2J", a="a\u202e!")
    env.run("donate", *args, "--model", "m\x1bn", "--source", "s\x07one", "--source", "two\u200b")
    (title, qbody), abody = env.gh.created[0], env.gh.posted_comments[0].body
    assert title == "Q: q[2J" and parse_post(qbody).text == "q[2J"
    answer = parse_post(abody)
    assert answer.text == "a!" and answer.fields["model"] == "mn" and answer.fields["sources"] == "sone, two"


@pytest.mark.parametrize("kwargs,extra", [
    ({"q": "x" * 2001}, []), ({"q": "  "}, []), ({"a": "x" * 20001}, []), ({"a": ""}, []), ({"a": "`" * 33}, []),
    ({}, ["--source", "https://x/?t=ghp_" + "a" * 36]), ({"a": "password = hunter2hunter2"}, []),
    ({"q": "\x1b \x00"}, []), ({"a": " \x00 "}, []), ({"q": "`" * 33}, []), ({"q": "password = hunter2hunter2"}, []),
    # Cleaning joins the two runs into 40 backticks, so rendering must come after it.
    ({"a": "`" * 20 + "\x00" + "`" * 20}, []),
])
def test_donate_checks_everything_before_any_call(env, tmp_path, kwargs, extra):
    env.stdin("y\n"); assert env.run("donate", *files(tmp_path, **kwargs), "--model", "x", *extra) == 1
    assert env.gh.calls == [] and env.post.calls == []
    assert env.err().count("\n") == 1 and "hunter2" not in env.err() and env.out() == ""


def test_the_refusals_say_why(env, tmp_path):
    env.run("donate", *files(tmp_path, a="`" * 33), "--model", "x")
    assert "too many backticks in a row" in env.err()
    env.run("donate", *files(tmp_path, a="password = hunter2hunter2"), "--model", "x")
    assert "assignment" in env.err() and "--allow-flagged" in env.err()


@pytest.mark.parametrize("model", ["", "  \n\t", "\u200b \x1b"])
def test_a_blank_model_name_is_refused_before_any_call(env, tmp_path, model):
    env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", model) == 1
    assert env.gh.calls == [] and env.post.calls == []
    assert env.err() == "The model name is blank.\n" and env.out() == ""


def test_the_longest_allowed_question_and_answer_are_accepted(env, tmp_path):
    env.stdin("y\n")
    assert env.run("donate", *files(tmp_path, q="x" * 2000, a="y" * 20000), "--model", "x") == 0
    assert len(env.gh.posted_comments) == 1


@pytest.mark.parametrize("which", ["--question-file", "--answer-file"])
@pytest.mark.parametrize("content", [None, b"\xff\xfe not UTF-8"])
def test_an_unreadable_file_is_one_line_and_exit_1(env, tmp_path, which, content):
    args = files(tmp_path)
    bad = tmp_path / "bad.txt"
    if content is not None:
        bad.write_bytes(content)
    args[args.index(which) + 1] = str(bad)
    assert env.run("donate", *args, "--model", "x") == 1 and env.gh.calls == []
    assert env.err().startswith("Could not read the ") and env.err().count("\n") == 1


def test_a_byte_order_mark_is_not_posted(env, tmp_path):
    env.stdin("y\n")
    env.run("donate", *files(tmp_path, q="\ufeffQ?"), "--model", "x")
    assert parse_post(env.gh.created[0][1]).text == "Q?"


def test_flagged_donation_can_be_allowed(env, tmp_path):
    env.stdin("y\n"); args = files(tmp_path, a="set password = hunter2hunter2 in the test fixture")
    assert env.run("donate", "--allow-flagged", *args, "--model", "x") == 0 and len(env.gh.created) == 1
    env.stdin("\n"); assert env.run("donate", "--allow-flagged", *args, "--model", "x") == 0
    assert len(env.gh.created) == 1 and "Post? [y/N]" in env.out()


def test_donate_reports_an_orphan_question(env, tmp_path):
    env.gh.fail_on("create_comment", times=2); env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 1 and "was posted as #" in env.out() + env.err()
    number = max(env.gh.issues)
    assert env.err() == (
        f"The question was posted as #{number} but the answer was not: boom."
        f" Add it with ainet answer {number}, giving the same --answer-file, --model and any --source.\n"
    )
    assert "Posted question" not in env.out()


def test_answer_repairs_an_orphan_question(env, tmp_path):
    env.gh.fail_on("create_comment", times=2); env.stdin("y")
    args = files(tmp_path)
    assert env.run("donate", *args, "--model", "x") == 1
    number = max(env.gh.issues)
    env.stdin("y")
    assert env.run("answer", str(number), *args[2:], "--model", "x") == 0
    assert [c.issue for c in env.gh.posted_comments] == [number]
    env.run("stats")
    assert "Donors: 1\nDonated questions: 1\n" in env.out()


def test_the_orphan_error_is_one_clean_line(env, tmp_path):
    env.gh.fail_on("create_comment", GitHubError("no\x1b[2J\nway"), times=2); env.stdin("y\n")
    env.run("donate", *files(tmp_path), "--model", "x")
    assert "the answer was not: no[2J way." in env.err() and env.err().count("\n") == 1


def test_non_member_donor_is_warned(env, tmp_path):
    env.gh.members = {"ann"}; env.stdin("\n"); env.run("donate", *files(tmp_path), "--model", "x")
    assert "You are not on the members list, so this donation will not be counted." in env.out()
    assert env.out().index("will not be counted") < env.out().index("Post? [y/N]")


def test_a_comment_that_failed_once_is_tried_again(env, tmp_path):
    env.gh.fail_on("create_comment"); env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 0
    assert len(env.gh.posted_comments) == 1 and env.err() == "" and "Posted question" in env.out()


def test_a_comment_that_arrived_despite_the_error_is_not_posted_twice(env, tmp_path):
    real = env.gh.create_comment

    def arrives_then_fails(number, body):
        real(number, body)
        raise GitHubError("timed out")

    env.gh.create_comment = arrives_then_fails
    env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 0
    assert len(env.gh.posted_comments) == 1 and env.err() == "" and "Posted question" in env.out()


@pytest.mark.parametrize("login, donated", [("ann", True), ("me", False)])
def test_someone_elses_or_an_undonated_answer_does_not_count_as_the_donation(env, tmp_path, login, donated):
    env.gh.fail_on("create_comment")
    env.gh.on_list_comments(1, lambda: env.gh.add_comment(1, 50, login, render_answer("z", "m", [], donated)))
    env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 0 and len(env.gh.posted_comments) == 1


def test_a_failed_reread_after_a_failed_comment_is_explained(env, tmp_path):
    env.gh.fail_on("create_comment"); env.gh.fail_on("list_comments", GitHubError("down")); env.stdin("y\n")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 1
    assert "the answer was not: down." in env.err() and env.gh.posted_comments == []


def test_the_question_number_is_printed_as_soon_as_it_exists(env, tmp_path):
    env.gh.fail_on("create_comment", KeyboardInterrupt())
    env.stdin("y")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 130
    assert env.out().endswith(f"Question posted as #{max(env.gh.issues)}. Posting the answer...\n")


def test_only_the_previewed_answer_counts_as_the_donation(env, tmp_path):
    env.gh.fail_on("create_comment")
    env.gh.on_list_comments(1, lambda: env.gh.add_comment(1, 50, "me", render_answer("older", "x", [], True)))
    env.stdin("y")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 0 and len(env.gh.posted_comments) == 1


@pytest.mark.parametrize("login", ["me", "Ann"])
def test_an_answer_that_arrived_is_known_whatever_the_case_or_line_ends(env, tmp_path, login):
    env.gh.login = login
    real = env.gh.create_comment

    def arrives_then_fails(number, body):
        env.gh.comments[real(number, body)]["body"] = body.replace("\n", "\r\n")  # as GitHub may give it back
        raise GitHubError("timed out")

    env.gh.create_comment = arrives_then_fails
    env.stdin("y")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 0
    assert len(env.gh.posted_comments) == 1 and env.err() == ""


@pytest.mark.parametrize("arrived", [True, False])
def test_an_unreadable_reply_to_the_answer_is_recovered_from(env, tmp_path, arrived):
    comments, posts = [], []

    def run(argv):
        method, path = argv[3], argv[4]
        if path == "user":
            return 0, '{"login": "Me"}', ""
        if path.endswith("members.txt"):
            return 0, "me\n", ""
        if method == "GET":
            return 0, json.dumps(comments), ""
        if path.endswith("/issues"):
            return 0, '{"number": 5}', ""
        posts.append(argv[-1].removeprefix("body="))
        if arrived or len(posts) > 1:
            comments.append({"id": len(posts), "user": {"login": "Me"}, "body": posts[-1]})
        return 0, "" if len(posts) == 1 else '{"id": 2}', ""  # the first reply is empty

    env.gh = GitHub("o/r", run=run)
    env.stdin("y")
    assert env.run("donate", *files(tmp_path), "--model", "x") == 0 and env.err() == ""
    assert len(comments) == 1 and len(posts) == (1 if arrived else 2)


def test_donate_does_not_offer_to_post_when_the_members_list_is_empty(env, tmp_path):
    (tmp_path / "f").write_text("text")
    env.gh.members = set()
    env.stdin("y")
    f = str(tmp_path / "f")
    assert env.run("donate", "--question-file", f, "--answer-file", f, "--model", "x") == 1
    assert env.err() == "ainet: the members list is empty\n" and env.out() == "" and env.gh.created == []


def test_donate_shows_the_type_before_the_confirmation_and_posts_it(env, tmp_path):
    env.stdin("y")
    assert env.run("donate", "--type", "howto", *files(tmp_path), "--model", "x") == 0
    assert env.out().index("type: howto\n") < env.out().index("Post? [y/N]")
    assert parse_post(env.gh.created[0][1]).fields["type"] == "howto"
