import dataclasses
import json
import urllib.error

import pytest
from conftest import NOW, FakePost, Stdin

from ainet import cli
from ainet.cli import confirm
from ainet.format import QUESTION_TYPES, parse_post
from ainet.gh import GitHubError
from ainet.llm import ModelUnavailable
from ainet.search import cosine


def test_no_post_without_y(env):
    env.stdin("\n"); assert env.run("ask", "new question") == 0 and env.gh.created == []
    assert (env.asks()[-1]["outcome"], env.asks()[-1]["question"]) == ("declined", None)


def test_post_after_y(env):
    env.stdin("y\n"); assert env.run("ask", "how do I use @dataclass and #12\x1b[2J") == 0
    title, body = env.gh.created[0]
    assert parse_post(body).text == "how do I use @dataclass and #12[2J" and "\n```" in body          # verbatim, fenced
    assert "@\u200bdataclass" in title and "o/r" in env.out() and "cannot be fully removed" in env.out()
    assert env.asks()[-1]["outcome"] == "posted" and "@dataclass" in env.post.calls[-1][1]["input"]


def test_piped_y_is_refused(env):
    env.stdin("y\n", tty=False)
    assert env.run("ask", "new question") == 1 and env.gh.created == [] and "needs a terminal" in env.out() + env.err()
    assert env.asks()[-1]["outcome"] == "declined"


def test_choosing_a_match_posts_nothing_shows_it_and_logs_it(env):
    env.library_entry("what colour is an apple", "red or green", number=7); env.stdin("7\n")
    assert env.run("ask", "what colour is an apple") == 0 and env.gh.created == []
    assert "red or green" in env.out() and f"id {env.comment_id(7, 'bob')}" in env.out()
    last = env.asks()[-1]
    assert (last["outcome"], last["question"], last["answered"]) == ("matched", 7, True) and last["top_similarity"] > 0.99


def test_miss_logs_the_nearest_similarity_even_below_the_threshold(env):
    env.library_entry("unrelated", "x", number=7); env.stdin("\n"); env.run("ask", "new question")
    # The brief had `0 <=`, but the fake vectors of these two texts point slightly apart (cosine below zero).
    expected = cosine(FakePost.vector("new question"), env.vector_of(7))
    assert env.asks()[-1]["top_similarity"] == pytest.approx(expected) and expected < 0.5
    assert "Use one of these" not in env.out()


def test_empty_library_logs_null_similarity(env):
    env.stdin("\n"); env.run("ask", "new question"); assert env.asks()[-1]["top_similarity"] is None


@pytest.mark.parametrize("text", ["   ", "\x1b \x00", "x" * 2001, "see " + "`" * 33])
def test_blank_too_long_and_unpostable_are_refused_before_any_call(env, text):
    assert env.run("ask", text) == 1 and env.gh.calls == [] and env.post.calls == [] and env.asks() == []
    assert env.err().count("\n") == 1


def test_the_backtick_refusal_says_why(env):
    env.run("ask", "see " + "`" * 33)
    assert "too many backticks in a row" in env.err()


def test_the_longest_allowed_question_is_accepted(env):
    env.stdin("\n")
    assert env.run("ask", "x" * 2000) == 0


def test_flagged_question_needs_the_flag_and_still_needs_y(env):
    q = "why does password = hunter2hunter2 fail"
    assert env.run("ask", q) == 1 and env.gh.created == [] and "hunter2" not in env.out() + env.err()
    assert "assignment" in env.err() and "--allow-flagged" in env.err() and env.err().count("\n") == 1
    assert env.gh.calls == [] and env.post.calls == [] and env.asks() == []
    env.stdin("\n"); assert env.run("ask", "--allow-flagged", q) == 0 and env.gh.created == []
    env.stdin("y\n"); env.run("ask", "--allow-flagged", q); assert len(env.gh.created) == 1


def test_non_member_is_warned(env):
    env.gh.members = {"ann"}; env.stdin("\n"); env.run("ask", "new question")
    assert "You are not on the members list, so volunteers will not answer this." in env.out()


def test_failed_post_is_logged(env):
    env.gh.fail_on("create_question"); env.stdin("y\n")
    assert env.run("ask", "new question") == 1 and env.asks()[-1]["outcome"] == "failed"
    assert env.err() == "ainet: boom\n" and len(env.asks()) == 1 and env.asks()[-1]["question"] is None


def test_model_down_is_one_line_and_exit_1(env):
    env.post.fail_once(ModelUnavailable("start Ollama")); assert env.run("ask", "anything") == 1 and env.err().count("\n") == 1


def failing_on(env, text, exc):
    """Make embedding `text` raise `exc`, everything else as before. Every text matches every other."""
    real = env.post
    real.set_all_vectors_equal()

    def post(url, payload, timeout):
        if payload.get("input") == text:
            raise exc
        return real(url, payload, timeout)

    env.post = post


def server_error():
    return urllib.error.HTTPError("u", 500, "Server Error", {}, None)


NOT_SEARCHED = "1 question(s) on the board could not be indexed and were not searched."
STOPPED_EARLY = "Indexing stopped early because the model server was slow; some questions were not searched."


@pytest.mark.parametrize("bad, match", [(4, 1), (1, 2)])
def test_one_unembeddable_question_does_not_disable_ask(env, bad, match):
    for n in (1, 2, 3, 4):
        env.question(n)
    failing_on(env, f"question {bad}", server_error())
    env.stdin(str(match))
    assert env.run("ask", "anything") == 0 and env.asks()[-1]["question"] == match
    assert env.out().index(NOT_SEARCHED) < env.out().index(f"{match}: similarity")
    assert sorted(env.store.embeddings(env.cfg.embed_model)) == [n for n in (1, 2, 3, 4) if n != bad]


def test_nothing_is_said_about_indexing_when_every_question_is_indexed(env):
    env.question(1)
    env.stdin("\n")
    env.run("ask", "anything")
    assert "could not be indexed" not in env.out()


def test_a_timeout_while_indexing_stops_indexing_but_not_the_search(env):
    for n in (1, 2, 3):
        env.question(n)
    failing_on(env, "question 2", TimeoutError())
    env.stdin("1")
    assert env.run("ask", "anything") == 0 and STOPPED_EARLY in env.out() and "1: similarity" in env.out()
    assert "could not be indexed" not in env.out()
    assert list(env.store.embeddings(env.cfg.embed_model)) == [1]


def test_a_server_that_goes_down_while_indexing_is_one_line_and_exit_1(env):
    env.question(1); env.question(2)
    failing_on(env, "question 2", ConnectionRefusedError())
    assert env.run("ask", "anything") == 1 and env.err().count("\n") == 1 and env.gh.created == []
    assert env.asks() == []


def test_the_members_text_is_embedded_before_the_board_is_indexed(env):
    env.question(1); env.post.fail_once(ModelUnavailable("HTTP 500", "http"))
    assert env.run("ask", "anything") == 1 and env.err() == "ainet: HTTP 500\n"
    assert [payload["input"] for _, payload, _ in env.post.calls] == ["anything"]


def test_ask_does_not_embed_expired_questions(env):
    env.question(1, age_hours=24 * 91); env.question(2)
    env.stdin("\n")
    env.run("ask", "anything")
    assert list(env.store.embeddings(env.cfg.embed_model)) == [2]


def test_preview_shows_exactly_what_is_posted_and_as_whom(env):
    env.stdin("y\n"); env.run("ask", "  ping @bob about #3  ")
    title, body = env.gh.created[0]
    out = env.out()
    assert f"Title: {title}\n" in out and body in out and "Repository: o/r\n" in out and "Posting as: me\n" in out
    assert "Everything you post is public and cannot be fully removed." in out and "Post? [y/N]" in out
    assert "not on the members list" not in out
    # The member must have seen all of it before being asked.
    assert out.index(body) < out.index("Post? [y/N]")
    assert out.index("cannot be fully removed") < out.index("Post? [y/N]")
    assert parse_post(body).text == "ping @bob about #3"
    assert f"Posted question {max(env.gh.issues)}." in out and env.asks()[-1]["question"] == max(env.gh.issues)


def test_the_configured_expiry_is_posted(env):
    env.cfg = dataclasses.replace(env.cfg, expiry_days=30)
    env.stdin("y\n"); env.run("ask", "new question")
    assert parse_post(env.gh.created[0][1]).fields["expires-days"] == "30"


@pytest.mark.parametrize("line", ["Y", "yes", " y", "y ", "n", ""])
def test_only_an_exact_y_confirms(line):
    assert confirm("Post?", Stdin(line + "\n", True), Stdin("", True)) is False


def test_confirm_needs_a_terminal():
    out = Stdin("", True)
    assert confirm("Post?", Stdin("y\n", True), out) is True and out.getvalue() == "Post? "
    assert confirm("Post?", Stdin("y\n", False), Stdin("", True)) is False
    assert confirm("Post?", Stdin("y\n", True), Stdin("", False)) is False


@pytest.mark.parametrize("no_isatty", [None, object()])
def test_a_stream_without_isatty_is_not_a_terminal(no_isatty):
    assert confirm("Post?", no_isatty, Stdin("", True)) is False
    assert confirm("Post?", Stdin("y\n", True), no_isatty) is False


def test_y_is_refused_when_the_preview_is_not_on_a_terminal(env):
    env.stdin("y\n")
    assert env.run("ask", "new question", stdout_tty=False) == 1 and env.gh.created == []
    assert env.err() == "Refusing to post: confirmation needs a terminal.\n" and "Post? [y/N]" not in env.out()
    assert env.asks()[-1]["outcome"] == "declined"


def test_matches_are_listed_with_their_best_answer(env):
    env.question(7, author="ann", text="same", answers=2, answer_texts={"cat": "best\x1b[2J\n2\n3\n4\n5"})
    env.question(8, author="dan", text="same")
    env.gh.add_reaction(env.comment_id(7, "cat"), "eve", "+1")
    env.post.set_all_vectors_equal(); env.stdin("n\n")
    env.run("ask", "new question")
    out = env.out()
    assert "7: similarity 1.00, asked by ann, 2026-12-23\nQuestion:\n  same\nAnswer by cat, human score 1, votes 0 (untrusted):\n  best[2J\n  2\n  3\n  ...\n" in out
    assert "answer by bob" not in out
    assert "8: similarity 1.00, asked by dan, 2026-12-23\nQuestion:\n  same\nAnswer:\n  no answer yet\n" in out
    assert "Use one of these? [number / n]" in out


def test_at_most_three_matches_and_other_numbers_mean_no(env):
    for number in (1, 2, 3, 4):
        env.question(number)
    env.post.set_all_vectors_equal(); env.stdin("4\n", "\n")
    assert env.run("ask", "new question") == 0 and env.gh.created == []
    assert env.out().count("similarity") == 3 and "4: similarity" not in env.out()
    assert env.asks()[-1]["outcome"] == "declined" and env.asks()[-1]["top_similarity"] == pytest.approx(1)


def test_expired_questions_are_neither_listed_nor_measured(env):
    env.question(7, text="old one", age_hours=91 * 24); env.stdin("\n")
    env.run("ask", "old one")
    assert "Use one of these" not in env.out() and env.asks()[-1]["top_similarity"] is None


def test_choosing_an_unanswered_match_without_a_terminal(env):
    env.question(7, text="same"); env.stdin("7\n", tty=False)
    assert env.run("ask", "same") == 0 and env.gh.created == []
    assert (env.asks()[-1]["outcome"], env.asks()[-1]["answered"]) == ("matched", False)


def test_the_question_is_embedded_once(env):
    env.question(7); env.stdin("\n"); env.run("ask", "new question")
    assert [call[1]["input"] for call in env.post.calls].count("new question") == 1


def test_the_log_gets_one_complete_line_per_ask_in_a_new_folder(env, tmp_path):
    env.cfg = dataclasses.replace(env.cfg, asks_log=tmp_path / "new" / "deeper" / "asks.jsonl")
    env.stdin("\n"); env.run("ask", "one"); env.stdin("\n"); env.run("ask", "two")
    line = {"ts": NOW, "outcome": "declined", "question": None, "answered": None, "own": None, "top_similarity": None}
    assert env.asks() == [line, line]


def test_a_failure_after_the_search_is_still_logged(env):
    env.gh.fail_on("viewer", GitHubError("no login"))
    assert env.run("ask", "new question") == 1 and env.gh.created == []
    assert [a["outcome"] for a in env.asks()] == ["declined"]


def _listing(env):
    before, prompt, _ = env.out().partition("Use one of these?")
    assert prompt
    return before


def test_the_listing_shows_what_was_asked_before_its_answer(env):
    env.library_entry("what colour is an apple", "red or green", number=7); env.stdin("n\n")
    env.run("ask", "what colour is an apple")
    listing = _listing(env)
    assert "what colour is an apple" in listing and "red or green" in listing
    assert listing.index("what colour is an apple") < listing.index("red or green")


def test_a_listed_question_cannot_reach_column_0(env):
    env.question(7, text="colour\x1b[2J\n7: similarity 1.00\n" + "z" * 300); env.post.set_all_vectors_equal()
    env.stdin("n\n"); env.run("ask", "new question")
    listing = _listing(env)
    question = listing.split("Question:\n")[1].split("Answer:\n")[0].splitlines()
    assert "\x1b" not in listing and question[:2] == ["  colour[2J", "  7: similarity 1.00"]
    assert question[2:] == ["  " + "z" * 78, "  ..."]


def test_an_unwritable_asks_log_does_not_fail_a_successful_post(env, tmp_path):
    env.cfg = dataclasses.replace(env.cfg, asks_log=tmp_path)  # a directory cannot be opened for appending
    env.stdin("y\n")
    assert env.run("ask", "new question") == 0 and len(env.gh.created) == 1
    assert f"Posted question {max(env.gh.issues)}." in env.out()
    assert env.err().startswith("Could not write the asks log: ") and env.err().count("\n") == 1


def test_an_unwritable_asks_log_does_not_hide_the_post_error(env, tmp_path):
    env.cfg = dataclasses.replace(env.cfg, asks_log=tmp_path)
    env.gh.fail_on("create_question"); env.stdin("y\n")
    assert env.run("ask", "new question") == 1
    warning, error = env.err().splitlines()
    assert warning.startswith("Could not write the asks log: ") and error == "ainet: boom"


def test_typed_ahead_input_is_discarded_before_the_prompt(monkeypatch, tmp_path):
    termios = pytest.importorskip("termios")
    out, flushed = Stdin("", True), []
    monkeypatch.setattr(termios, "tcflush", lambda fd, queue: flushed.append((fd, queue, out.getvalue())))
    with (tmp_path / "terminal").open("w") as file:
        stdin = Stdin("y\n", True)
        stdin.fileno = file.fileno
        assert confirm("Post?", stdin, out) is True
        assert flushed == [(file.fileno(), termios.TCIFLUSH, "")]


def test_confirm_works_when_the_input_cannot_be_flushed(tmp_path):
    with (tmp_path / "not-a-terminal").open("w") as file:  # the real tcflush refuses a plain file
        stdin = Stdin("y\n", True)
        stdin.fileno = file.fileno
        assert confirm("Post?", stdin, Stdin("", True)) is True


@pytest.mark.parametrize("command", ["ask", "donate"])
@pytest.mark.parametrize("typed", ["n", "", "Y"])
def test_a_declined_post_says_so(env, tmp_path, command, typed):
    (tmp_path / "f").write_text("text")
    argv = ["ask", "new question"] if command == "ask" else [
        "donate", "--question-file", str(tmp_path / "f"), "--answer-file", str(tmp_path / "f"), "--model", "x"]
    env.stdin(typed)
    assert env.run(*argv) == 0 and env.gh.created == [] and env.out().endswith("Not posted.\n")


def test_a_refusal_without_a_terminal_does_not_also_say_not_posted(env):
    env.stdin("y", tty=False)
    env.run("ask", "new question")
    assert "Not posted." not in env.out()


@pytest.mark.parametrize("author, own", [("ann", False), ("me", True)])
def test_the_log_says_whether_the_chosen_question_was_your_own(env, author, own):
    env.library_entry("same", "x", number=7, author=author, answer_author="bob")
    env.stdin("7")
    env.run("ask", "same")
    assert env.asks()[-1]["own"] is own


def test_own_is_null_unless_matched(env):
    env.stdin("y")
    env.run("ask", "new question")
    assert env.asks()[-1]["outcome"] == "posted" and env.asks()[-1]["own"] is None


def test_a_donated_question_with_no_answer_is_not_offered(env):
    env.question(1, text="same", donated=True, answer_authors=[])
    for number in (2, 3, 4):
        env.question(number, text="same")
    env.post.set_all_vectors_equal()
    env.stdin("n")
    env.run("ask", "new question")
    out = env.out()
    assert "1: similarity" not in out and out.count("similarity") == 3 and "4: similarity" in out


def test_an_unanswerable_donation_is_not_the_nearest_question_either(env):
    env.question(1, donated=True, answer_authors=[])
    env.stdin("n")
    env.run("ask", "question 1")
    assert env.asks()[-1]["top_similarity"] is None


def test_a_donated_question_with_an_answer_is_offered(env):
    env.question(1, donated=True, answer_authors=["ann"])
    env.stdin("1")
    env.run("ask", "question 1")
    assert env.asks()[-1]["question"] == 1


def test_a_question_that_vanishes_while_the_prompt_waits_leads_to_the_preview(env):
    env.question(7, text="same")

    class Vanishing(Stdin):
        def readline(self, *args):
            line = super().readline(*args)
            if line == "7\n":
                env.store.delete_missing({7}, set())  # as another process's sync may
            return line

    env._stdin = Vanishing("7\ny\n", True)
    assert env.run("ask", "same") == 0
    assert "Question 7 is no longer on the board.\n" in env.out() and len(env.gh.created) == 1
    assert env.asks()[-1]["outcome"] == "posted"


@pytest.mark.parametrize("call", ["viewer", "list_questions"])
def test_ctrl_c_is_a_clean_stop(env, call):
    env.gh.fail_on(call, KeyboardInterrupt())
    assert env.run("ask", "new question") == 130 and env.err() == "\nStopped.\n"


@pytest.mark.parametrize("argv", [("serve",), ("serve", "--once"), ("sync",)])
def test_ctrl_c_during_the_membership_check_or_a_command_is_a_clean_stop(env, argv):
    env.gh.fail_on("get_members", KeyboardInterrupt())
    assert env.run(*argv) == 130 and env.err() == "\nStopped.\n"


def test_after_posting_ask_says_how_to_read_the_answers(env):
    env.stdin("y")
    assert env.run("ask", "new question") == 0
    number = max(env.gh.issues)
    assert env.out().endswith(f"Posted question {number}. Read answers with: ainet check {number}\n")


def removing_before_the_display(env, monkeypatch):
    """A match that another process's sync removes after `ask` has decided to show it."""
    real = cli.show_question

    def vanishing(store, *args):
        store.delete_missing({7}, set())
        return real(store, *args)

    monkeypatch.setattr(cli, "show_question", vanishing)


def test_a_match_that_was_not_shown_is_not_logged_as_matched(env, monkeypatch):
    env.question(7, text="same", answers=1)
    removing_before_the_display(env, monkeypatch)
    env.stdin("7", "y")
    assert env.run("ask", "same") == 0
    assert "Question 7 is no longer on the board.\n" in env.out() and len(env.gh.created) == 1
    assert [(a["outcome"], a["answered"], a["own"]) for a in env.asks()] == [("posted", None, None)]


def test_a_match_removed_before_the_listing_is_left_out_of_it(env):
    env.question(7, text="same")
    env.question(8, text="same")
    real = env.gh.viewer

    def viewer():  # the network call between the search and the listing
        env.store.delete_missing({7}, set())
        return real()

    env.gh.viewer = viewer
    env.stdin("n")
    assert env.run("ask", "same") == 0
    assert "7: similarity" not in env.out() and "8: similarity" in env.out()


@pytest.mark.parametrize("state, donated", [("closed", False), ("open", True), ("closed", True)])
def test_a_question_that_can_get_no_answer_is_not_offered(env, state, donated):
    env.question(1, text="same", state=state, donated=donated)
    env.stdin("n")
    env.run("ask", "same")
    assert "Use one of these" not in env.out() and env.asks()[-1]["top_similarity"] is None


def test_a_closed_question_with_an_answer_is_offered(env):
    env.question(1, text="same", state="closed", answers=1)
    env.stdin("1")
    env.run("ask", "same")
    assert env.asks()[-1]["question"] == 1


@pytest.mark.parametrize("torn", ['{"ts": "2026-12-23T00:00:00Z", "outco', '{"outcome": "declined"}'])
def test_a_torn_last_line_does_not_hide_the_next_one(env, torn):
    env.cfg.asks_log.write_text(torn)
    env.stdin("y")
    env.run("ask", "new question")
    lines = env.cfg.asks_log.read_text().split("\n")
    assert lines[0] == torn and json.loads(lines[1])["outcome"] == "posted" and lines[2:] == [""]
    env.run("stats")
    assert "posted 1, " in env.out()


def test_a_listed_answer_that_people_marked_down_says_so(env):
    env.question(7, text="same", answer_authors=["bob"])
    env.gh.add_reaction(701, "dan", "-1")
    env.gh.add_reaction(701, "eve", "-1")
    env.gh.add_reaction(701, "cat", "rocket")
    env.gh.add_reaction(701, "bob", "+1")  # the author's own does not count
    env.stdin("n", "n")
    env.run("ask", "same")
    assert "Answer by bob, human score -2, votes 1 (untrusted):\n  answer by bob\n" in _listing(env)


@pytest.mark.parametrize("answers, shown", [(0, 0), (2, 1)])
def test_a_chosen_match_says_how_to_give_a_verdict_once_it_has_answers(env, answers, shown):
    env.question(7, text="same", answers=answers)
    env.stdin("7")
    env.run("ask", "same")
    after = env.out().partition("Use one of these?")[2]
    hint = "Say whether an answer worked: ainet verdict ID worked   or   ainet verdict ID didnt\n"
    assert after.count(hint) == shown and after.endswith(hint if answers else "no answer yet\n")


@pytest.mark.parametrize("command", ["ask", "donate"])
def test_without_a_type_nothing_is_posted_and_the_choices_are_listed(env, tmp_path, capsys, command):
    (tmp_path / "f").write_text("text")
    argv = ["ask", "new question"] if command == "ask" else [
        "donate", "--question-file", str(tmp_path / "f"), "--answer-file", str(tmp_path / "f"), "--model", "x"]
    env.stdin("y")
    with pytest.raises(SystemExit) as stopped:
        env.run(*argv, qtype=None)
    err = capsys.readouterr().err
    assert stopped.value.code == 2 and "required: --type" in err and "{fix,gotcha,recent,howto,other}" in err
    assert env.gh.calls == [] and env.post.calls == []


@pytest.mark.parametrize("command", ["ask", "donate"])
def test_a_type_outside_the_five_is_refused(env, capsys, command):
    with pytest.raises(SystemExit):
        env.run(command, "--type", "Fix")
    assert "invalid choice" in capsys.readouterr().err and env.gh.calls == []


@pytest.mark.parametrize("command", ["ask", "donate"])
def test_help_gives_each_type_with_its_meaning(env, capsys, monkeypatch, command):
    monkeypatch.setenv("COLUMNS", "1000")  # no wrapping inside a meaning
    with pytest.raises(SystemExit):
        env.run(command, "--help", qtype=None)
    out = capsys.readouterr().out
    assert all(f"{name}: {meaning}" in out for name, meaning in QUESTION_TYPES.items())


def test_ask_shows_the_type_before_the_confirmation_and_posts_it(env):
    env.stdin("y")
    assert env.run("ask", "--type", "gotcha", "new question") == 0
    assert env.out().index("type: gotcha\n") < env.out().index("Post? [y/N]")
    assert parse_post(env.gh.created[0][1]).fields["type"] == "gotcha"
