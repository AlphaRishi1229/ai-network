import inspect
import sqlite3
from dataclasses import replace

import pytest
from conftest import NOW

import ainet.sync
from ainet.format import parse_post, render_answer, render_question
from ainet.gh import GitHubError
from ainet.store import Reaction, Store
from ainet.sync import sync

T1, T2, T3 = NOW, "2026-12-24T00:10:00Z", "2026-12-24T02:00:00Z"

Q = render_question


def A(text):
    return render_answer(text, "m", [], False)


def fetches(fake_gh):
    return [c for c in fake_gh.calls if c[0] == "list_reactions"]


def test_chat_broken_posts_and_strangers_are_skipped(fake_gh, store):
    fake_gh.add_issue(1, "Ann", Q("q1"))
    fake_gh.add_issue(2, "ann", "just chatting")
    fake_gh.add_issue(3, "mallory", Q("q3"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    fake_gh.add_comment(1, 11, "mallory", A("x"))
    fake_gh.add_comment(1, 12, "cat", "+1 nice")
    fake_gh.add_comment(3, 13, "cat", A("on a stranger's question"))
    r = sync(fake_gh, store, T1)
    assert [q.number for q in store.questions()] == [1] and store.question(1).author == "ann"
    assert [a.comment_id for a in store.answers(1)] == [10] and (r.questions, r.answers) == (1, 1)
    assert r.removed == (0, 0)


def test_a_post_of_the_wrong_kind_is_skipped(fake_gh, store):
    fake_gh.add_issue(1, "ann", A("an answer as an issue"))
    fake_gh.add_issue(2, "ann", Q("q"))
    fake_gh.add_comment(2, 20, "cat", Q("a question as a comment"))
    sync(fake_gh, store, T1)
    assert [q.number for q in store.questions()] == [2] and store.all_answers() == []


def test_members_are_read_first_and_stored(fake_gh, store):
    fake_gh.members = {"zed", "ann", "Bob"}
    sync(fake_gh, store, T1)
    assert fake_gh.calls[0] == ("get_members",)
    assert store.get_meta("members") == "ann\nbob\nzed"


def test_fields_of_a_kept_question_and_answer(fake_gh, store):
    body = Q("the question", expires_days=30)
    fake_gh.add_issue(1, "ann", body, created_at="2026-12-19T00:00:00Z", title="GitHub's title")
    body = render_answer("the answer", "llama:8b", ["https://a"], donated=True)
    fake_gh.add_comment(1, 10, "cat", body, created_at="2026-12-19T01:00:00Z", updated_at="2026-12-19T02:00:00Z")
    sync(fake_gh, store, T1)
    q, a = store.question(1), store.answer(10)
    assert (q.title, q.text, q.expires_days, q.created_at) == ("GitHub's title", "the question", 30, "2026-12-19T00:00:00Z")
    assert (a.question_number, a.author, a.text, a.model, a.sources, a.donated) == (
        1, "cat", "the answer", "llama:8b", "https://a", True,
    )
    assert (a.created_at, a.updated_at) == ("2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z")
    assert a.reaction_sig == '{"+1": 0, "-1": 0, "rocket": 0}'


def test_body_cannot_set_author(fake_gh, store):
    forged = "author: mallory\ncreated_at: 1999-01-01T00:00:00Z\nupdated_at: 1999-01-01T00:00:00Z"
    question, answer = (
        f"<!-- ainet:{kind} v1 -->\n```text\n{forged}\n\n---\nx\n```" for kind in ("question", "answer")
    )
    assert parse_post(question).fields["author"] == parse_post(answer).fields["author"] == "mallory"  # read, then ignored
    fake_gh.add_issue(1, "Ann", question)
    fake_gh.add_comment(1, 10, "Cat", answer)
    sync(fake_gh, store, T1)
    q, a = store.question(1), store.answer(10)
    assert (q.author, q.created_at) == ("ann", "2026-12-20T00:00:00Z")
    assert (a.author, a.created_at, a.updated_at) == ("cat", "2026-12-20T01:00:00Z", "2026-12-20T01:00:00Z")


def test_ghost_user_is_skipped(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_issue(2, None, Q("ghost question"))
    fake_gh.add_comment(1, 10, None, A("ghost answer"))
    fake_gh.add_comment(1, 11, "cat", A("a"))
    fake_gh.add_reaction(11, None, "+1")
    fake_gh.add_reaction(11, "dan", "+1")
    sync(fake_gh, store, T1)
    assert [q.number for q in store.questions()] == [1]
    assert [a.comment_id for a in store.all_answers()] == [11]
    assert [r.user for r in store.reactions(11)] == ["dan"]


@pytest.mark.parametrize(
    "value, days",
    [(None, 90), ("0", 90), ("366", 90), ("soon", 90), ("-5", 90), ("9" * 5000, 90), ("1", 1), ("30", 30), ("365", 365)],
)
def test_expires_days_fallback(fake_gh, store, value, days):
    header = "" if value is None else f"expires-days: {value}\n"
    fake_gh.add_issue(1, "ann", f"<!-- ainet:question v1 -->\n```text\n{header}\n---\nq\n```")
    sync(fake_gh, store, T1)
    assert store.question(1).expires_days == days


def test_closed_and_donated_flags(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_issue(2, "ann", Q("q", donated=True), state="closed")
    fake_gh.add_comment(1, 10, "cat", A("a"))
    sync(fake_gh, store, T1)
    assert store.answer(10).donated is False and store.question(1).donated is False
    assert (store.question(1).closed, store.question(1).donated) == (False, False)
    assert (store.question(2).closed, store.question(2).donated) == (True, True)


@pytest.mark.parametrize(
    "url",
    ["", "https://api.github.com/repos/o/r/issues/1/x", "https://api.github.com/repos/o/r/pulls/1",
     "https://api.github.com/repos/o/r/issues/one", "https://api.github.com/repos/o/r/issues/"],
)
def test_comment_with_odd_issue_url_is_skipped(fake_gh, store, url):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("odd"))
    fake_gh.add_comment(1, 11, "cat", A("fine"))
    fake_gh.comments[10]["issue_url"] = url
    sync(fake_gh, store, T1)
    assert [a.comment_id for a in store.all_answers()] == [11]


def test_late_reaction_on_a_quiet_post_is_picked_up(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    sync(fake_gh, store, T1)
    fake_gh.add_reaction(10, "Dan", "+1", created_at="2026-12-24T00:05:00Z")
    sync(fake_gh, store, T2)
    assert store.reactions(10) == [Reaction(10, "dan", "+1", "2026-12-24T00:05:00Z")]


def test_reactions_are_fetched_only_when_counts_change(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    fake_gh.add_comment(1, 11, "dan", A("b"))
    fake_gh.add_reaction(10, "dan", "+1")
    sync(fake_gh, store, T1)
    assert fetches(fake_gh) == [("list_reactions", 10)]  # 11 has none: no fetch
    fake_gh.calls.clear()
    sync(fake_gh, store, T2)
    assert not fetches(fake_gh) and [r.user for r in store.reactions(10)] == ["dan"]
    fake_gh.add_reaction(10, "eve", "rocket")
    sync(fake_gh, store, T2)
    assert fetches(fake_gh) == [("list_reactions", 10)] and len(store.reactions(10)) == 2
    fake_gh.calls.clear()
    fake_gh.remove_reaction(10, "dan", "+1")
    fake_gh.remove_reaction(10, "eve", "rocket")
    sync(fake_gh, store, T3)
    assert store.reactions(10) == [] and not fetches(fake_gh)


def test_only_the_three_reaction_types_are_stored(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    fake_gh.add_comment(1, 11, "cat", A("b"))
    for content in ("+1", "-1", "rocket", "heart"):
        fake_gh.add_reaction(10, "dan", content)
    fake_gh.add_reaction(11, "dan", "heart")
    sync(fake_gh, store, T1)
    assert sorted(r.content for r in store.reactions(10)) == ["+1", "-1", "rocket"]
    assert store.reactions(11) == [] and fetches(fake_gh) == [("list_reactions", 10)]


def test_comment_without_a_reactions_object_counts_as_no_reactions(fake_gh, store, monkeypatch):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    listed = fake_gh.list_all_comments()
    del listed[0]["reactions"]
    monkeypatch.setattr(fake_gh, "list_all_comments", lambda: listed)
    sync(fake_gh, store, T1)
    assert store.answer(10).reaction_sig == '{"+1": 0, "-1": 0, "rocket": 0}' and not fetches(fake_gh)


def test_reactions_are_fetched_before_anything_is_written(fake_gh, store, monkeypatch):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    fake_gh.add_reaction(10, "dan", "+1")
    apply = store.apply_sync

    def spy(members, questions, answers, *gone):
        fake_gh.calls.append(("apply_sync", [r.user for _, reactions in answers for r in reactions]))
        return apply(members, questions, answers, *gone)

    monkeypatch.setattr(store, "apply_sync", spy)
    sync(fake_gh, store, T1)
    assert fake_gh.calls[-2:] == [("list_reactions", 10), ("apply_sync", ["dan"])]


def changed_board(fake_gh, store):
    """A synced store, then a board on which the members and every kind of post have changed."""
    fake_gh.add_issue(1, "ann", Q("q1"))
    fake_gh.add_issue(2, "cat", Q("q2"))
    fake_gh.add_comment(2, 20, "dan", A("a"))
    fake_gh.add_issue(3, "ann", Q("q3"))
    fake_gh.add_comment(3, 30, "bob", A("b"))
    fake_gh.add_reaction(30, "eve", "+1")
    sync(fake_gh, store, T1)
    fake_gh.members = fake_gh.members - {"cat"}
    fake_gh.delete_issue(1)
    fake_gh.edit_comment(30, A("b, edited"), updated_at=T2)
    fake_gh.add_reaction(30, "zed", "rocket")
    fake_gh.add_issue(4, "bob", Q("q4"))
    fake_gh.add_comment(4, 40, "ann", A("c"))
    fake_gh.add_reaction(40, "eve", "-1")
    fake_gh.calls.clear()


@pytest.mark.parametrize(
    "method, nth",
    [("get_members", 1), ("list_questions", 1), ("list_all_comments", 1), ("list_reactions", 1), ("list_reactions", 2)],
)
def test_a_failed_sync_changes_nothing_at_all(fake_gh, store, monkeypatch, method, nth):
    changed_board(fake_gh, store)
    before = list(store.db.iterdump())
    if nth == 1:
        fake_gh.fail_on(method)
    else:
        real = fake_gh.list_reactions

        def fail_the_next_one(comment_id):
            found = real(comment_id)
            fake_gh.fail_on(method)
            return found

        monkeypatch.setattr(fake_gh, method, fail_the_next_one)
    with pytest.raises(GitHubError):
        sync(fake_gh, store, T2)
    assert [c[0] for c in fake_gh.calls].count(method) == nth
    assert list(store.db.iterdump()) == before


def test_another_connection_sees_all_of_a_sync_or_none_of_it(fake_gh, tmp_path):
    store = Store(tmp_path / "library.db")
    changed_board(fake_gh, store)
    other = sqlite3.connect(tmp_path / "library.db")

    def seen():
        tables = ("meta", "questions", "answers", "reactions")
        return [other.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall() for table in tables]

    old, statements, views = seen(), [], []

    def trace(sql):  # runs before each statement
        statements.append(sql.strip())
        views.append(seen())

    store.db.set_trace_callback(trace)
    sync(fake_gh, store, T2)
    store.db.set_trace_callback(None)
    assert statements.count("COMMIT") == 1 and statements.count("BEGIN IMMEDIATE") == 1
    assert all(view == old for view in views) and seen() != old


@pytest.mark.parametrize("header", ["created_at", "date", "updated_at"])
def test_a_body_cannot_set_the_date(fake_gh, store, header):
    question, answer = (
        f"<!-- ainet:{kind} v1 -->\n```text\n{header}: 1999-01-01T00:00:00Z\n\n---\nx\n```"
        for kind in ("question", "answer")
    )
    assert parse_post(answer).fields[header] == "1999-01-01T00:00:00Z"  # read, then ignored
    fake_gh.add_issue(1, "ann", question)
    fake_gh.add_comment(1, 10, "cat", answer)
    sync(fake_gh, store, T1)
    assert store.question(1).created_at == "2026-12-20T00:00:00Z"
    assert (store.answer(10).created_at, store.answer(10).updated_at) == ("2026-12-20T01:00:00Z",) * 2


def test_failed_reaction_fetch_is_retried(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    sync(fake_gh, store, T1)
    fake_gh.add_reaction(10, "dan", "+1")
    fake_gh.fail_on("list_reactions")
    with pytest.raises(GitHubError):
        sync(fake_gh, store, T2)
    sync(fake_gh, store, T2)
    assert [r.user for r in store.reactions(10)] == ["dan"]


def test_deleted_and_ex_member_posts_are_removed_at_the_next_sync(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q1"))
    fake_gh.add_issue(2, "cat", Q("q2"))
    fake_gh.add_comment(2, 20, "dan", A("a"))
    sync(fake_gh, store, T1)
    fake_gh.delete_issue(1)
    fake_gh.members = fake_gh.members - {"cat"}
    assert sync(fake_gh, store, T2).removed == (2, 1)
    assert store.questions() == [] and store.all_answers() == []


def test_one_answer_can_be_removed_from_a_kept_question(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    fake_gh.add_comment(1, 11, "dan", A("b"))
    fake_gh.add_reaction(11, "eve", "+1")
    sync(fake_gh, store, T1)
    fake_gh.members = fake_gh.members - {"dan"}
    r = sync(fake_gh, store, T2)
    assert (r.questions, r.answers, r.removed) == (1, 1, (0, 1))
    assert [a.comment_id for a in store.all_answers()] == [10] and store.all_reactions() == []


@pytest.mark.parametrize("method", ["get_members", "list_questions", "list_all_comments", "list_reactions"])
def test_failure_removes_nothing(fake_gh, store, method):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_issue(2, "ann", Q("q2"))
    fake_gh.add_comment(2, 20, "cat", A("a"))
    sync(fake_gh, store, T1)
    fake_gh.delete_issue(1)
    fake_gh.add_reaction(20, "dan", "+1")
    fake_gh.fail_on(method)
    with pytest.raises(GitHubError):
        sync(fake_gh, store, T2)
    assert [q.number for q in store.questions()] == [1, 2]


def test_edit_is_recorded(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    sync(fake_gh, store, T1)
    fake_gh.edit_comment(10, A("changed"), updated_at="2026-12-24T00:05:00Z")
    sync(fake_gh, store, T2)
    assert (store.answer(10).text, store.answer(10).updated_at) == ("changed", "2026-12-24T00:05:00Z")


def test_known_shortcuts_are_written_down():
    source = inspect.getsource(ainet.sync)
    assert (
        "# shortcut: lists the whole board on every sync, fine below about 2,000 posts;"
        " switch to incremental listing after that\n"
    ) in source
    assert (
        "# shortcut: a reaction removed and another added between two syncs leaves the counts equal and is not"
        " noticed; add a periodic full refresh if verdicts are ever disputed\n"
    ) in source


def test_an_empty_members_list_is_an_error_and_removes_nothing(fake_gh, store):
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    sync(fake_gh, store, T1)
    before = list(store.db.iterdump())
    fake_gh.members = set()
    with pytest.raises(GitHubError, match="^the members list is empty$"):
        sync(fake_gh, store, T2)
    assert list(store.db.iterdump()) == before


@pytest.mark.parametrize("meanwhile", ["deleted", "older text", "older edit time"])
def test_reactions_lost_to_another_process_are_fetched_again(fake_gh, tmp_path, monkeypatch, meanwhile):
    store, other = Store(tmp_path / "library.db"), Store(tmp_path / "library.db")
    fake_gh.add_issue(1, "ann", Q("q"))
    fake_gh.add_comment(1, 10, "cat", A("a"))
    fake_gh.add_reaction(10, "dan", "+1")
    sync(fake_gh, store, T1)
    apply = store.apply_sync

    def overtaken(*args):  # after this sync decided to keep the stored reactions, before it writes
        stored = other.answer(10)
        if meanwhile == "deleted":
            other.delete_missing(set(), {10})
        elif meanwhile == "older text":
            other.save_answer(replace(stored, text="earlier"), [])
        else:
            other.save_answer(replace(stored, updated_at=T3), [])
        return apply(*args)

    monkeypatch.setattr(store, "apply_sync", overtaken)
    sync(fake_gh, store, T2)
    assert store.answer(10).reaction_sig == "" and store.reactions(10) == []
    monkeypatch.setattr(store, "apply_sync", apply)
    sync(fake_gh, store, T2)
    assert [r.user for r in store.reactions(10)] == ["dan"]
    fake_gh.calls.clear()
    sync(fake_gh, store, T2)
    assert not fetches(fake_gh)
