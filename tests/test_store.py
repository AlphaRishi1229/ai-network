import os
import sqlite3
from dataclasses import replace

import pytest
from conftest import add_a, add_q

from ainet.store import Reaction, Store


def test_saving_twice_keeps_one_row_with_latest_values(store):
    q = add_q(store, 1); store.upsert_question(replace(q, closed=True))
    a = add_a(store, 10, 1); store.save_answer(replace(a, text="edited", updated_at="2026-12-22T00:00:00Z"))
    assert store.question(1).closed is True and len(store.questions()) == 1
    assert store.answer(10).text == "edited" and len(store.all_answers()) == 1


def test_expiry_boundary(store):
    q = add_q(store, 1, created_at="2026-12-01T00:00:00Z", expires_days=30)
    assert store.is_expired(q, now="2026-12-31T00:00:00Z") is False
    assert store.is_expired(q, now="2026-12-31T00:00:01Z") is True


def test_save_answer_replaces_reactions_only_when_given(store):
    a = add_a(store, 10, 1, reactions=[("ann", "+1"), ("cat", "rocket")])
    store.save_answer(a); assert len(store.reactions(10)) == 2
    store.save_answer(a, [Reaction(10, "cat", "rocket", "2026-12-21T00:00:00Z")])
    assert store.reactions(10) == [Reaction(10, "cat", "rocket", "2026-12-21T00:00:00Z")]


def test_empty_reaction_list_clears_only_that_answer(store):
    a = add_a(store, 10, 1, reactions=[("ann", "+1")])
    add_a(store, 11, 1, reactions=[("cat", "-1")])
    store.save_answer(a, [])
    assert store.reactions(10) == []
    assert store.all_reactions() == [Reaction(11, "cat", "-1", "2026-12-21T00:00:00Z")]


def test_save_answer_is_one_transaction(store):
    a = add_a(store, 10, 1, reactions=[("ann", "+1")])
    unstorable = Reaction(10, "cat", "rocket", object())
    with pytest.raises(Exception):
        store.save_answer(replace(a, text="edited"), [unstorable])
    assert store.answer(10) == a and [r.user for r in store.reactions(10)] == ["ann"]


def test_apply_sync_is_all_or_nothing(store):
    add_q(store, 1)
    a = add_a(store, 10, 1, reactions=[("ann", "+1")])
    before = list(store.db.iterdump())
    unstorable = Reaction(10, "cat", "rocket", object())
    with pytest.raises(Exception):
        store.apply_sync({"ann"}, [store.question(1)], [(replace(a, text="edited"), [unstorable])], set(), {10})
    assert list(store.db.iterdump()) == before


def test_rows_come_back_as_they_were_saved(store):
    q = add_q(store, 1, donated=True)
    a = add_a(store, 10, 1, donated=True, updated_at="2026-12-22T00:00:00Z")
    assert store.question(1) == q and store.questions() == [q]
    assert store.answer(10) == a and store.answers(1) == [a]
    assert store.question(1).donated is True and store.question(1).closed is False
    assert store.answer(10).donated is True
    assert store.question(2) is None and store.answer(11) is None


def test_listing_order_and_filtering(store):
    add_q(store, 2); add_q(store, 1)
    add_a(store, 12, 1, created_at="2026-12-20T02:00:00Z")
    add_a(store, 13, 1, created_at="2026-12-20T01:00:00Z")
    add_a(store, 11, 1, created_at="2026-12-20T02:00:00Z")
    add_a(store, 20, 2)
    assert [q.number for q in store.questions()] == [1, 2]
    assert [a.comment_id for a in store.answers(1)] == [13, 11, 12]
    assert [a.comment_id for a in store.all_answers()] == [11, 12, 13, 20]


def test_embeddings_are_per_model_and_carry_a_hash(store):
    store.set_embedding(1, "e1", "h1", [0.1, 0.2]); store.set_embedding(1, "e2", "h1", [0.3])
    assert store.embeddings("e1") == {1: [0.1, 0.2]} and store.embedding_hash(1, "e1") == "h1"
    assert store.embedding_hash(2, "e1") is None


def test_embedding_is_replaced_for_its_model_only(store):
    store.set_embedding(1, "e1", "h1", [0.1]); store.set_embedding(1, "e2", "h2", [0.2])
    store.set_embedding(1, "e1", "h3", [0.3])
    assert store.embeddings("e1") == {1: [0.3]} and store.embeddings("e2") == {1: [0.2]}
    assert store.embedding_hash(1, "e1") == "h3" and store.embedding_hash(1, "e2") == "h2"


def test_delete_embedding_removes_that_one_vector(store):
    store.set_embedding(1, "e1", "h", [0.1]); store.set_embedding(1, "e2", "h", [0.2])
    store.set_embedding(2, "e1", "h", [0.3])
    store.delete_embedding(1, "e1")
    assert store.embeddings("e1") == {2: [0.3]} and store.embeddings("e2") == {1: [0.2]}
    assert store.embedding_hash(1, "e1") is None


def test_meta_and_members(store):
    assert store.get_meta("members") is None and store.members() == set()
    store.set_meta("members", "")
    assert store.members() == set()
    store.set_meta("members", "ann\nbob")
    assert store.get_meta("members") == "ann\nbob" and store.members() == {"ann", "bob"}


def test_delete_missing(store):
    add_q(store, 1); add_q(store, 2); add_a(store, 10, 1); add_a(store, 11, 1, reactions=[("ann", "+1")])
    add_a(store, 20, 2, reactions=[("ann", "+1")]); store.set_embedding(2, "e", "h", [1.0])
    assert store.delete_missing({2}, {11}) == (1, 2)
    assert [q.number for q in store.questions()] == [1] and [a.comment_id for a in store.all_answers()] == [10]
    assert store.all_reactions() == [] and store.embeddings("e") == {}


def test_delete_missing_counts_each_removed_row_once(store):
    add_q(store, 1); add_q(store, 2); add_a(store, 20, 2); store.set_embedding(1, "e", "h", [1.0])
    assert store.delete_missing({2, 99}, {20, 98}) == (1, 1)
    assert store.embeddings("e") == {1: [1.0]} and store.question(1) is not None


def test_delete_missing_is_one_transaction(store):
    add_q(store, 2); a = add_a(store, 20, 2, reactions=[("ann", "+1")])
    store.set_embedding(2, "e", "h", [1.0])
    with pytest.raises(Exception):
        store.delete_missing({2}, {object()})
    assert store.question(2) is not None and store.answers(2) == [a]
    assert len(store.reactions(20)) == 1 and store.embeddings("e") == {2: [1.0]}


def test_writes_are_committed(tmp_path):
    p = tmp_path / "lib.db"; add_q(Store(p), 1); assert Store(p).question(1) is not None


def test_every_write_method_commits(tmp_path):
    writer = Store(tmp_path / "lib.db")
    reader = Store(tmp_path / "lib.db")
    add_q(writer, 1)
    assert not writer.db.in_transaction and reader.question(1) is not None
    add_a(writer, 10, 1, reactions=[("ann", "+1")])
    assert not writer.db.in_transaction and len(reader.reactions(10)) == 1
    writer.set_embedding(1, "e", "h", [1.0])
    assert not writer.db.in_transaction and reader.embeddings("e") == {1: [1.0]}
    writer.delete_embedding(1, "e")
    assert not writer.db.in_transaction and reader.embeddings("e") == {}
    writer.set_meta("k", "v")
    assert not writer.db.in_transaction and reader.get_meta("k") == "v"
    writer.delete_missing({1}, set())
    assert not writer.db.in_transaction and reader.questions() == []


def test_creates_the_parent_folder(tmp_path):
    Store(tmp_path / "a" / "b" / "lib.db")
    assert (tmp_path / "a" / "b" / "lib.db").is_file()


def test_no_foreign_key_constraints(store):
    tables = [name for (name,) in store.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    assert tables
    assert all(store.db.execute(f"PRAGMA foreign_key_list({t})").fetchall() == [] for t in tables)


def test_a_thread_is_read_as_of_one_moment(tmp_path):
    store = Store(tmp_path / "library.db")
    q = add_q(store, 1)
    a = add_a(store, 10, 1, reactions=[("ann", "+1")])
    other = sqlite3.connect(tmp_path / "library.db", timeout=0)
    refused = []

    def remove_it_meanwhile(sql):  # runs before each statement of the read
        try:
            with other:
                other.execute("DELETE FROM answers")
                other.execute("DELETE FROM reactions")
        except sqlite3.OperationalError:
            refused.append(sql)

    store.db.set_trace_callback(lambda sql: sql.startswith("SELECT * FROM a") and remove_it_meanwhile(sql))
    assert store.thread(1) == (q, [a], store.reactions(10)) and refused
    store.db.set_trace_callback(None)
    assert store.thread(2) == (None, [], [])


def test_a_library_made_before_types_still_opens_and_reads_other(tmp_path):
    path = tmp_path / "library.db"
    old = sqlite3.connect(path)
    with old:
        old.execute(
            "CREATE TABLE questions (number INTEGER PRIMARY KEY, author TEXT, created_at TEXT, title TEXT, text TEXT,"
            " expires_days INTEGER, closed INTEGER, donated INTEGER)"
        )
        old.execute("INSERT INTO questions VALUES (1, 'ann', '2026-12-20T00:00:00Z', 'Q: q', 'q', 90, 0, 0)")
    old.close()
    assert Store(path).question(1).qtype == "other"
    store = Store(path)  # the column is there now: opening again changes nothing
    add_q(store, 2, qtype="fix")
    assert [q.qtype for q in store.questions()] == ["other", "fix"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_an_old_library_that_cannot_be_upgraded_is_an_error_not_a_silent_pass(tmp_path):
    path = tmp_path / "library.db"
    Store(path).db.close()
    db = sqlite3.connect(path)
    db.execute("ALTER TABLE questions DROP COLUMN qtype")  # as a library made before types
    db.commit()
    db.close()
    path.chmod(0o444)
    tmp_path.chmod(0o555)  # SQLite also needs to write beside the file
    try:
        with pytest.raises(sqlite3.OperationalError):
            Store(path)
    finally:
        tmp_path.chmod(0o755)


@pytest.mark.parametrize("stray", ["bug", "Fix", None, "\x1b[31mfix"])
def test_a_type_in_the_file_that_is_not_a_known_one_reads_as_other(store, stray):
    add_q(store, 1, qtype="fix")
    with store.db:
        store.db.execute("UPDATE questions SET qtype = ?", (stray,))
    assert store.question(1).qtype == "other"
    assert [q.qtype for q in store.questions()] == ["other"]
