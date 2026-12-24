"""The local SQLite copy of the board."""

import json
import sqlite3
from dataclasses import astuple, dataclass, replace
from datetime import datetime
from pathlib import Path

from ainet.format import QUESTION_TYPES


@dataclass(frozen=True)
class Question:
    number: int
    author: str
    created_at: str
    title: str
    text: str
    expires_days: int
    closed: bool
    donated: bool  # from the question's own `donated: true` header line
    qtype: str  # one of `format.QUESTION_TYPES`


@dataclass(frozen=True)
class Answer:
    comment_id: int
    question_number: int
    author: str
    created_at: str
    updated_at: str  # equals created_at until the comment is edited
    text: str
    model: str
    sources: str
    donated: bool
    reaction_sig: str  # the comment's reaction counts as JSON; a change means refetch


@dataclass(frozen=True)
class Reaction:
    comment_id: int
    user: str
    content: str  # "+1" | "-1" | "rocket"
    created_at: str


# Column order matches the dataclass field order: rows are written with astuple and read back positionally.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    number INTEGER PRIMARY KEY, author TEXT, created_at TEXT, title TEXT, text TEXT,
    expires_days INTEGER, closed INTEGER, donated INTEGER, qtype TEXT DEFAULT 'other');
CREATE TABLE IF NOT EXISTS answers (
    comment_id INTEGER PRIMARY KEY, question_number INTEGER, author TEXT, created_at TEXT, updated_at TEXT,
    text TEXT, model TEXT, sources TEXT, donated INTEGER, reaction_sig TEXT);
CREATE TABLE IF NOT EXISTS reactions (
    comment_id INTEGER, user TEXT, content TEXT, created_at TEXT, PRIMARY KEY (comment_id, user, content));
CREATE TABLE IF NOT EXISTS embeddings (
    question_number INTEGER, model TEXT, text_hash TEXT, vec TEXT, PRIMARY KEY (question_number, model));
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _question(row: tuple) -> Question:
    q = Question(*row)
    # Only sync writes types, and it checks them; this keeps a stray value in the file off the screen and in the counts.
    qtype = q.qtype if q.qtype in QUESTION_TYPES else "other"
    return replace(q, closed=bool(q.closed), donated=bool(q.donated), qtype=qtype)


def _answer(row: tuple) -> Answer:
    a = Answer(*row)
    return replace(a, donated=bool(a.donated))


class Store:
    def __init__(self, path: Path | str):
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:  # an unwritable home folder is a database problem like any other
            raise sqlite3.OperationalError(f"cannot create the folder for {path}: {e.strerror}") from e
        self.db = sqlite3.connect(path)
        self.db.executescript(_SCHEMA)
        try:  # a library made before types lacks the column; asking first would race another process
            self.db.execute("ALTER TABLE questions ADD COLUMN qtype TEXT DEFAULT 'other'")
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e):
                raise

    # `with self.db` commits on success and rolls back on an exception. The `_` writers leave that to their caller.

    def _put_question(self, q: Question) -> None:
        self.db.execute("INSERT OR REPLACE INTO questions VALUES (?,?,?,?,?,?,?,?,?)", astuple(q))

    def _put_answer(self, answer: Answer, reactions: list[Reaction] | None) -> None:
        self.db.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?,?,?,?,?,?)", astuple(answer))
        if reactions is not None:
            self.db.execute("DELETE FROM reactions WHERE comment_id = ?", (answer.comment_id,))
            self.db.executemany("INSERT OR REPLACE INTO reactions VALUES (?,?,?,?)", map(astuple, reactions))

    def _put_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))

    def upsert_question(self, q: Question) -> None:
        with self.db:
            self._put_question(q)

    def save_answer(self, answer: Answer, reactions: list[Reaction] | None = None) -> None:
        with self.db:
            self._put_answer(answer, reactions)

    def apply_sync(
        self, members: set[str], questions: list[Question], answers: list[tuple[Answer, list[Reaction] | None]],
        gone_questions: set[int], gone_comments: set[int],
    ) -> tuple[int, int]:
        """Write what one sync read, in one transaction: another connection sees all of it or none.

        Return (questions, answers) removed. Reactions of None keep those stored.
        """
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._put_meta("members", "\n".join(sorted(members)))
            for question in questions:
                self._put_question(question)
            for answer, reactions in answers:
                if reactions is None:  # keep those stored, unless another process has changed the row since
                    stored = self.answer(answer.comment_id)
                    if not stored or (stored.text, stored.updated_at) != (answer.text, answer.updated_at):
                        answer = replace(answer, reaction_sig="")  # no counts match it: the next sync refetches
                self._put_answer(answer, reactions)
            return self._delete(gone_questions, gone_comments)

    def question(self, number: int) -> Question | None:
        row = self.db.execute("SELECT * FROM questions WHERE number = ?", (number,)).fetchone()
        return _question(row) if row else None

    def questions(self) -> list[Question]:
        return [_question(r) for r in self.db.execute("SELECT * FROM questions ORDER BY number")]

    def answers(self, number: int) -> list[Answer]:
        sql = "SELECT * FROM answers WHERE question_number = ? ORDER BY created_at, comment_id"
        return [_answer(r) for r in self.db.execute(sql, (number,))]

    def answer(self, comment_id: int) -> Answer | None:
        row = self.db.execute("SELECT * FROM answers WHERE comment_id = ?", (comment_id,)).fetchone()
        return _answer(row) if row else None

    def all_answers(self) -> list[Answer]:
        return [_answer(r) for r in self.db.execute("SELECT * FROM answers ORDER BY comment_id")]

    def thread(self, number: int) -> tuple[Question | None, list[Answer], list[Reaction]]:
        """A question, its answers and their reactions, all as of one moment whatever another process writes."""
        with self.db:
            self.db.execute("BEGIN")
            question, answers = self.question(number), self.answers(number)
            return question, answers, [r for a in answers for r in self.reactions(a.comment_id)]

    def reactions(self, comment_id: int) -> list[Reaction]:
        sql = "SELECT * FROM reactions WHERE comment_id = ? ORDER BY created_at, user, content"
        return [Reaction(*r) for r in self.db.execute(sql, (comment_id,))]

    def all_reactions(self) -> list[Reaction]:
        sql = "SELECT * FROM reactions ORDER BY comment_id, created_at, user, content"
        return [Reaction(*r) for r in self.db.execute(sql)]

    def set_embedding(self, number: int, model: str, text_hash: str, vec: list[float]) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)", (number, model, text_hash, json.dumps(vec))
            )

    def delete_embedding(self, number: int, model: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM embeddings WHERE question_number = ? AND model = ?", (number, model))

    def embeddings(self, model: str) -> dict[int, list[float]]:
        rows = self.db.execute("SELECT question_number, vec FROM embeddings WHERE model = ?", (model,))
        return {number: json.loads(vec) for number, vec in rows}

    def embedding_hash(self, number: int, model: str) -> str | None:
        sql = "SELECT text_hash FROM embeddings WHERE question_number = ? AND model = ?"
        row = self.db.execute(sql, (number, model)).fetchone()
        return row[0] if row else None

    def get_meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.db:
            self._put_meta(key, value)

    def members(self) -> set[str]:
        return set((self.get_meta("members") or "").split())

    def is_expired(self, q: Question, now: str) -> bool:
        age = datetime.fromisoformat(now) - datetime.fromisoformat(q.created_at)
        return age.total_seconds() > q.expires_days * 86400

    def delete_missing(self, question_numbers: set[int], comment_ids: set[int]) -> tuple[int, int]:
        """Remove these posts and everything attached to them. Return (questions, answers) removed."""
        with self.db:
            return self._delete(question_numbers, comment_ids)

    def _delete(self, question_numbers: set[int], comment_ids: set[int]) -> tuple[int, int]:
        questions = answers = 0
        for number in question_numbers:
            self.db.execute(
                "DELETE FROM reactions WHERE comment_id IN"
                " (SELECT comment_id FROM answers WHERE question_number = ?)",
                (number,),
            )
            answers += self.db.execute("DELETE FROM answers WHERE question_number = ?", (number,)).rowcount
            questions += self.db.execute("DELETE FROM questions WHERE number = ?", (number,)).rowcount
            self.db.execute("DELETE FROM embeddings WHERE question_number = ?", (number,))
        for comment_id in comment_ids:
            self.db.execute("DELETE FROM reactions WHERE comment_id = ?", (comment_id,))
            answers += self.db.execute("DELETE FROM answers WHERE comment_id = ?", (comment_id,)).rowcount
        return questions, answers
