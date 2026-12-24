"""Fixtures and helpers shared by the tests. Later tasks extend this file."""

import pytest

from ainet.store import Answer, Question, Reaction, Store


@pytest.fixture
def store():
    return Store(":memory:")


def add_q(
    store, number, author="ann", text="q", created_at="2026-12-20T00:00:00Z",
    expires_days=90, closed=False, donated=False,
) -> Question:
    q = Question(number, author, created_at, "Q: " + text, text, expires_days, closed, donated)
    store.upsert_question(q)
    return q


def add_a(
    store, comment_id, question_number, author="bob", text="a", created_at="2026-12-20T01:00:00Z",
    updated_at=None, model="m", donated=False, reactions=None,
) -> Answer:
    a = Answer(
        comment_id, question_number, author, created_at, updated_at or created_at,
        text, model, "none", donated, "{}",
    )
    if reactions is not None:
        reactions = [Reaction(comment_id, user, content, "2026-12-21T00:00:00Z") for user, content in reactions]
    store.save_answer(a, reactions)
    return a
