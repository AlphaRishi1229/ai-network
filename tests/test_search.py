import hashlib
from dataclasses import replace

import pytest
from conftest import NOW, add_q

from ainet.llm import MAX_QUESTION_CHARS, ModelUnavailable
from ainet.search import cosine, index_missing, nearest, text_hash


def test_text_hash_is_sha256_hex():
    assert text_hash("é") == hashlib.sha256("é".encode()).hexdigest()


def test_cosine():
    assert cosine([3.0, 0.0], [5.0, 0.0]) == 1.0 and cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == -1.0
    assert cosine([1.0], [1.0, 0.0]) == 0.0
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0 and cosine([1.0, 0.0], [0.0, 0.0]) == 0.0


def test_nearest_orders_limits_and_filters(store, cfg):
    # similarity to [1, 0]: 1.0, 0.9, 0, 1.0, 1.0
    vecs = {1: [1.0, 0.0], 2: [0.9, 0.436], 3: [0.0, 1.0], 5: [1.0, 0.0], 6: [1.0, 0.0]}
    for n, v in vecs.items():
        add_q(store, n, created_at="2026-01-01T00:00:00Z" if n == 5 else "2026-12-20T00:00:00Z",
              expires_days=30 if n == 5 else 90)
        store.set_embedding(n, cfg.embed_model, "h", v)
    got = nearest([1.0, 0.0], store, cfg, now=NOW, exclude=6)
    assert [n for n, _ in got] == [1, 2]  # 3 below threshold, 5 expired, 6 excluded
    assert got[0][1] == 1.0 and got[1][1] == pytest.approx(0.9, abs=0.001)
    assert [n for n, _ in nearest([1.0, 0.0], store, cfg, now=NOW, k=1, exclude=6)] == [1]
    assert [n for n, _ in nearest([1.0, 0.0], store, cfg, now=NOW, exclude=6, min_similarity=0.0)] == [1, 2, 3]


def test_nearest_is_most_similar_first_and_at_most_three(store, cfg):
    for n, v in enumerate([[0.85, 0.527], [0.9, 0.436], [0.95, 0.312], [1.0, 0.0]], start=1):
        add_q(store, n)
        store.set_embedding(n, cfg.embed_model, "h", v)
    assert [n for n, _ in nearest([1.0, 0.0], store, cfg, now=NOW)] == [4, 3, 2]


def test_nearest_minimum_is_inclusive_and_defaults_to_the_config(store, cfg):
    add_q(store, 1)
    store.set_embedding(1, cfg.embed_model, "h", [3.0, 4.0])  # similarity 0.6
    assert nearest([1.0, 0.0], store, replace(cfg, match_threshold=0.6), now=NOW) == [(1, 0.6)]
    assert nearest([1.0, 0.0], store, replace(cfg, match_threshold=0.61), now=NOW) == []


def test_other_models_vectors_are_ignored(store, cfg):
    add_q(store, 1)
    store.set_embedding(1, "old-model", "h", [1.0, 0.0])
    assert nearest([1.0, 0.0], store, cfg, now=NOW) == []


def test_index_missing_embeds_new_and_edited_only(store, cfg, fake_post):
    add_q(store, 1, text="same")
    store.set_embedding(1, cfg.embed_model, text_hash("same"), [1.0])
    add_q(store, 2, text="new")
    add_q(store, 3, text="edited")
    store.set_embedding(3, cfg.embed_model, text_hash("old"), [1.0])
    assert index_missing(store, cfg, post=fake_post) == 2 and len(fake_post.calls) == 2
    assert [payload["input"] for _, payload, _ in fake_post.calls] == ["new", "edited"]
    assert store.embeddings(cfg.embed_model)[3] == fake_post.vector("edited")
    assert index_missing(store, cfg, post=fake_post) == 0 and len(fake_post.calls) == 2


def test_index_missing_embeds_a_question_indexed_under_another_model(store, cfg, fake_post):
    add_q(store, 1, text="t")
    store.set_embedding(1, "old-model", text_hash("t"), [1.0])
    assert index_missing(store, cfg, post=fake_post) == 1


def test_index_missing_skips_empty_text(store, cfg, fake_post):
    # Ollama returns no vector for an empty input, which would stop every later index run.
    add_q(store, 1, text="")
    add_q(store, 2, text=" \n")
    add_q(store, 3, text="real")
    assert index_missing(store, cfg, post=fake_post) == 1 and len(fake_post.calls) == 1


def failing_for(fake_post, exc, *texts):
    """fake_post, except that embedding any of `texts` raises `exc`. Also returns every text it was sent."""
    sent = []

    def post(url, payload, timeout):
        sent.append(payload["input"])
        if payload["input"] in texts:
            raise exc
        return fake_post(url, payload, timeout)

    return post, sent


def add_abc(store):
    for n, text in enumerate("abc", start=1):
        add_q(store, n, text=text)


def test_index_missing_keeps_what_was_embedded_before_a_failure(store, cfg, fake_post):
    add_abc(store)
    post, _ = failing_for(fake_post, ConnectionRefusedError(), "b")
    failed = set()
    with pytest.raises(ModelUnavailable):
        index_missing(store, cfg, post=post, failed=failed)
    assert list(store.embeddings(cfg.embed_model)) == [1] and failed == set()


@pytest.mark.parametrize("remember", [False, True])
@pytest.mark.parametrize("kind", ["http", "malformed"])
def test_a_question_that_cannot_be_embedded_is_passed_over_without_a_probe(store, cfg, fake_post, kind, remember):
    failed = set() if remember else None
    add_abc(store)
    store.set_embedding(1, cfg.embed_model, "old-hash", [1.0])
    store.set_embedding(1, "other-model", "old-hash", [1.0])
    post, sent = failing_for(fake_post, ModelUnavailable("x", kind=kind), "a", "b")
    assert index_missing(store, cfg, post=post, failed=failed) == 1 and sent == ["a", "b", "c"]
    assert list(store.embeddings(cfg.embed_model)) == [3] and failed in (None, {1, 2})
    assert list(store.embeddings("other-model")) == [1]


def test_a_timeout_drops_the_stale_vector_and_ends_the_run_without_a_failed_set(store, cfg, fake_post):
    add_abc(store)
    store.set_embedding(1, cfg.embed_model, "old-hash", [1.0])
    post, sent = failing_for(fake_post, TimeoutError(), "a")
    with pytest.raises(ModelUnavailable):
        index_missing(store, cfg, post=post)
    assert sent == ["a"] and store.embeddings(cfg.embed_model) == {}


@pytest.mark.parametrize("kind", ["unreachable", "missing-model"])
def test_a_server_that_is_gone_touches_nothing(store, cfg, fake_post, kind):
    add_abc(store)
    store.set_embedding(1, cfg.embed_model, "old-hash", [1.0])
    fake_post.fail_once(ModelUnavailable("x", kind=kind))
    failed = set()
    with pytest.raises(ModelUnavailable):
        index_missing(store, cfg, post=fake_post, failed=failed)
    assert failed == set() and store.embeddings(cfg.embed_model) == {1: [1.0]} and len(fake_post.calls) == 1


def test_embed_failure_policy_in_index_missing(store, cfg, fake_post):
    add_q(store, 1, text="bad"); add_q(store, 2, text="good"); store.set_embedding(1, cfg.embed_model, "old-hash", [1.0])
    fake_post.fail_once(ModelUnavailable("x", kind="http")); failed = set()
    assert index_missing(store, cfg, post=fake_post, failed=failed) == 1 and failed == {1}
    assert 1 not in store.embeddings(cfg.embed_model) and len(fake_post.calls) == 2   # the stale vector is gone; no probe call


def test_embed_timeout_cools_the_question_and_ends_the_run(store, cfg, fake_post):
    add_q(store, 1); add_q(store, 2); fake_post.fail_once(ModelUnavailable("x", kind="timeout")); failed = set()
    with pytest.raises(ModelUnavailable): index_missing(store, cfg, post=fake_post, failed=failed)
    assert failed == {1} and len(fake_post.calls) == 1


def test_index_missing_does_not_try_the_failed_ones(store, cfg, fake_post):
    add_q(store, 1, text="a")
    add_q(store, 2, text="b")
    assert index_missing(store, cfg, post=fake_post, failed={1}) == 1
    assert [payload["input"] for _, payload, _ in fake_post.calls] == ["b"]


def test_index_missing_sends_only_the_start_of_a_long_question(store, cfg, fake_post):
    add_q(store, 1, text="x" * 60000)
    assert index_missing(store, cfg, post=fake_post) == 1
    assert fake_post.calls[0][1]["input"] == "x" * MAX_QUESTION_CHARS
    assert store.embedding_hash(1, cfg.embed_model) == text_hash("x" * 60000)  # so it is not embedded again
