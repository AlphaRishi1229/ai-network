"""Find the stored questions nearest in meaning to a new one."""

import hashlib
import math

from ainet.config import Config
from ainet.llm import MAX_QUESTION_CHARS, ModelUnavailable, default_post, embed
from ainet.store import Store

PROBE_TEXT = "ainet probe"  # fixed, so no member has a say in whether it can be embedded


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    if len(a) != len(b) or not norm:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / norm


def nearest(
    vec: list[float], store: Store, cfg: Config, now: str, k: int = 3,
    exclude: int | None = None, min_similarity: float | None = None,
) -> list[tuple[int, float]]:
    """(question number, similarity) of the closest unexpired questions, most similar first."""
    minimum = cfg.match_threshold if min_similarity is None else min_similarity
    vectors = store.embeddings(cfg.embed_model)
    scored = [
        (q.number, cosine(vec, vectors[q.number]))
        for q in store.questions()
        if q.number in vectors and q.number != exclude and not store.is_expired(q, now)
    ]
    return sorted((s for s in scored if s[1] >= minimum), key=lambda s: -s[1])[:k]


def index_missing(store: Store, cfg: Config, post=default_post, failed: set[int] | None = None) -> int:
    """Embed the questions that are new or edited since they were last embedded. Return how many.

    A question the server cannot embed is passed over and added to `failed`; those in `failed` are not tried.
    A server that cannot embed the probe text either is broken, and its ModelUnavailable is raised.
    """
    count = 0
    server_works = False
    for q in store.questions():
        digest = text_hash(q.text)
        # Ollama returns no vector for an empty input.
        current = store.embedding_hash(q.number, cfg.embed_model) == digest
        if current or not q.text.strip() or q.number in (failed or ()):
            continue
        try:
            vec = embed(q.text[:MAX_QUESTION_CHARS], cfg, post)
        except ModelUnavailable as e:
            if not e.per_input:
                raise
            if not server_works:
                embed(PROBE_TEXT, cfg, post)
                server_works = True
            if failed is not None:
                failed.add(q.number)
            continue
        server_works = True
        store.set_embedding(q.number, cfg.embed_model, digest, vec)
        count += 1
    return count
