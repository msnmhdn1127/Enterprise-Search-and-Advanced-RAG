"""Re-ranking of fused candidates.

* ``cross-encoder``: a Sentence Transformers CrossEncoder (default BAAI/bge-reranker-base) scores each
  (query, chunk) pair jointly. Needs ``pip install '.[ml]'``.
* ``lexical``: no model; boosts candidates by query-term coverage. A cheap baseline for benchmarks.
* ``none``: keep fusion order.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from functools import lru_cache

from app.core.config import Settings
from app.models.domain import ScoredChunk
from app.stores.memory import tokenize


class Reranker(ABC):
    name: str

    @abstractmethod
    async def rerank(self, query: str, candidates: list[ScoredChunk], k: int) -> list[ScoredChunk]: ...


class NoReranker(Reranker):
    name = "none"

    async def rerank(self, query, candidates, k):
        return candidates[:k]


class LexicalReranker(Reranker):
    name = "lexical"

    async def rerank(self, query, candidates, k):
        q = set(tokenize(query))
        if not q or not candidates:
            return candidates[:k]
        top = max(c.score for c in candidates) or 1.0
        rescored = []
        for c in candidates:
            terms = set(tokenize(c.chunk.title + " " + c.chunk.text))
            coverage = len(q & terms) / len(q)
            rescored.append(ScoredChunk(c.chunk, 0.5 * c.score / top + 0.5 * coverage, "rerank", c.ranks))
        return sorted(rescored, key=lambda s: -s.score)[:k]


@lru_cache(maxsize=2)
def _cross_encoder(model: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("cross-encoder reranking needs: pip install '.[ml]'") from e
    return CrossEncoder(model)


class CrossEncoderReranker(Reranker):
    name = "cross-encoder"

    def __init__(self, model: str):
        self.model_name = model

    async def rerank(self, query, candidates, k):
        if not candidates:
            return []
        model = _cross_encoder(self.model_name)
        pairs = [(query, f"{c.chunk.title}\n{c.chunk.text}") for c in candidates]
        scores = await asyncio.to_thread(model.predict, pairs, show_progress_bar=False)
        rescored = [ScoredChunk(c.chunk, float(s), "rerank", c.ranks) for c, s in zip(candidates, scores, strict=True)]
        return sorted(rescored, key=lambda s: -s.score)[:k]


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker == "cross-encoder":
        return CrossEncoderReranker(settings.reranker_model)
    if settings.reranker == "lexical":
        return LexicalReranker()
    return NoReranker()
