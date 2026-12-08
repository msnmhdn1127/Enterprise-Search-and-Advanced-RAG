"""Rank fusion for hybrid retrieval."""

from __future__ import annotations

from app.models.domain import ScoredChunk


def reciprocal_rank_fusion(result_lists: dict[str, list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """RRF (Cormack et al., 2009): score(d) = sum over engines of 1 / (k + rank(d))."""
    fused: dict[str, ScoredChunk] = {}
    for engine, results in result_lists.items():
        for rank, sc in enumerate(results, start=1):
            entry = fused.get(sc.chunk.id)
            if entry is None:
                entry = fused[sc.chunk.id] = ScoredChunk(sc.chunk, 0.0, "hybrid")
            entry.score += 1.0 / (k + rank)
            entry.ranks[engine] = rank
    return sorted(fused.values(), key=lambda s: -s.score)


def weighted_fusion(result_lists: dict[str, list[ScoredChunk]], weights: dict[str, float]) -> list[ScoredChunk]:
    """Convex combination of min-max normalized scores. Sensitive to score distributions; RRF is the default."""
    fused: dict[str, ScoredChunk] = {}
    for engine, results in result_lists.items():
        if not results:
            continue
        scores = [r.score for r in results]
        lo, hi = min(scores), max(scores)
        span = (hi - lo) or 1.0
        w = weights.get(engine, 1.0)
        for rank, sc in enumerate(results, start=1):
            entry = fused.get(sc.chunk.id)
            if entry is None:
                entry = fused[sc.chunk.id] = ScoredChunk(sc.chunk, 0.0, "hybrid")
            entry.score += w * (sc.score - lo) / span
            entry.ranks[engine] = rank
    return sorted(fused.values(), key=lambda s: -s.score)
