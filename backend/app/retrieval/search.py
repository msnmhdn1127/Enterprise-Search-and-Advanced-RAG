"""The retrieval pipeline: rewrite -> (dense || keyword) per query variant -> fuse -> rerank.

ACL and metadata filters are passed into every engine call, so filtering happens inside Qdrant /
pgvector / Elasticsearch, before ranking, never as a post-filter that could leak or starve results.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.telemetry import stage
from app.embeddings.base import Embedder
from app.models.domain import MetadataFilter, ScoredChunk
from app.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion
from app.retrieval.rerank import Reranker
from app.retrieval.rewrite import QueryRewriter, RewrittenQuery
from app.stores.base import KeywordStore, VectorStore


@dataclass
class SearchResult:
    query: RewrittenQuery
    hits: list[ScoredChunk]
    candidates: int = 0
    engines: list[str] = field(default_factory=list)


class SearchService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vectors: VectorStore,
        keywords: KeywordStore,
        rewriter: QueryRewriter,
        reranker: Reranker,
    ):
        self.s = settings
        self.embedder = embedder
        self.vectors = vectors
        self.keywords = keywords
        self.rewriter = rewriter
        self.reranker = reranker

    async def _dense(self, q: str, k: int, acl, filt) -> list[ScoredChunk]:
        with stage("retrieve.embed_query"):
            vec = await self.embedder.embed_query(q)
        with stage("retrieve.dense"):
            return await self.vectors.search(vec, k, acl, filt)

    async def _keyword(self, q: str, k: int, acl, filt) -> list[ScoredChunk]:
        with stage("retrieve.keyword"):
            return await self.keywords.search(q, k, acl, filt)

    async def search(
        self,
        query: str,
        acl: list[str] | None,
        filt: MetadataFilter | None = None,
        history: list[dict] | None = None,
        top_k: int | None = None,
        retriever: str | None = None,
        rewrite: bool = True,
    ) -> SearchResult:
        top_k = top_k or self.s.top_k
        mode = retriever or self.s.retriever
        cand_k = max(self.s.candidate_k, top_k)
        filt = None if filt is None or filt.is_empty() else filt

        with stage("rewrite"):
            rq = await self.rewriter.rewrite(query, history or []) if rewrite else RewrittenQuery(query, query)

        tasks: dict[str, asyncio.Task] = {}
        async with asyncio.TaskGroup() as tg:
            for i, q in enumerate(rq.all_queries):
                if mode in ("dense", "hybrid"):
                    tasks[f"dense:{i}"] = tg.create_task(self._dense(q, cand_k, acl, filt))
                if mode in ("keyword", "hybrid"):
                    tasks[f"keyword:{i}"] = tg.create_task(self._keyword(q, cand_k, acl, filt))
        lists = {name: t.result() for name, t in tasks.items()}

        with stage("retrieve.fuse"):
            if len(lists) == 1:
                fused = next(iter(lists.values()))
            elif self.s.fusion == "weighted":
                w = self.s.hybrid_dense_weight
                fused = weighted_fusion(lists, {n: (w if n.startswith("dense") else 1 - w) for n in lists})
            else:
                fused = reciprocal_rank_fusion(lists, self.s.rrf_k)

        with stage("rerank"):
            hits = await self.reranker.rerank(rq.standalone, fused[:cand_k], top_k)
        return SearchResult(rq, hits, len(fused), sorted(lists))
