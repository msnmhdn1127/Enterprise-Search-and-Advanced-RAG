"""Chat orchestration: history -> cache -> retrieval -> generation -> persistence, as a stream of events."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import AsyncIterator
from typing import Any

from app.cache.semantic import AnswerCache, partition_key
from app.core.config import Settings
from app.core.langfuse import export_turn
from app.core.rbac import Principal
from app.core.telemetry import stage, start_trace
from app.embeddings.base import Embedder
from app.generation.answer import AnswerGenerator, citations_for, used_citations
from app.generation.llm import cost_usd
from app.memory.history import ConversationStore
from app.models.domain import MetadataFilter
from app.retrieval.search import SearchService

log = logging.getLogger(__name__)


def config_fingerprint(s: Settings) -> str:
    parts = [
        s.retriever,
        s.fusion,
        s.reranker,
        s.query_rewriter,
        s.embedding_model,
        s.chunker,
        str(s.top_k),
        s.llm_provider,
        s.llm_model,
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


class ChatService:
    def __init__(
        self,
        settings: Settings,
        search: SearchService,
        generator: AnswerGenerator,
        conversations: ConversationStore,
        cache: AnswerCache,
        embedder: Embedder,
    ):
        self.s = settings
        self.search = search
        self.generator = generator
        self.conversations = conversations
        self.cache = cache
        self.embedder = embedder

    async def ask(
        self,
        principal: Principal,
        question: str,
        conversation_id: str | None = None,
        filters: MetadataFilter | None = None,
        use_cache: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        trace = start_trace()
        conv = await self.conversations.get_or_create(principal.user_id, conversation_id, question)
        history = await self.conversations.history(conv.id, self.s.history_turns)
        acl = principal.acl_principals
        filt_dict = filters.model_dump(mode="json", exclude_none=True) if filters else None
        partition = partition_key(principal.scope_key, filt_dict, config_fingerprint(self.s))
        cacheable = use_cache and not history

        cached_kind, answer, citations, rewritten = None, "", [], question
        qvec = None
        if cacheable:
            with stage("cache.lookup"):
                qvec = await self.embedder.embed_query(question)
                hit = await self.cache.lookup(partition, question, qvec)
            if hit is not None:
                entry, cached_kind = hit
                answer, citations = entry.answer, entry.citations

        yield {"type": "meta", "conversation_id": conv.id, "cached": cached_kind}

        if cached_kind is None:
            result = await self.search.search(question, acl, filters, history=history)
            rewritten = result.query.standalone
            all_cites = citations_for(result.hits)
            yield {
                "type": "sources",
                "rewritten_query": rewritten,
                "sources": [c.to_dict() for c in all_cites],
            }
            parts: list[str] = []
            with stage("generate"):
                try:
                    async for delta in self.generator.stream(question, result.hits, history):
                        parts.append(delta)
                        yield {"type": "delta", "text": delta}
                except Exception as e:
                    log.exception("generation failed")
                    yield {"type": "error", "message": f"answer generation failed: {e}"}
                    return
            answer = "".join(parts)
            citations = [c.to_dict() for c in used_citations(answer, all_cites)]
            if cacheable and qvec is not None and result.hits:
                await self.cache.store(partition, question, qvec, answer, citations)
        else:
            yield {"type": "sources", "rewritten_query": question, "sources": citations}
            yield {"type": "delta", "text": answer}

        await self.conversations.append(conv.id, "user", question)
        await self.conversations.append(conv.id, "assistant", answer, citations)
        cost = cost_usd(self.s, trace.input_tokens, trace.output_tokens)
        stages = {k: round(v, 2) for k, v in trace.stages.items()}
        export_turn(
            self.s,
            user_id=principal.user_id,
            conversation_id=conv.id,
            question=question,
            answer=answer,
            sources=citations,
            stages=stages,
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
            cost=cost,
            cached=cached_kind,
        )
        yield {
            "type": "done",
            "conversation_id": conv.id,
            "answer": answer,
            "citations": citations,
            "cached": cached_kind,
            "usage": {
                "input_tokens": trace.input_tokens,
                "output_tokens": trace.output_tokens,
                "cost_usd": round(cost, 6),
            },
            "timings_ms": stages,
        }
