"""Wires settings into concrete services. One container per app instance (and per benchmark run)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import delete, func, select

from app.cache.semantic import AnswerCache, build_cache
from app.core.config import Settings
from app.core.db import Database
from app.embeddings.base import Embedder, build_embedder
from app.generation.answer import AnswerGenerator
from app.generation.chat import ChatService
from app.ingestion.chunking import build_chunker
from app.ingestion.pipeline import IngestionPipeline, IngestResult
from app.memory.history import ConversationStore
from app.models.db import Document
from app.models.domain import SourceDocument
from app.retrieval.rerank import build_reranker
from app.retrieval.rewrite import build_rewriter
from app.retrieval.search import SearchService
from app.stores.base import KeywordStore, VectorStore
from app.stores.factory import build_keyword_store, build_vector_store

log = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    db: Database
    embedder: Embedder
    vectors: VectorStore
    keywords: KeywordStore
    pipeline: IngestionPipeline
    search: SearchService
    chat: ChatService
    cache: AnswerCache
    conversations: ConversationStore

    @classmethod
    def build(cls, settings: Settings) -> Container:
        db = Database(settings)
        embedder = build_embedder(settings)
        vectors = build_vector_store(settings)
        keywords = build_keyword_store(settings)
        chunker = build_chunker(settings, encode=embedder._encode)
        pipeline = IngestionPipeline(db.sessionmaker, chunker, embedder, vectors, keywords)
        search = SearchService(
            settings, embedder, vectors, keywords, build_rewriter(settings), build_reranker(settings)
        )
        cache = build_cache(settings)
        conversations = ConversationStore(db.sessionmaker)
        chat = ChatService(settings, search, AnswerGenerator(settings), conversations, cache, embedder)
        return cls(settings, db, embedder, vectors, keywords, pipeline, search, chat, cache, conversations)

    async def start(self) -> None:
        await self.db.create_all()
        await self.vectors.ensure(self.embedder.dim)
        await self.keywords.ensure()
        await self._drop_records_of_lost_index()

    async def _drop_records_of_lost_index(self) -> None:
        """In-memory stores start empty, but document rows persist in the metadata database.

        Without this, a restart (including every ``--reload``) leaves documents listed but unsearchable, and
        re-uploading them is skipped as "unchanged", so chat answers "could not find" until the database is
        deleted. Dropping the stale rows keeps the document list truthful and lets a re-upload index again.
        """
        if self.settings.vector_backend != "memory" and self.settings.keyword_backend != "memory":
            return
        async with self.db.sessionmaker() as s:
            stale = (await s.execute(select(func.count()).select_from(Document))).scalar_one()
            if stale:
                await s.execute(delete(Document))
                await s.commit()
                log.warning(
                    "in-memory search index starts empty: removed %d document record(s) from a previous run; "
                    "upload them again, or use Qdrant/pgvector and Elasticsearch to keep documents across restarts",
                    stale,
                )

    async def stop(self) -> None:
        await self.vectors.close()
        await self.keywords.close()
        if hasattr(self.cache, "close"):
            await self.cache.close()
        await self.db.dispose()

    async def ingest(self, doc: SourceDocument, force: bool = False) -> IngestResult:
        result = await self.pipeline.ingest(doc, force=force)
        if result.status in ("created", "updated"):
            await self.cache.bump_version()
        return result

    async def delete_document(self, document_id: str) -> bool:
        ok = await self.pipeline.delete(document_id)
        if ok:
            await self.cache.bump_version()
        return ok
