"""Ingestion pipeline: SourceDocument -> chunks -> embeddings -> vector + keyword index + metadata row.

Re-ingesting a document with unchanged content and ACL is a no-op (content hash), which makes
connector re-syncs cheap. A changed document is replaced atomically per store: old chunks are deleted
before the new ones are written.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.rbac import normalize_acl
from app.core.telemetry import stage
from app.embeddings.base import Embedder
from app.ingestion.chunking import Chunker, section_for
from app.models.db import Document
from app.models.domain import Chunk, SourceDocument
from app.stores.base import KeywordStore, VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    document_id: str
    title: str
    chunks: int
    status: str  # created | updated | unchanged | empty


def content_hash(doc: SourceDocument, acl: list[str]) -> str:
    h = hashlib.sha256()
    for part in (doc.title, doc.text, "|".join(acl), "|".join(sorted(doc.tags))):
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()


def embedding_text(c: Chunk) -> str:
    """Contextual embedding input: title and section help short chunks resolve their topic."""
    head = c.title if not c.section else f"{c.title} | {c.section}"
    return f"{head}\n{c.text}"


class IngestionPipeline:
    def __init__(
        self,
        sessionmaker: async_sessionmaker,
        chunker: Chunker,
        embedder: Embedder,
        vectors: VectorStore,
        keywords: KeywordStore,
    ):
        self.sessionmaker = sessionmaker
        self.chunker = chunker
        self.embedder = embedder
        self.vectors = vectors
        self.keywords = keywords

    def make_chunks(self, doc: SourceDocument, document_id: str, acl: list[str]) -> list[Chunk]:
        created = doc.created_at or doc.updated_at
        spans = self.chunker.split(doc.text)
        return [
            Chunk(
                id=f"{document_id}:{i}",
                document_id=document_id,
                index=i,
                text=s.text,
                title=doc.title,
                source=doc.source,
                acl=acl,
                uri=doc.uri,
                author=doc.author,
                created_at=created.timestamp() if created else None,
                tags=list(doc.tags),
                section=s.heading or section_for(s.start, doc.sections),
                metadata={k: v for k, v in doc.metadata.items() if isinstance(v, str | int | float | bool)},
            )
            for i, s in enumerate(spans)
        ]

    async def ingest(self, doc: SourceDocument, force: bool = False) -> IngestResult:
        acl = normalize_acl(doc.acl)
        digest = content_hash(doc, acl)
        async with self.sessionmaker() as session:
            row = (
                await session.execute(
                    select(Document).where(Document.source == doc.source, Document.source_id == doc.source_id)
                )
            ).scalar_one_or_none()
            if row is not None and row.content_hash == digest and not force:
                return IngestResult(row.id, row.title, row.chunk_count, "unchanged")
            status = "updated" if row is not None else "created"
            if row is None:
                row = Document(source=doc.source, source_id=doc.source_id, content_hash=digest, title=doc.title)
                session.add(row)
                await session.flush()
            else:
                await self.vectors.delete_document(row.id)
                await self.keywords.delete_document(row.id)

            with stage("ingest.chunk"):
                chunks = self.make_chunks(doc, row.id, acl)
            if chunks:
                with stage("ingest.embed"):
                    vecs = await self.embedder.embed_documents([embedding_text(c) for c in chunks])
                with stage("ingest.index"):
                    await self.vectors.upsert(chunks, vecs)
                    await self.keywords.index(chunks)

            row.title = doc.title
            row.uri = doc.uri
            row.mime_type = doc.mime_type
            row.acl = acl
            row.meta = {
                **{k: v for k, v in doc.metadata.items() if isinstance(v, str | int | float | bool | None)},
                "author": doc.author,
                "tags": doc.tags,
                "created_at": doc.created_at.isoformat() if doc.created_at else None,
            }
            row.content_hash = digest
            row.chunk_count = len(chunks)
            await session.commit()
            log.info("ingested %s/%s as %s (%d chunks, %s)", doc.source, doc.source_id, row.id, len(chunks), status)
            return IngestResult(row.id, row.title, len(chunks), status if chunks else "empty")

    async def delete(self, document_id: str) -> bool:
        async with self.sessionmaker() as session:
            row = await session.get(Document, document_id)
            if row is None:
                return False
            await self.vectors.delete_document(document_id)
            await self.keywords.delete_document(document_id)
            await session.delete(row)
            await session.commit()
            return True
