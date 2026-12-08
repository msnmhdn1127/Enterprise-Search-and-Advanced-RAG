"""Core domain objects shared by ingestion, stores, retrieval and generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


@dataclass
class SourceDocument:
    """A document as produced by a connector or upload, before chunking."""

    source: str  # upload | jira | confluence | slack | email | sharepoint | bench
    source_id: str  # stable id in the source system
    title: str
    text: str
    uri: str | None = None
    mime_type: str | None = None
    acl: list[str] = field(default_factory=list)
    author: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # optional structure hints from parsers: [(char_offset, label)], e.g. pages or headings
    sections: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class Chunk:
    id: str  # f"{document_id}:{index}"
    document_id: str
    index: int
    text: str
    title: str
    source: str
    acl: list[str]
    uri: str | None = None
    author: str | None = None
    created_at: float | None = None  # unix seconds, for range filters
    tags: list[str] = field(default_factory=list)
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        return {
            "chunk_id": self.id,
            "document_id": self.document_id,
            "index": self.index,
            "text": self.text,
            "title": self.title,
            "source": self.source,
            "acl": self.acl,
            "uri": self.uri,
            "author": self.author,
            "created_at": self.created_at,
            "tags": self.tags,
            "section": self.section,
            "metadata": self.metadata,
        }

    @classmethod
    def from_payload(cls, p: dict[str, Any]) -> Chunk:
        return cls(
            id=p["chunk_id"],
            document_id=p["document_id"],
            index=p.get("index", 0),
            text=p.get("text", ""),
            title=p.get("title", ""),
            source=p.get("source", ""),
            acl=list(p.get("acl") or []),
            uri=p.get("uri"),
            author=p.get("author"),
            created_at=p.get("created_at"),
            tags=list(p.get("tags") or []),
            section=p.get("section"),
            metadata=dict(p.get("metadata") or {}),
        )


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    retriever: str = ""  # dense | keyword | hybrid | rerank
    ranks: dict[str, int] = field(default_factory=dict)  # per-engine rank before fusion (1-based)


class MetadataFilter(BaseModel):
    """Filters applied inside every engine query, alongside the ACL filter."""

    sources: list[str] | None = None
    document_ids: list[str] | None = None
    authors: list[str] | None = None
    tags: list[str] | None = Field(default=None, description="match chunks having any of these tags")
    created_after: datetime | None = None
    created_before: datetime | None = None

    def is_empty(self) -> bool:
        return not any(
            [
                self.sources,
                self.document_ids,
                self.authors,
                self.tags,
                self.created_after,
                self.created_before,
            ]
        )


def payload_matches(payload: dict[str, Any], acl: list[str] | None, f: MetadataFilter | None) -> bool:
    """Reference implementation of ACL + metadata filtering, used by in-memory stores and tests."""
    if acl is not None and not set(acl) & set(payload.get("acl") or []):
        return False
    if f is None:
        return True
    if f.sources and payload.get("source") not in f.sources:
        return False
    if f.document_ids and payload.get("document_id") not in f.document_ids:
        return False
    if f.authors and payload.get("author") not in f.authors:
        return False
    if f.tags and not set(f.tags) & set(payload.get("tags") or []):
        return False
    ts = payload.get("created_at")
    if f.created_after and (ts is None or ts < f.created_after.timestamp()):
        return False
    if f.created_before and (ts is None or ts > f.created_before.timestamp()):
        return False
    return True
