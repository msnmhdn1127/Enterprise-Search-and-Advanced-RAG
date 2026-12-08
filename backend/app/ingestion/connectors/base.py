"""Connector framework.

A connector pulls documents from a source system incrementally. Each ``sync`` call receives the cursor
saved by the previous run and yields batches of documents to upsert and source ids to delete, ending
with the cursor to save. The runner ingests through the normal pipeline, so connector documents get the
same chunking, embeddings, ACL enforcement and cache invalidation as uploads.

Access control: each connector maps the source system's permissions to ACL principals:
``email:<address>`` for individual people, ``group:<name>`` for groups or spaces (via a configurable
mapping), and ``public`` only when the source item is open to the whole organization. When permissions
cannot be determined, connectors fall back to a restrictive default group, never to ``public``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.models.domain import SourceDocument


@dataclass
class SyncBatch:
    documents: list[SourceDocument] = field(default_factory=list)
    deleted_source_ids: list[str] = field(default_factory=list)
    cursor: dict[str, Any] | None = None  # set on the final batch, or periodically to checkpoint


class Connector(ABC):
    source: str

    def __init__(self, name: str, config: dict[str, Any], client: httpx.AsyncClient | None = None):
        self.name = name
        self.config = config
        self._client = client

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60)
        return self._client

    def group_acl(self, key: str, default_prefix: str) -> list[str]:
        """Map a container (project, space, channel, site) to ACL groups using config ``acl_map``."""
        mapped = (self.config.get("acl_map") or {}).get(key)
        if mapped:
            return list(mapped) if isinstance(mapped, list) else [mapped]
        return [f"group:{default_prefix}-{key}".lower()]

    @abstractmethod
    def sync(self, cursor: dict[str, Any]) -> AsyncIterator[SyncBatch]: ...

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
