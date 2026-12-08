from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.models.domain import Chunk, MetadataFilter, ScoredChunk


class VectorStore(ABC):
    name: str

    @abstractmethod
    async def ensure(self, dim: int) -> None: ...

    @abstractmethod
    async def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    async def delete_document(self, document_id: str) -> None: ...

    @abstractmethod
    async def search(
        self, vector: np.ndarray, k: int, acl: list[str] | None, filt: MetadataFilter | None
    ) -> list[ScoredChunk]:
        """Top-k by similarity among chunks whose ACL intersects ``acl`` (None = no ACL filter)."""

    async def close(self) -> None:  # noqa: B027
        pass


class KeywordStore(ABC):
    name: str

    @abstractmethod
    async def ensure(self) -> None: ...

    @abstractmethod
    async def index(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    async def delete_document(self, document_id: str) -> None: ...

    @abstractmethod
    async def search(
        self, query: str, k: int, acl: list[str] | None, filt: MetadataFilter | None
    ) -> list[ScoredChunk]: ...

    async def close(self) -> None:  # noqa: B027
        pass
