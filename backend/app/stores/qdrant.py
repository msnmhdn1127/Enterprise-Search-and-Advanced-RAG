from __future__ import annotations

import uuid

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from app.models.domain import Chunk, MetadataFilter, ScoredChunk
from app.stores.base import VectorStore

_NS = uuid.UUID("6f1c1d2e-8b0a-4d3c-9a43-3f2a2c1d0e11")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


def build_filter(acl: list[str] | None, f: MetadataFilter | None) -> qm.Filter | None:
    must: list[qm.Condition] = []
    if acl is not None:
        must.append(qm.FieldCondition(key="acl", match=qm.MatchAny(any=acl)))
    if f is not None:
        for key, values in (
            ("source", f.sources),
            ("document_id", f.document_ids),
            ("author", f.authors),
            ("tags", f.tags),
        ):
            if values:
                must.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=values)))
        if f.created_after or f.created_before:
            must.append(
                qm.FieldCondition(
                    key="created_at",
                    range=qm.Range(
                        gte=f.created_after.timestamp() if f.created_after else None,
                        lte=f.created_before.timestamp() if f.created_before else None,
                    ),
                )
            )
    return qm.Filter(must=must) if must else None


class QdrantVectorStore(VectorStore):
    name = "qdrant"

    def __init__(self, url: str, collection: str, api_key: str | None = None):
        self.client = AsyncQdrantClient(url=url, api_key=api_key, check_compatibility=False)
        self.collection = collection

    async def ensure(self, dim: int) -> None:
        if await self.client.collection_exists(self.collection):
            return
        await self.client.create_collection(
            self.collection,
            vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
        )
        for field, schema in (
            ("acl", qm.PayloadSchemaType.KEYWORD),
            ("source", qm.PayloadSchemaType.KEYWORD),
            ("document_id", qm.PayloadSchemaType.KEYWORD),
            ("author", qm.PayloadSchemaType.KEYWORD),
            ("tags", qm.PayloadSchemaType.KEYWORD),
            ("created_at", qm.PayloadSchemaType.FLOAT),
        ):
            await self.client.create_payload_index(self.collection, field, field_schema=schema)

    async def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        points = [
            qm.PointStruct(id=point_id(c.id), vector=v.tolist(), payload=c.payload())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), 256):
            await self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    async def delete_document(self, document_id: str) -> None:
        await self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))])
            ),
        )

    async def search(self, vector, k, acl, filt):
        res = await self.client.query_points(
            self.collection,
            query=np.asarray(vector).tolist(),
            limit=k,
            query_filter=build_filter(acl, filt),
            with_payload=True,
        )
        return [ScoredChunk(Chunk.from_payload(p.payload), float(p.score), "dense") for p in res.points]

    async def close(self) -> None:
        await self.client.close()
