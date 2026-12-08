from __future__ import annotations

from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk

from app.models.domain import Chunk, MetadataFilter, ScoredChunk
from app.stores.base import KeywordStore

MAPPING = {
    "properties": {
        "chunk_id": {"type": "keyword"},
        "document_id": {"type": "keyword"},
        "text": {"type": "text", "analyzer": "english"},
        "title": {"type": "text", "analyzer": "english"},
        "source": {"type": "keyword"},
        "acl": {"type": "keyword"},
        "author": {"type": "keyword"},
        "tags": {"type": "keyword"},
        "created_at": {"type": "double"},
        "uri": {"type": "keyword", "index": False},
        "section": {"type": "keyword", "index": False},
        "metadata": {"type": "object", "enabled": False},
    }
}


def build_filters(acl: list[str] | None, f: MetadataFilter | None) -> list[dict]:
    out: list[dict] = []
    if acl is not None:
        out.append({"terms": {"acl": acl}})
    if f is not None:
        for field, values in (
            ("source", f.sources),
            ("document_id", f.document_ids),
            ("author", f.authors),
            ("tags", f.tags),
        ):
            if values:
                out.append({"terms": {field: values}})
        if f.created_after or f.created_before:
            rng = {}
            if f.created_after:
                rng["gte"] = f.created_after.timestamp()
            if f.created_before:
                rng["lte"] = f.created_before.timestamp()
            out.append({"range": {"created_at": rng}})
    return out


class ElasticsearchKeywordStore(KeywordStore):
    name = "elasticsearch"

    def __init__(self, url: str, index: str):
        self.client = AsyncElasticsearch(url)
        self.index_name = index

    async def ensure(self) -> None:
        if not await self.client.indices.exists(index=self.index_name):
            await self.client.indices.create(index=self.index_name, mappings=MAPPING)

    async def index(self, chunks: list[Chunk]) -> None:
        actions = [{"_index": self.index_name, "_id": c.id, "_source": c.payload()} for c in chunks]
        await async_bulk(self.client, actions, refresh="wait_for")

    async def delete_document(self, document_id: str) -> None:
        await self.client.delete_by_query(
            index=self.index_name, query={"term": {"document_id": document_id}}, refresh=True
        )

    async def search(self, query, k, acl, filt):
        res = await self.client.search(
            index=self.index_name,
            size=k,
            query={
                "bool": {
                    "must": {"multi_match": {"query": query, "fields": ["text", "title^2"], "type": "best_fields"}},
                    "filter": build_filters(acl, filt),
                }
            },
        )
        return [
            ScoredChunk(Chunk.from_payload(h["_source"]), float(h["_score"]), "keyword") for h in res["hits"]["hits"]
        ]

    async def close(self) -> None:
        await self.client.close()
