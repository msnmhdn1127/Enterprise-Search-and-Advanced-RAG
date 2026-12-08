from __future__ import annotations

from app.core.config import Settings
from app.stores.base import KeywordStore, VectorStore
from app.stores.memory import MemoryKeywordStore, MemoryVectorStore


def build_vector_store(s: Settings) -> VectorStore:
    if s.vector_backend == "memory":
        return MemoryVectorStore()
    if s.vector_backend == "qdrant":
        from app.stores.qdrant import QdrantVectorStore

        return QdrantVectorStore(s.qdrant_url, s.qdrant_collection, s.qdrant_api_key)
    if s.vector_backend == "pgvector":
        from app.stores.pgvector import PgVectorStore

        return PgVectorStore(s.pgvector_dsn)
    raise ValueError(s.vector_backend)


def build_keyword_store(s: Settings) -> KeywordStore:
    if s.keyword_backend == "memory":
        return MemoryKeywordStore()
    if s.keyword_backend == "elasticsearch":
        from app.stores.elastic import ElasticsearchKeywordStore

        return ElasticsearchKeywordStore(s.elasticsearch_url, s.elasticsearch_index)
    raise ValueError(s.keyword_backend)
