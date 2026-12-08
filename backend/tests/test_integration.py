"""Contract tests for the real backends. Run with `make services && make integration`."""

import os
import uuid
from datetime import UTC, datetime

import pytest

from app.cache.semantic import RedisCache
from app.embeddings.base import HashEmbedder
from app.models.domain import Chunk, MetadataFilter

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("RAG_INTEGRATION"), reason="set RAG_INTEGRATION=1 with services running"),
]

CHUNKS = [
    Chunk(
        id="a:0",
        document_id="a",
        index=0,
        text="WireGuard VPN token rotation every 90 days",
        title="VPN",
        source="confluence",
        acl=["public"],
        tags=["it"],
        created_at=datetime(2024, 1, 1, tzinfo=UTC).timestamp(),
    ),
    Chunk(
        id="b:0",
        document_id="b",
        index=0,
        text="Postgres failover runbook PLAT-1423",
        title="Failover",
        source="jira",
        acl=["group:engineering"],
        author="sre",
        created_at=datetime(2025, 6, 1, tzinfo=UTC).timestamp(),
    ),
]


def vector_stores():
    from app.stores.pgvector import PgVectorStore
    from app.stores.qdrant import QdrantVectorStore

    suffix = uuid.uuid4().hex[:8]
    return [
        QdrantVectorStore("http://localhost:6333", f"test_{suffix}"),
        PgVectorStore("postgresql://rag:rag@localhost:5432/rag", f"test_{suffix}"),
    ]


@pytest.mark.parametrize("idx", [0, 1], ids=["qdrant", "pgvector"])
async def test_vector_store_contract(idx):
    store = vector_stores()[idx]
    emb = HashEmbedder()
    await store.ensure(emb.dim)
    await store.upsert(CHUNKS, await emb.embed_documents([c.text for c in CHUNKS]))
    q = await emb.embed_query("postgres failover runbook")
    assert [h.chunk.id for h in await store.search(q, 5, ["public", "group:engineering"], None)][0] == "b:0"
    assert "b:0" not in [h.chunk.id for h in await store.search(q, 5, ["public"], None)]
    f = MetadataFilter(created_after=datetime(2025, 1, 1, tzinfo=UTC))
    assert [h.chunk.id for h in await store.search(q, 5, ["public", "group:engineering"], f)] == ["b:0"]
    f = MetadataFilter(tags=["it"])
    assert [h.chunk.id for h in await store.search(q, 5, None, f)] == ["a:0"]
    await store.delete_document("b")
    assert "b:0" not in [h.chunk.id for h in await store.search(q, 5, None, None)]
    await store.close()


async def test_elasticsearch_contract():
    from app.stores.elastic import ElasticsearchKeywordStore

    store = ElasticsearchKeywordStore("http://localhost:9200", f"test_{uuid.uuid4().hex[:8]}")
    await store.ensure()
    await store.index(CHUNKS)
    hits = await store.search("PLAT-1423 failover", 5, ["public", "group:engineering"], None)
    assert hits[0].chunk.id == "b:0"
    assert await store.search("PLAT-1423 failover", 5, ["public"], None) == []
    assert [h.chunk.id for h in await store.search("runbook vpn", 5, None, MetadataFilter(authors=["sre"]))] == ["b:0"]
    await store.delete_document("b")
    assert await store.search("failover", 5, None, None) == []
    await store.client.indices.delete(index=store.index_name)
    await store.close()


async def test_redis_cache_contract():
    cache = RedisCache("redis://localhost:6379/15", threshold=0.9, ttl=60)
    await cache.r.flushdb()
    emb = HashEmbedder()
    v = await emb.embed_query("what is the vpn rotation period")
    await cache.store("p1", "What is the VPN rotation period?", v, "90 days [1]", [{"n": 1}])
    hit = await cache.lookup("p1", "what is the vpn rotation period", v)
    assert hit is not None and hit[1] == "exact"
    assert await cache.lookup("p2", "what is the vpn rotation period", v) is None
    await cache.bump_version()
    assert await cache.lookup("p1", "what is the vpn rotation period", v) is None
    await cache.close()


def test_full_stack_api(tmp_path):
    """The API end to end on Postgres, Qdrant, Elasticsearch and Redis."""
    import psycopg
    from fastapi.testclient import TestClient

    from app.core.config import Settings
    from app.main import create_app
    from tests.conftest import login

    suffix = uuid.uuid4().hex[:8]
    with psycopg.connect("postgresql://rag:rag@localhost:5432/rag", autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE e2e_{suffix}")
    s = Settings(
        database_url=f"postgresql+asyncpg://rag:rag@localhost:5432/e2e_{suffix}",
        vector_backend="qdrant",
        qdrant_collection=f"e2e_{suffix}",
        keyword_backend="elasticsearch",
        elasticsearch_index=f"e2e_{suffix}",
        cache_backend="redis",
        redis_url="redis://localhost:6379/14",
        embedding_provider="hash",
        llm_provider="extractive",
        jwt_secret="x" * 32,
    )
    with TestClient(create_app(s)) as client:
        email = f"admin-{suffix}@corp.com"
        client.post("/api/auth/register", json={"email": email, "password": "password123"})
        h = login(client, email)
        me = client.get("/api/auth/me", headers=h).json()
        client.patch(f"/api/admin/users/{me['id']}", headers=h, json={"groups": ["engineering"]})
        r = client.post(
            "/api/documents/text",
            headers=h,
            json={
                "title": "On-call policy",
                "text": "On-call engineers must acknowledge pages within 5 minutes.",
                "acl": ["group:engineering"],
            },
        )
        assert r.status_code == 201, r.text
        body = {"question": f"How fast must on-call acknowledge pages? {suffix}", "stream": False}
        first = client.post("/api/chat", headers=h, json=body).json()
        assert "5 minutes" in first["answer"] and first["citations"]
        assert client.post("/api/chat", headers=h, json=body).json()["cached"] == "exact"
