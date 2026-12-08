"""pgvector store: vectors live next to metadata in Postgres. Install with ``pip install '.[pgvector]'``."""

from __future__ import annotations

import json

import numpy as np

from app.models.domain import Chunk, MetadataFilter, ScoredChunk
from app.stores.base import VectorStore


def build_where(acl: list[str] | None, f: MetadataFilter | None) -> tuple[str, list]:
    clauses, params = [], []
    if acl is not None:
        clauses.append("acl && %s::text[]")
        params.append(acl)
    if f is not None:
        for col, values in (("source", f.sources), ("document_id", f.document_ids), ("author", f.authors)):
            if values:
                clauses.append(f"{col} = ANY(%s)")
                params.append(values)
        if f.tags:
            clauses.append("tags && %s::text[]")
            params.append(f.tags)
        if f.created_after:
            clauses.append("created_at >= %s")
            params.append(f.created_after.timestamp())
        if f.created_before:
            clauses.append("created_at <= %s")
            params.append(f.created_before.timestamp())
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


class PgVectorStore(VectorStore):
    name = "pgvector"

    def __init__(self, dsn: str, table: str = "chunk_vectors"):
        self.dsn = dsn
        self.table = table
        self._pool = None

    async def _conn(self):
        try:
            import psycopg
            from pgvector.psycopg import register_vector_async
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pgvector backend needs: pip install '.[pgvector]'") from e
        conn = await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await register_vector_async(conn)
        return conn

    async def ensure(self, dim: int) -> None:
        async with await self._conn() as conn:
            await conn.execute(
                f"""CREATE TABLE IF NOT EXISTS {self.table} (
                    chunk_id text PRIMARY KEY, document_id text NOT NULL, source text, author text,
                    acl text[] NOT NULL, tags text[], created_at double precision,
                    payload jsonb NOT NULL, embedding vector({dim}) NOT NULL)"""
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} USING hnsw (embedding vector_cosine_ops)"
            )
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_acl ON {self.table} USING gin (acl)")
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_doc ON {self.table} (document_id)")

    async def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        async with await self._conn() as conn, conn.cursor() as cur:
            await cur.executemany(
                f"""INSERT INTO {self.table}
                    (chunk_id, document_id, source, author, acl, tags, created_at, payload, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (chunk_id) DO UPDATE SET payload = EXCLUDED.payload,
                    embedding = EXCLUDED.embedding, acl = EXCLUDED.acl, tags = EXCLUDED.tags""",
                [
                    (
                        c.id,
                        c.document_id,
                        c.source,
                        c.author,
                        c.acl,
                        c.tags,
                        c.created_at,
                        json.dumps(c.payload()),
                        np.asarray(v, dtype=np.float32),
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    async def delete_document(self, document_id: str) -> None:
        async with await self._conn() as conn:
            await conn.execute(f"DELETE FROM {self.table} WHERE document_id = %s", (document_id,))

    async def search(self, vector, k, acl, filt):
        where, params = build_where(acl, filt)
        vec = np.asarray(vector, dtype=np.float32)
        async with await self._conn() as conn:
            cur = await conn.execute(
                f"SELECT payload, 1 - (embedding <=> %s) AS score FROM {self.table} {where} "
                "ORDER BY embedding <=> %s LIMIT %s",
                [vec, *params, vec, k],
            )
            rows = await cur.fetchall()
        return [ScoredChunk(Chunk.from_payload(p), float(s), "dense") for p, s in rows]
