"""Answer cache: exact match first, then semantic match on the query embedding.

Safety properties:

* **Access scope is part of the key.** Entries are partitioned by the caller's sorted ACL principals,
  so an answer built from restricted chunks is only ever served to callers with the same access.
* **Filters and pipeline config are part of the key**, so a filtered or differently configured search
  never reuses an unfiltered answer.
* **Corpus versioning.** Every ingest bumps a version counter; entries from older versions are ignored,
  so answers never outlive the documents they cite.
* Only first-turn questions are cached; follow-ups depend on conversation history.
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CacheEntry:
    query: str
    answer: str
    citations: list[dict]
    vector: list[float]
    created: float
    version: int


def normalize(q: str) -> str:
    return " ".join(q.lower().split()).rstrip("?.! ")


def partition_key(scope: str, filters: dict | None, config_fingerprint: str) -> str:
    raw = json.dumps({"scope": scope, "filters": filters or {}, "cfg": config_fingerprint}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class AnswerCache(ABC):
    def __init__(self, threshold: float, ttl: int, max_per_partition: int = 1000):
        self.threshold = threshold
        self.ttl = ttl
        self.max_per_partition = max_per_partition

    @abstractmethod
    async def version(self) -> int: ...

    @abstractmethod
    async def bump_version(self) -> int: ...

    @abstractmethod
    async def _entries(self, partition: str) -> list[CacheEntry]: ...

    @abstractmethod
    async def _put(self, partition: str, entry: CacheEntry) -> None: ...

    async def lookup(self, partition: str, query: str, vector: np.ndarray) -> tuple[CacheEntry, str] | None:
        now, ver = time.time(), await self.version()
        live = [e for e in await self._entries(partition) if e.version == ver and now - e.created < self.ttl]
        if not live:
            return None
        nq = normalize(query)
        for e in live:
            if normalize(e.query) == nq:
                return e, "exact"
        mat = np.asarray([e.vector for e in live], dtype=np.float32)
        sims = mat @ np.asarray(vector, dtype=np.float32)
        best = int(np.argmax(sims))
        if sims[best] >= self.threshold:
            return live[best], "semantic"
        return None

    async def store(self, partition: str, query: str, vector: np.ndarray, answer: str, citations: list[dict]):
        await self._put(
            partition,
            CacheEntry(
                query,
                answer,
                citations,
                np.asarray(vector).astype(float).tolist(),
                time.time(),
                await self.version(),
            ),
        )


class NullCache(AnswerCache):
    def __init__(self):
        super().__init__(1.0, 0)

    async def version(self):
        return 0

    async def bump_version(self):
        return 0

    async def _entries(self, partition):
        return []

    async def _put(self, partition, entry):
        return None

    async def lookup(self, partition, query, vector):
        return None


class MemoryCache(AnswerCache):
    def __init__(self, threshold: float, ttl: int):
        super().__init__(threshold, ttl)
        self._data: dict[str, list[CacheEntry]] = {}
        self._version = 0

    async def version(self):
        return self._version

    async def bump_version(self):
        self._version += 1
        return self._version

    async def _entries(self, partition):
        return self._data.get(partition, [])

    async def _put(self, partition, entry):
        lst = self._data.setdefault(partition, [])
        lst.append(entry)
        del lst[: -self.max_per_partition]


class RedisCache(AnswerCache):
    """Entries per partition in a capped Redis list; similarity is computed client-side over that
    partition only (partitions are small because they are per access scope and filter set)."""

    VERSION_KEY = "rag:cache:version"

    def __init__(self, url: str, threshold: float, ttl: int):
        super().__init__(threshold, ttl)
        import redis.asyncio as redis

        self.r = redis.from_url(url, decode_responses=True)

    async def version(self):
        v = await self.r.get(self.VERSION_KEY)
        return int(v or 0)

    async def bump_version(self):
        return int(await self.r.incr(self.VERSION_KEY))

    async def _entries(self, partition):
        raw = await self.r.lrange(f"rag:cache:{partition}", 0, -1)
        return [CacheEntry(**json.loads(x)) for x in raw]

    async def _put(self, partition, entry):
        key = f"rag:cache:{partition}"
        payload: dict[str, Any] = entry.__dict__
        async with self.r.pipeline(transaction=True) as p:
            p.lpush(key, json.dumps(payload))
            p.ltrim(key, 0, self.max_per_partition - 1)
            p.expire(key, self.ttl)
            await p.execute()

    async def close(self):
        await self.r.aclose()


def build_cache(settings) -> AnswerCache:
    if settings.cache_backend == "redis":
        return RedisCache(settings.redis_url, settings.semantic_cache_threshold, settings.cache_ttl_seconds)
    if settings.cache_backend == "memory":
        return MemoryCache(settings.semantic_cache_threshold, settings.cache_ttl_seconds)
    return NullCache()
