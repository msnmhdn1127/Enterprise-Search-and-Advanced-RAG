"""In-process stores. Exact search, no external services; for tests, demos and small corpora."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from app.models.domain import Chunk, ScoredChunk, payload_matches
from app.stores.base import KeywordStore, VectorStore

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it of on or that the this to was were what when "
    "where which who why will with do does did can you your we our".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class MemoryVectorStore(VectorStore):
    name = "memory"

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vecs: dict[str, np.ndarray] = {}

    async def ensure(self, dim: int) -> None:
        return None

    async def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        for c, v in zip(chunks, vectors, strict=True):
            self._chunks[c.id] = c
            self._vecs[c.id] = np.asarray(v, dtype=np.float32)

    async def delete_document(self, document_id: str) -> None:
        for cid in [cid for cid, c in self._chunks.items() if c.document_id == document_id]:
            self._chunks.pop(cid)
            self._vecs.pop(cid)

    async def search(self, vector, k, acl, filt):
        ids = [cid for cid, c in self._chunks.items() if payload_matches(c.payload(), acl, filt)]
        if not ids:
            return []
        mat = np.stack([self._vecs[i] for i in ids])
        scores = mat @ np.asarray(vector, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [ScoredChunk(self._chunks[ids[i]], float(scores[i]), "dense") for i in order]


class MemoryKeywordStore(KeywordStore):
    """Okapi BM25 (k1=1.2, b=0.75), with title terms boosted like a multi-field index."""

    name = "memory-bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._chunks: dict[str, Chunk] = {}
        self._tf: dict[str, Counter] = {}
        self._len: dict[str, int] = {}
        self._df: Counter = Counter()
        self._postings: dict[str, set[str]] = defaultdict(set)

    async def ensure(self) -> None:
        return None

    def _remove(self, cid: str) -> None:
        tf = self._tf.pop(cid, None)
        if tf is None:
            return
        for term in tf:
            self._df[term] -= 1
            self._postings[term].discard(cid)
        self._chunks.pop(cid, None)
        self._len.pop(cid, None)

    async def index(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            self._remove(c.id)
            toks = tokenize(c.text) + tokenize(c.title) * 2
            tf = Counter(toks)
            self._chunks[c.id] = c
            self._tf[c.id] = tf
            self._len[c.id] = len(toks)
            for term in tf:
                self._df[term] += 1
                self._postings[term].add(c.id)

    async def delete_document(self, document_id: str) -> None:
        for cid in [cid for cid, c in self._chunks.items() if c.document_id == document_id]:
            self._remove(cid)

    async def search(self, query, k, acl, filt):
        terms = tokenize(query)
        n = len(self._chunks)
        if not terms or n == 0:
            return []
        avgdl = sum(self._len.values()) / n
        scores: dict[str, float] = defaultdict(float)
        for term in set(terms):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for cid in self._postings[term]:
                tf = self._tf[cid][term]
                denom = tf + self.k1 * (1 - self.b + self.b * self._len[cid] / avgdl)
                scores[cid] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        out = []
        for cid, s in ranked:
            c = self._chunks[cid]
            if payload_matches(c.payload(), acl, filt):
                out.append(ScoredChunk(c, s, "keyword"))
                if len(out) >= k:
                    break
        return out
