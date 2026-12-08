"""Embedding providers.

* ``sentence-transformers``: real models (bge, e5, MiniLM, ...). Install with ``pip install '.[ml]'``.
* ``hash``: a deterministic feature-hashing embedder with no model download. It captures lexical
  overlap only; it exists so tests and the no-dependency quick start work offline. Never use it for
  benchmark numbers.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from app.core.config import Settings

_TOKEN = re.compile(r"[A-Za-z0-9]+")

# Models that expect instruction prefixes for asymmetric retrieval.
_QUERY_PREFIX = {
    "e5": ("query: ", "passage: "),
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
}


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def _encode(self, texts: list[str]) -> np.ndarray: ...

    def query_prefix(self) -> tuple[str, str]:
        return "", ""

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        _, p = self.query_prefix()
        return await asyncio.to_thread(self._encode, [p + t for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        q, _ = self.query_prefix()
        return (await asyncio.to_thread(self._encode, [q + text]))[0]


class HashEmbedder(Embedder):
    def __init__(self, dim: int = 384):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = [w.lower() for w in _TOKEN.findall(t)]
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:], strict=False)]
            for f in feats:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("sentence-transformers is not installed: pip install '.[ml]'") from e
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.batch_size = batch_size

    def query_prefix(self) -> tuple[str, str]:
        low = self.name.lower()
        for key, prefixes in _QUERY_PREFIX.items():
            if key in low:
                return prefixes
        return "", ""

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


@lru_cache(maxsize=4)
def _load(provider: str, model: str, batch_size: int, device: str | None) -> Embedder:
    if provider == "hash":
        return HashEmbedder()
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model, batch_size, device)
    raise ValueError(f"unknown embedding provider {provider!r}")


def build_embedder(settings: Settings) -> Embedder:
    return _load(
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_batch_size,
        settings.embedding_device,
    )
