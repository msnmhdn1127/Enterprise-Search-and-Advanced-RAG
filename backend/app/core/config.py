"""Application settings, loaded from environment variables (prefix ``RAG_``) or a .env file.

Every retrieval component is selected here by name, so a benchmark run is just a different
settings object rather than different code.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # --- service ---
    app_name: str = "Enterprise Knowledge Intelligence Platform"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    cors_origins: list[str] = ["http://localhost:4200"]

    # --- security ---
    jwt_secret: str = Field(default="change-me-in-production-please-32b", min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_ttl_minutes: int = 60 * 8
    allow_self_registration: bool = True

    # --- metadata database ---
    database_url: str = "sqlite+aiosqlite:///./data/rag.db"

    # --- backends ("memory" backends need no external services; used for tests and quick starts) ---
    vector_backend: Literal["memory", "qdrant", "pgvector"] = "memory"
    keyword_backend: Literal["memory", "elasticsearch"] = "memory"
    cache_backend: Literal["none", "memory", "redis"] = "memory"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "chunks"
    pgvector_dsn: str = "postgresql://rag:rag@localhost:5432/rag"
    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index: str = "chunks"
    redis_url: str = "redis://localhost:6379/0"

    # --- connectors ---
    connectors_file: str | None = "connectors.yaml"

    # --- ingestion ---
    chunker: Literal["fixed", "recursive", "sentence", "semantic", "markdown"] = "recursive"
    chunk_size: int = 512  # characters for fixed/recursive, target size for others
    chunk_overlap: int = 64
    max_upload_mb: int = 50

    # --- embeddings ---
    embedding_provider: Literal["sentence-transformers", "hash"] = "hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_device: str | None = None

    # --- retrieval ---
    retriever: Literal["dense", "keyword", "hybrid"] = "hybrid"
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60
    hybrid_dense_weight: float = 0.5
    candidate_k: int = 40  # per-engine candidates before fusion
    top_k: int = 8  # chunks passed to generation

    reranker: Literal["none", "cross-encoder", "lexical"] = "none"
    reranker_model: str = "BAAI/bge-reranker-base"
    query_rewriter: Literal["none", "claude", "heuristic"] = "none"

    # --- LLM ---
    llm_provider: Literal["anthropic", "extractive"] = "extractive"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = 4096
    llm_use_fallbacks: bool = True
    rewriter_model: str = "claude-opus-5-5"
    rewriter_effort: Literal["low", "medium", "high"] = "low"
    # list prices in USD per million tokens, used for cost-per-query reporting
    llm_input_price_per_mtok: float = 4.0
    llm_output_price_per_mtok: float = 20.0

    # --- conversation & cache ---
    history_turns: int = 6
    semantic_cache_threshold: float = 0.95
    cache_ttl_seconds: int = 60 * 60 * 24

    # --- observability ---
    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4317"
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
