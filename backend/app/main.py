from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, connectors, documents, search
from app.core.config import Settings, get_settings
from app.core.container import Container
from app.core.logging import configure_logging
from app.core.telemetry import setup_telemetry


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = Container.build(settings)
        await container.start()
        app.state.container = container
        try:
            yield
        finally:
            await container.stop()

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for r in (auth.router, documents.router, search.router, connectors.router):
        app.include_router(r, prefix="/api")

    @app.get("/health", tags=["health"])
    async def health():
        s = settings
        return {
            "status": "ok",
            "vector_backend": s.vector_backend,
            "keyword_backend": s.keyword_backend,
            "embedding": s.embedding_model if s.embedding_provider != "hash" else "hash",
            "retriever": s.retriever,
            "reranker": s.reranker,
            "llm": s.llm_provider,
        }

    setup_telemetry(settings, app)
    return app


app = create_app()
