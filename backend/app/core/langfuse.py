"""Optional Langfuse export of each answered question (input, output, retrieved chunks, tokens, cost).

Uses only the low-level ``trace`` / ``generation`` calls, and never lets an observability failure
affect a user request.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from app.core.config import Settings

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _client(host: str, public_key: str, secret_key: str):
    try:
        from langfuse import Langfuse
    except ImportError:
        log.warning("langfuse_enabled is set but langfuse is not installed; pip install '.[observability]'")
        return None
    return Langfuse(host=host, public_key=public_key, secret_key=secret_key)


def export_turn(
    settings: Settings,
    *,
    user_id: str,
    conversation_id: str,
    question: str,
    answer: str,
    sources: list[dict],
    stages: dict[str, float],
    input_tokens: int,
    output_tokens: int,
    cost: float,
    cached: str | None,
) -> None:
    if not (settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key):
        return
    try:
        lf = _client(settings.langfuse_host, settings.langfuse_public_key, settings.langfuse_secret_key)
        if lf is None:
            return
        meta: dict[str, Any] = {"stages_ms": stages, "cached": cached, "cost_usd": cost}
        trace = lf.trace(
            name="rag.chat",
            user_id=user_id,
            session_id=conversation_id,
            input=question,
            output=answer,
            metadata=meta,
        )
        trace.span(name="retrieval", output=[{k: s[k] for k in ("n", "chunk_id", "title", "score")} for s in sources])
        if input_tokens or output_tokens:
            trace.generation(
                name="answer",
                model=settings.llm_model,
                input=question,
                output=answer,
                usage={"input": input_tokens, "output": output_tokens, "unit": "TOKENS"},
            )
    except Exception as e:  # pragma: no cover
        log.warning("langfuse export failed: %s", e)
