"""Thin wrapper over the Anthropic SDK: shared async client, token accounting, cost."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

import anthropic

from app.core.config import Settings
from app.core.telemetry import current_trace

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache(maxsize=1)
def get_client() -> anthropic.AsyncAnthropic:
    # Credentials resolve from ANTHROPIC_API_KEY (or an `ant auth login` profile).
    return anthropic.AsyncAnthropic()


def record_usage(usage: Any) -> None:
    trace = current_trace()
    if trace is not None and usage is not None:
        trace.add_tokens(getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0)


def cost_usd(settings: Settings, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * settings.llm_input_price_per_mtok + output_tokens * settings.llm_output_price_per_mtok
    ) / 1_000_000


async def stream_text(
    settings: Settings, system: str, messages: list[dict], max_tokens: int | None = None
) -> AsyncIterator[str]:
    """Stream answer text from Claude. Raises RuntimeError when the request is refused."""
    client = get_client()
    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "max_tokens": max_tokens or settings.llm_max_tokens,
        "system": system,
        "messages": messages,
        "output_config": {"effort": settings.llm_effort},
    }
    if settings.llm_use_fallbacks:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    async with client.beta.messages.stream(**kwargs) as stream:
        async for text in stream.text_stream:
            yield text
        final = await stream.get_final_message()
    record_usage(final.usage)
    if final.stop_reason == "refusal":
        raise RuntimeError("the model declined to answer this request")
    if final.stop_reason == "max_tokens":
        log.warning("answer truncated at max_tokens=%s", kwargs["max_tokens"])
