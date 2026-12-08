"""Tracing and per-stage timing.

``stage("retrieve.dense")`` times a block, records the duration in a per-request ``Trace`` (returned
to API callers and to the evaluator, which computes P95/P99 from it) and, when OpenTelemetry is
enabled, opens a span of the same name so traces show up in any OTLP backend.
"""

from __future__ import annotations

import contextvars
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings

log = logging.getLogger(__name__)

_tracer: Any = None


@dataclass
class Trace:
    stages: dict[str, float] = field(default_factory=dict)  # milliseconds
    attributes: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0

    def add_tokens(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("rag_trace", default=None)


def start_trace() -> Trace:
    trace = Trace()
    _current.set(trace)
    return trace


def current_trace() -> Trace | None:
    return _current.get()


@contextmanager
def stage(name: str, **attributes: Any) -> Iterator[None]:
    trace = _current.get()
    span_cm = _tracer.start_as_current_span(name, attributes=attributes) if _tracer else None
    span = span_cm.__enter__() if span_cm else None
    t0 = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - t0) * 1000
        if trace is not None:
            trace.stages[name] = trace.stages.get(name, 0.0) + ms
        if span_cm is not None:
            span.set_attribute("duration_ms", ms)
            span_cm.__exit__(None, None, None)


def setup_telemetry(settings: Settings, app: Any | None = None) -> None:
    """Enable OpenTelemetry export if configured and installed. Safe to call when it is not."""
    global _tracer
    if not settings.otel_enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("otel_enabled is set but opentelemetry is not installed; pip install '.[observability]'")
        return
    provider = TracerProvider(resource=Resource.create({"service.name": "enterprise-rag-platform"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint)))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("rag")
    if app is not None:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app)
        except ImportError:
            pass
    log.info("OpenTelemetry tracing enabled, exporting to %s", settings.otel_endpoint)
