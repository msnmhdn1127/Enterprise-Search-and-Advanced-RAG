"""Claude integration with the SDK client faked: checks request shape, streaming, usage and refusal handling."""

from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.telemetry import start_trace
from app.generation import llm
from app.generation.answer import AnswerGenerator
from app.models.domain import Chunk, ScoredChunk
from app.retrieval import rewrite


class FakeStream:
    def __init__(self, parts, stop_reason="end_turn"):
        self.parts, self.stop_reason = parts, stop_reason

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    @property
    def text_stream(self):
        async def gen():
            for p in self.parts:
                yield p

        return gen()

    async def get_final_message(self):
        return SimpleNamespace(stop_reason=self.stop_reason, usage=SimpleNamespace(input_tokens=1200, output_tokens=80))


class FakeClient:
    def __init__(self, stream=None, parsed=None):
        self.calls = []
        outer = self

        class _BetaMessages:
            def stream(self, **kw):
                outer.calls.append(kw)
                return stream

        class _Messages:
            async def parse(self, **kw):
                outer.calls.append(kw)
                return SimpleNamespace(parsed_output=parsed, usage=SimpleNamespace(input_tokens=300, output_tokens=40))

        self.beta = SimpleNamespace(messages=_BetaMessages())
        self.messages = _Messages()


HITS = [
    ScoredChunk(
        Chunk(
            id="d:0",
            document_id="d",
            index=0,
            text="Expenses are due in 30 days.",
            title="Policy",
            source="upload",
            acl=["public"],
        ),
        1.0,
    )
]


@pytest.fixture
def settings():
    return Settings(llm_provider="anthropic", llm_model="claude-opus-5-5", llm_effort="medium")


async def test_answer_streams_with_sources_and_records_usage(monkeypatch, settings):
    fake = FakeClient(stream=FakeStream(["Expenses are due ", "in 30 days [1]."]))
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    trace = start_trace()
    out = "".join([t async for t in AnswerGenerator(settings).stream("When are expenses due?", HITS, [])])
    assert out == "Expenses are due in 30 days [1]."
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default" and call["betas"] == [llm.FALLBACK_BETA]
    assert '<source n="1"' in call["messages"][-1]["content"]
    assert (trace.input_tokens, trace.output_tokens) == (1200, 80)
    assert llm.cost_usd(settings, 1200, 80) == pytest.approx((1200 * 4 + 80 * 20) / 1e6)


async def test_refusal_raises(monkeypatch, settings):
    monkeypatch.setattr(llm, "get_client", lambda: FakeClient(stream=FakeStream([], stop_reason="refusal")))
    with pytest.raises(RuntimeError):
        _ = [t async for t in AnswerGenerator(settings).stream("q", HITS, [])]


async def test_claude_rewriter(monkeypatch, settings):
    parsed = rewrite._Rewrite(
        standalone_query="VPN token rotation period", alternative_queries=["WireGuard key expiry"]
    )
    fake = FakeClient(parsed=parsed)
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    rq = await rewrite.ClaudeRewriter(settings).rewrite("how often?", [{"role": "user", "content": "VPN tokens"}])
    assert rq.all_queries == ["VPN token rotation period", "WireGuard key expiry"]
    assert fake.calls[0]["output_format"] is rewrite._Rewrite


async def test_rewriter_failure_falls_back(monkeypatch, settings):
    def boom():
        raise RuntimeError("no credentials")

    monkeypatch.setattr(llm, "get_client", boom)
    rq = await rewrite.ClaudeRewriter(settings).rewrite("original question", [])
    assert rq.all_queries == ["original question"]
