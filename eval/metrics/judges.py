"""Answer-quality judges.

* ``ClaudeJudge`` (built in): one structured Claude call per answer that scores
  - correctness: does the answer agree with the gold answer (EnterpriseRAG-Bench's binary correctness),
  - completeness: share of the gold ``answer_facts`` the answer states (the benchmark's completeness),
  - faithfulness: share of the answer's claims supported by the retrieved context,
  - answer relevance: how directly the answer addresses the question (1-5, scaled to 0-1).
* ``run_ragas``: RAGAS Faithfulness and LLMContextRecall, with Claude as the judge LLM.
* ``run_deepeval``: DeepEval FaithfulnessMetric and AnswerRelevancyMetric, with Claude as the judge LLM.

RAGAS and DeepEval are optional (``pip install -e 'backend[eval]' langchain-anthropic``).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class _Verdict(BaseModel):
    correct: bool = Field(description="True if the answer agrees with the gold answer on the main point")
    supported_fact_indices: list[int] = Field(description="Indices of gold facts that the answer states")
    answer_claims: int = Field(description="Number of distinct factual claims in the answer")
    claims_supported_by_context: int = Field(description="How many of those claims the context supports")
    relevance: int = Field(ge=1, le=5, description="1 = off-topic, 5 = directly and fully addresses the question")


JUDGE_SYSTEM = """You grade answers produced by a company-internal question answering system.
Judge strictly and only by the material given. Do not use outside knowledge.

- correct: true when the answer's main conclusion agrees with the gold answer. Extra correct detail is fine. \
An answer that says the information is unavailable is correct only if the gold answer also says so.
- supported_fact_indices: the 0-based indices of the gold facts that the answer explicitly states.
- answer_claims: count the distinct factual claims in the answer (ignore citation markers and hedging).
- claims_supported_by_context: how many of those claims are directly supported by the retrieved context.
- relevance: how directly the answer addresses the question asked, from 1 to 5."""


@dataclass
class JudgeScores:
    correctness: float
    completeness: float
    faithfulness: float
    answer_relevance: float
    input_tokens: int = 0
    output_tokens: int = 0


class ClaudeJudge:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", concurrency: int = 8):
        self.model = model
        self.effort = effort
        self.sem = asyncio.Semaphore(concurrency)

    async def score(
        self, question: str, answer: str, gold_answer: str, facts: list[str], contexts: list[str]
    ) -> JudgeScores | None:
        from app.generation.llm import get_client

        facts_txt = "\n".join(f"{i}. {f}" for i, f in enumerate(facts)) or "(none)"
        ctx = "\n\n".join(f"[{i + 1}] {c[:2000]}" for i, c in enumerate(contexts[:10])) or "(none)"
        prompt = (
            f"<question>\n{question}\n</question>\n<gold_answer>\n{gold_answer}\n</gold_answer>\n"
            f"<gold_facts>\n{facts_txt}\n</gold_facts>\n<retrieved_context>\n{ctx}\n</retrieved_context>\n"
            f"<answer>\n{answer}\n</answer>"
        )
        async with self.sem:
            try:
                resp = await get_client().messages.parse(
                    model=self.model,
                    max_tokens=2048,
                    system=JUDGE_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                    output_format=_Verdict,
                    output_config={"effort": self.effort},
                )
            except Exception as e:
                log.warning("judge call failed: %s", e)
                return None
        v = resp.parsed_output
        if v is None:
            return None
        n_facts = len(facts)
        return JudgeScores(
            correctness=1.0 if v.correct else 0.0,
            completeness=(len({i for i in v.supported_fact_indices if 0 <= i < n_facts}) / n_facts)
            if n_facts
            else float("nan"),
            faithfulness=(min(v.claims_supported_by_context, v.answer_claims) / v.answer_claims)
            if v.answer_claims
            else 1.0,
            answer_relevance=(v.relevance - 1) / 4,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )


def run_ragas(rows: list[dict], model: str) -> dict[str, float]:
    """rows: dicts with question, answer, contexts, gold_answer. Returns mean scores by metric name."""
    from langchain_anthropic import ChatAnthropic
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall

    ds = EvaluationDataset.from_list(
        [
            {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"] or [""],
                "reference": r["gold_answer"],
            }
            for r in rows
        ]
    )
    llm = LangchainLLMWrapper(ChatAnthropic(model=model, max_tokens=4096))
    result = evaluate(ds, metrics=[Faithfulness(), LLMContextRecall()], llm=llm, show_progress=False)
    df = result.to_pandas()
    return {f"ragas_{c}": float(df[c].mean()) for c in ("faithfulness", "context_recall") if c in df}


async def run_deepeval(rows: list[dict], model: str) -> dict[str, float]:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.models import AnthropicModel
    from deepeval.test_case import LLMTestCase

    judge = AnthropicModel(model=model)
    scores: dict[str, list[float]] = {"deepeval_faithfulness": [], "deepeval_answer_relevancy": []}
    for r in rows:
        case = LLMTestCase(input=r["question"], actual_output=r["answer"], retrieval_context=r["contexts"] or [""])
        for name, metric in (
            ("deepeval_faithfulness", FaithfulnessMetric(model=judge, include_reason=False)),
            ("deepeval_answer_relevancy", AnswerRelevancyMetric(model=judge, include_reason=False)),
        ):
            try:
                scores[name].append(float(await metric.a_measure(case, _show_indicator=False)))
            except Exception as e:  # pragma: no cover
                log.warning("deepeval %s failed: %s", name, e)
    return {k: sum(v) / len(v) for k, v in scores.items() if v}
