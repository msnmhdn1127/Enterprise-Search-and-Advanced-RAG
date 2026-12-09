"""Benchmark retrieval architectures on EnterpriseRAG-Bench.

Example (dev slice, retrieval metrics only, no API calls):

    python -m eval.run_benchmark --bench-root ~/EnterpriseRAG-Bench \
        --configs eval/configs/bm25.yaml eval/configs/dense.yaml eval/configs/hybrid.yaml \
        --corpus-size 5000 --types basic,semantic

Add ``--generate`` for Claude answers, latency and cost, and ``--judge`` (plus ``--ragas`` / ``--deepeval``)
for answer quality. Each config is a YAML file of ``Settings`` overrides; configs that share chunker,
embedding model and stores share one index, so a matrix of retrieval variants is indexed only once.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import Settings  # noqa: E402
from app.core.container import Container  # noqa: E402
from app.core.telemetry import start_trace  # noqa: E402
from app.generation.answer import AnswerGenerator  # noqa: E402
from app.generation.llm import cost_usd  # noqa: E402
from app.retrieval.rerank import build_reranker  # noqa: E402
from app.retrieval.rewrite import build_rewriter  # noqa: E402
from app.retrieval.search import SearchService  # noqa: E402
from eval.datasets.enterprise_rag_bench import Corpus, Question, load_questions  # noqa: E402
from eval.metrics.ir import all_metrics, dedupe, mean, percentile  # noqa: E402

log = logging.getLogger("benchmark")
INDEX_KEYS = (
    "chunker",
    "chunk_size",
    "chunk_overlap",
    "embedding_provider",
    "embedding_model",
    "vector_backend",
    "keyword_backend",
)
RANK_DEPTH = 50  # chunks retrieved for ranking metrics


@dataclass
class QuestionResult:
    question_id: str
    question_type: str
    expected: list[str]
    ranked: list[str]
    metrics: dict[str, float]
    retrieval_ms: float
    stages_ms: dict[str, float]
    total_ms: float | None = None
    answer: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    judge: dict[str, float] = field(default_factory=dict)


def load_config(path: Path) -> tuple[str, dict]:
    raw = yaml.safe_load(path.read_text()) or {}
    return raw.pop("name", path.stem), raw.get("settings", raw)


async def build_index(base: Settings, corpus: Corpus, ids: list[str], workdir: Path, concurrency: int) -> Container:
    s = base.model_copy(update={"database_url": f"sqlite+aiosqlite:///{workdir}/meta.db", "cache_backend": "none"})
    c = Container.build(s)
    await c.start()
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(doc):
        nonlocal done
        async with sem:
            await c.pipeline.ingest(doc)
        done += 1
        if done % 500 == 0:
            log.info("  indexed %d/%d docs (%.0f s)", done, len(ids), time.perf_counter() - t0)

    batch = []
    for doc in corpus.iter_docs(ids):
        batch.append(asyncio.create_task(one(doc)))
        if len(batch) >= 256:
            await asyncio.gather(*batch)
            batch = []
    await asyncio.gather(*batch)
    log.info("  index ready: %d docs in %.0f s", done, time.perf_counter() - t0)
    return c


async def run_config(name: str, s: Settings, c: Container, questions: list[Question], args) -> list[QuestionResult]:
    search = SearchService(s, c.embedder, c.vectors, c.keywords, build_rewriter(s), build_reranker(s))
    gen = AnswerGenerator(s) if args.generate else None
    # warm up model loads and connections so they do not count toward latency
    await search.search("warm up", ["public"], top_k=RANK_DEPTH)
    out: list[QuestionResult] = []
    for i, q in enumerate(questions, 1):
        trace = start_trace()
        t0 = time.perf_counter()
        r = await search.search(q.question, ["public"], top_k=max(RANK_DEPTH, s.top_k), rewrite=True)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        ranked = dedupe(h.chunk.metadata.get("dsid", h.chunk.document_id) for h in r.hits)
        res = QuestionResult(
            q.question_id,
            q.question_type,
            q.expected_doc_ids,
            ranked[:20],
            all_metrics(ranked, set(q.expected_doc_ids)),
            retrieval_ms,
            {},
        )
        if gen is not None:
            hits = r.hits[: s.top_k]
            try:
                res.answer = "".join([t async for t in gen.stream(q.question, hits, [])])
            except Exception as e:
                log.warning("generation failed for %s: %s", q.question_id, e)
                res.answer = ""
            res.total_ms = (time.perf_counter() - t0) * 1000
            res.input_tokens, res.output_tokens = trace.input_tokens, trace.output_tokens
            res.cost_usd = cost_usd(s, trace.input_tokens, trace.output_tokens)
            res.ranked = dedupe(h.chunk.metadata.get("dsid", h.chunk.document_id) for h in hits)
            res._contexts = [h.chunk.text for h in hits]  # type: ignore[attr-defined]
        res.stages_ms = {k: round(v, 2) for k, v in trace.stages.items()}
        out.append(res)
        if i % 50 == 0:
            log.info("  %s: %d/%d questions", name, i, len(questions))
    return out


async def judge_results(results: list[QuestionResult], questions: dict[str, Question], args) -> dict[str, float]:
    from eval.metrics.judges import ClaudeJudge, run_deepeval, run_ragas

    extra: dict[str, float] = {}
    judged = [r for r in results if r.answer is not None]
    if args.judge:
        judge = ClaudeJudge(model=args.judge_model)
        scores = await asyncio.gather(
            *[
                judge.score(
                    questions[r.question_id].question,
                    r.answer or "",
                    questions[r.question_id].gold_answer,
                    questions[r.question_id].answer_facts,
                    getattr(r, "_contexts", []),
                )
                for r in judged
            ]
        )
        for r, sc in zip(judged, scores, strict=True):
            if sc is not None:
                r.judge = {
                    "correctness": sc.correctness,
                    "completeness": sc.completeness,
                    "faithfulness": sc.faithfulness,
                    "answer_relevance": sc.answer_relevance,
                }
                extra["judge_cost_usd"] = (
                    extra.get("judge_cost_usd", 0.0)
                    + (sc.input_tokens * args.judge_input_price + sc.output_tokens * args.judge_output_price) / 1e6
                )
    rows = [
        {
            "question": questions[r.question_id].question,
            "answer": r.answer or "",
            "contexts": getattr(r, "_contexts", []),
            "gold_answer": questions[r.question_id].gold_answer,
        }
        for r in judged[: args.framework_sample]
    ]
    if args.ragas and rows:
        extra.update(await asyncio.to_thread(run_ragas, rows, args.judge_model))
    if args.deepeval and rows:
        extra.update(await run_deepeval(rows, args.judge_model))
    return extra


def summarize(name: str, s: Settings, results: list[QuestionResult], extra: dict) -> dict:
    keys = results[0].metrics.keys() if results else []
    with_gold = [r for r in results if r.expected]
    summary: dict = {"config": name, "questions": len(results), "questions_with_gold_docs": len(with_gold)}
    summary.update({k: mean(r.metrics[k] for r in with_gold) for k in keys})
    lat = [r.retrieval_ms for r in results]
    summary.update(
        {
            "retrieval_p50_ms": percentile(lat, 50),
            "retrieval_p95_ms": percentile(lat, 95),
            "retrieval_p99_ms": percentile(lat, 99),
        }
    )
    totals = [r.total_ms for r in results if r.total_ms is not None]
    if totals:
        summary.update(
            {
                "e2e_p50_ms": percentile(totals, 50),
                "e2e_p95_ms": percentile(totals, 95),
                "e2e_p99_ms": percentile(totals, 99),
                "cost_per_query_usd": mean(r.cost_usd for r in results),
                "input_tokens_per_query": mean(r.input_tokens for r in results),
                "output_tokens_per_query": mean(r.output_tokens for r in results),
            }
        )
    judged = [r for r in results if r.judge]
    for k in ("correctness", "completeness", "faithfulness", "answer_relevance"):
        if judged:
            summary[k] = mean(r.judge[k] for r in judged)
    if judged:  # the leaderboard score: completeness if correct, else 0
        summary["leaderboard_score"] = mean(
            (r.judge["completeness"] if not math.isnan(r.judge["completeness"]) else 1.0) * r.judge["correctness"]
            for r in judged
        )
    summary.update(extra)
    by_type: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in with_gold:
        by_type[r.question_type].append(r)
    summary["by_type"] = {
        t: {
            "n": len(rs),
            "recall@10": mean(r.metrics["recall@10"] for r in rs),
            "mrr": mean(r.metrics["mrr"] for r in rs),
        }
        for t, rs in sorted(by_type.items())
    }
    summary["settings"] = {
        k: getattr(s, k)
        for k in (
            *INDEX_KEYS,
            "retriever",
            "fusion",
            "reranker",
            "query_rewriter",
            "top_k",
            "candidate_k",
            "llm_provider",
            "llm_model",
        )
    }
    return summary


def fmt(v, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.3f}" if not pct else f"{v:.1f}"


def write_report(out: Path, summaries: list[dict], meta: dict) -> None:
    lines = [
        f"# EnterpriseRAG-Bench results ({meta['date']})",
        "",
        f"Corpus: {meta['docs']} documents ({meta['corpus_note']}). Questions: {meta['questions']} "
        f"({meta['types']}). Ranking metrics are document-level over questions with gold documents.",
        "",
        "| Config | Recall@5 | Recall@10 | Precision@5 | MRR | NDCG@10 | Retrieval P95 ms | P99 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['config']} | {fmt(s['recall@5'])} | {fmt(s['recall@10'])} | {fmt(s['precision@5'])} | "
            f"{fmt(s['mrr'])} | {fmt(s['ndcg@10'])} | {fmt(s['retrieval_p95_ms'], True)} | "
            f"{fmt(s['retrieval_p99_ms'], True)} |"
        )
    if any("e2e_p95_ms" in s for s in summaries):
        lines += [
            "",
            "| Config | Correctness | Completeness | Leaderboard score | Faithfulness | Answer relevance | "
            "E2E P95 ms | E2E P99 ms | Cost / query USD |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for s in summaries:
            lines.append(
                f"| {s['config']} | {fmt(s.get('correctness'))} | {fmt(s.get('completeness'))} | "
                f"{fmt(s.get('leaderboard_score'))} | {fmt(s.get('faithfulness'))} | "
                f"{fmt(s.get('answer_relevance'))} | {fmt(s.get('e2e_p95_ms'), True)} | "
                f"{fmt(s.get('e2e_p99_ms'), True)} | {s.get('cost_per_query_usd', 0):.5f} |"
            )
    types = sorted({t for s in summaries for t in s["by_type"]})
    lines += [
        "",
        "Recall@10 by question type:",
        "",
        "| Config | " + " | ".join(types) + " |",
        "| --- |" + " --- |" * len(types),
    ]
    for s in summaries:
        lines.append(
            f"| {s['config']} | " + " | ".join(fmt(s["by_type"].get(t, {}).get("recall@10")) for t in types) + " |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")


async def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench-root", required=True, help="EnterpriseRAG-Bench checkout or unzipped release")
    p.add_argument("--configs", nargs="+", required=True, type=Path)
    p.add_argument("--questions-file", type=Path, help="defaults to <bench-root>/questions.jsonl")
    p.add_argument("--types", help="comma-separated question types (default: all)")
    p.add_argument("--limit", type=int, help="first N questions")
    p.add_argument("--corpus-size", type=int, default=5000, help="gold docs + distractors; 0 = full corpus")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--generate", action="store_true", help="generate answers (needs Claude credentials)")
    p.add_argument("--judge", action="store_true", help="score answers with the built-in Claude judge")
    p.add_argument("--ragas", action="store_true")
    p.add_argument("--deepeval", action="store_true")
    p.add_argument("--framework-sample", type=int, default=50, help="answers scored by RAGAS/DeepEval")
    p.add_argument("--judge-model", default="claude-opus-5-5")
    p.add_argument("--judge-input-price", type=float, default=4.0, help="USD per million input tokens")
    p.add_argument("--judge-output-price", type=float, default=20.0)
    p.add_argument("--index-concurrency", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("eval/results") / datetime.now(UTC).strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("httpx", "httpx2", "elastic_transport", "app.ingestion.pipeline"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root = Path(args.bench_root).expanduser()
    questions = load_questions(
        args.questions_file or root / "questions.jsonl", args.types.split(",") if args.types else None, args.limit
    )
    qmap = {q.question_id: q for q in questions}
    corpus = Corpus(root)
    ids = corpus.sample_ids(questions, args.corpus_size or None, args.seed)
    log.info("%d questions, %d of %d documents", len(questions), len(ids), len(corpus))
    args.out.mkdir(parents=True, exist_ok=True)

    configs = [load_config(c) for c in args.configs]
    groups: dict[tuple, list[tuple[str, Settings]]] = defaultdict(list)
    for name, overrides in configs:
        s = Settings(**overrides)
        groups[tuple(getattr(s, k) for k in INDEX_KEYS)].append((name, s))

    summaries = []
    for key, members in groups.items():
        log.info("indexing for %s", dict(zip(INDEX_KEYS, key, strict=True)))
        with tempfile.TemporaryDirectory() as tmp:
            base = members[0][1].model_copy(
                update={
                    "qdrant_collection": f"bench_{abs(hash(key)) % 10**8}",
                    "elasticsearch_index": f"bench_{abs(hash(key)) % 10**8}",
                }
            )
            c = await build_index(base, corpus, ids, Path(tmp), args.index_concurrency)
            try:
                for name, s in members:
                    log.info("running %s", name)
                    results = await run_config(name, s, c, questions, args)
                    extra = (
                        await judge_results(results, qmap, args) if (args.judge or args.ragas or args.deepeval) else {}
                    )
                    summary = summarize(name, s, results, extra)
                    summaries.append(summary)
                    with open(args.out / f"{name}.questions.jsonl", "w") as f:
                        for r in results:
                            d = asdict(r)
                            f.write(json.dumps(d) + "\n")
                    if args.generate:  # EnterpriseRAG-Bench submission format
                        with open(args.out / f"{name}.answers.jsonl", "w") as f:
                            for r in results:
                                f.write(
                                    json.dumps(
                                        {
                                            "question_id": r.question_id,
                                            "answer": r.answer,
                                            "document_ids": r.ranked[:10],
                                        }
                                    )
                                    + "\n"
                                )
                    log.info(
                        "%s: recall@10=%.3f mrr=%.3f ndcg@10=%.3f p95=%.0fms",
                        name,
                        summary["recall@10"],
                        summary["mrr"],
                        summary["ndcg@10"],
                        summary["retrieval_p95_ms"],
                    )
            finally:
                await c.stop()

    meta = {
        "date": datetime.now(UTC).date().isoformat(),
        "docs": len(ids),
        "questions": len(questions),
        "types": args.types or "all types",
        "corpus_note": "full corpus"
        if not args.corpus_size
        else f"gold documents plus random distractors, seed {args.seed}",
    }
    (args.out / "summary.json").write_text(json.dumps({"meta": meta, "results": summaries}, indent=2, default=str))
    write_report(args.out, summaries, meta)
    log.info("wrote %s", args.out / "report.md")


if __name__ == "__main__":
    asyncio.run(main())
