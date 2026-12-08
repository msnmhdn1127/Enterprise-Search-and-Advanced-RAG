"""Evaluation harness: IR metrics and the EnterpriseRAG-Bench loader on a tiny synthetic checkout."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.datasets.enterprise_rag_bench import Corpus, load_questions  # noqa: E402
from eval.metrics.ir import all_metrics, dedupe, mrr, ndcg_at_k, percentile, precision_at_k, recall_at_k  # noqa: E402


def test_ir_metrics():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b", "c"}
    assert recall_at_k(ranked, rel, 3) == pytest.approx(2 / 3)
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert mrr(["x", "a"], rel) == 0.5
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, rel, 3) == pytest.approx((1 + 1 / math.log2(4)) / ideal)
    assert ndcg_at_k(["a", "b", "c"], rel, 3) == pytest.approx(1.0)
    assert math.isnan(all_metrics(ranked, set())["mrr"])
    assert dedupe(["a", "a", "b", "a"]) == ["a", "b"]
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile(list(range(1, 101)), 99) == 99


@pytest.fixture
def bench(tmp_path):
    gd = tmp_path / "generated_data"
    docs = {
        "dsid_" + "a" * 32: (
            "slack/eng/one.json",
            {
                "channel": "eng-security",
                "messages": "KMS rotation broke MFA",
                "title_field_name": "channel",
                "content_field_names": ["messages"],
            },
        ),
        "dsid_" + "b" * 32: (
            "jira/sup/two.json",
            {
                "summary": "Latency spike",
                "description": "p99 doubled",
                "comments": ["checked GPUs", "rolled back"],
                "title_field_name": "summary",
                "content_field_names": ["description", "comments"],
            },
        ),
        "dsid_" + "c" * 32: (
            "gmail/x/three.json",
            {
                "subject": "Offsite",
                "body": "Lisbon in May",
                "title_field_name": "subject",
                "content_field_names": ["body"],
            },
        ),
    }
    index = {}
    for dsid, (rel, data) in docs.items():
        p = gd / "sources" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**data, "dataset_doc_uuid": dsid}))
        index[dsid] = rel
    (gd / "uuid_index.json").write_text(json.dumps(index))
    q = {
        "question_id": "qst_1",
        "question_type": "basic",
        "question": "What broke MFA?",
        "expected_doc_ids": ["dsid_" + "a" * 32],
        "gold_answer": "KMS rotation",
        "answer_facts": ["KMS rotation"],
    }
    (tmp_path / "questions.jsonl").write_text(json.dumps(q) + "\n")
    return tmp_path


def test_corpus_loader(bench):
    corpus = Corpus(bench)
    assert corpus.layout == "repo" and len(corpus) == 3
    doc = corpus.load("dsid_" + "b" * 32)
    assert doc.title == "Latency spike" and "rolled back" in doc.text and doc.source == "bench:jira"
    assert doc.metadata["dsid"] == "dsid_" + "b" * 32
    qs = load_questions(bench / "questions.jsonl")
    ids = corpus.sample_ids(qs, size=2)
    assert "dsid_" + "a" * 32 in ids and len(ids) == 2


async def test_benchmark_runner_end_to_end(bench, tmp_path):
    from eval.run_benchmark import main

    cfg = tmp_path / "kw.yaml"
    cfg.write_text("name: kw\nsettings:\n  retriever: keyword\n  embedding_provider: hash\n")
    out = tmp_path / "out"
    await main(["--bench-root", str(bench), "--configs", str(cfg), "--corpus-size", "0", "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())["results"][0]
    assert summary["recall@1"] == 1.0 and summary["mrr"] == 1.0
    assert "| kw |" in (out / "report.md").read_text()
