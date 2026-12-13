# Acme handbook golden set

A small, hand-written evaluation set for the benchmark harness (`eval/run_benchmark.py`), in the harness's `.txt`
dataset layout, so it doubles as an example of evaluating on your own documents.

- `docs/handbook/dsid_<32 hex>_<name>.txt`: one file per section of the (fictional) Acme Robotics employee
  handbook, 8 in all. The first line is the title. The `dsid_...` id is what retrieval metrics compare against.
- `questions.jsonl`: 12 questions, one JSON object per line:

```json
{"question_id": "acme-03", "question_type": "basic", "question": "How do stock options vest?",
 "expected_doc_ids": ["dsid_..."], "gold_answer": "Over 4 years with a 1-year cliff.",
 "answer_facts": ["vest over 4 years", "1-year cliff"]}
```

Run it:

```bash
make bench-acme       # offline: hash embeddings, in-memory stores, no API calls
make bench-acme-ml    # BM25 / dense / hybrid / hybrid + cross-encoder with bge-small (needs backend[ml])
# answers and judged correctness, faithfulness, cost (needs ANTHROPIC_API_KEY or `ant auth login`):
.venv/bin/python -m eval.run_benchmark --bench-root eval/golden/acme/docs \
  --questions-file eval/golden/acme/questions.jsonl --corpus-size 0 \
  --configs eval/configs/hybrid_rerank.yaml --generate --judge
```

To build your own set, put documents in the same `dsid_<32 hex>_<name>.txt` form (any 32 hex characters, unique per
document) and list questions with their gold `expected_doc_ids`. With 8 documents this set is a smoke test, not a
benchmark: differences of one question move Recall by 0.08.
