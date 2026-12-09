# Benchmarks on EnterpriseRAG-Bench

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (Onyx, MIT) is a synthetic company,
"Redwood Inference", with 511,962 documents across Slack, Gmail, Linear, Google Drive, HubSpot, Fireflies,
GitHub, Jira and Confluence, and 500 questions in ten categories with gold documents, gold answers and atomic
answer facts.

## Get the data

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/onyx-dot-app/EnterpriseRAG-Bench ../EnterpriseRAG-Bench
```

The checkout holds the raw JSON documents (about 3.7 GB) and `questions.jsonl`. The unzipped release
(`.txt` exports) works as `--bench-root` too.

## Run

```bash
pip install -e "backend[ml]"                         # Sentence Transformers + cross-encoder
make bench-smoke BENCH=../EnterpriseRAG-Bench        # offline harness check, no models
make bench BENCH=../EnterpriseRAG-Bench              # BM25 vs dense vs hybrid vs hybrid+rerank, 5,000 docs

# answers, latency, cost and judged quality (needs ANTHROPIC_API_KEY or `ant auth login`)
python -m eval.run_benchmark --bench-root ../EnterpriseRAG-Bench --corpus-size 5000 --limit 100 \
  --configs eval/configs/hybrid_rerank.yaml --generate --judge --ragas --deepeval
```

Every file in `eval/configs/` is a set of `Settings` overrides. Configs that share chunker, embedding model and
stores share one index. `--corpus-size 0` indexes the full corpus; on CPU that takes many hours with bge-small,
so use a GPU (`RAG_EMBEDDING_DEVICE=cuda`) or Qdrant/Elasticsearch backends with enough memory.

## What is measured

| Metric | Definition |
| --- | --- |
| Recall@K, Precision@K, Hit@K | Over unique documents in rank order (chunks collapsed to their document), K = 1, 5, 10, 20 |
| MRR | Reciprocal rank of the first gold document |
| NDCG@K | Binary relevance from the gold document set |
| Retrieval P50/P95/P99 | Wall time from question to ranked chunks, including rewrite and rerank, after a warm-up query |
| End-to-end P95/P99 | Retrieval plus full Claude answer generation |
| Cost per query | Claude input and output tokens times list price (`RAG_LLM_*_PRICE_PER_MTOK`); judge cost reported separately |
| Correctness, Completeness, Leaderboard score | The benchmark's own definitions, scored by the built-in Claude judge |
| Faithfulness, Answer relevance | Built-in Claude judge on every answer; RAGAS and DeepEval on a sample (`--framework-sample`) |

Outputs in `eval/results/<timestamp>/`: `report.md`, `summary.json`, per-question JSONL, and
`<config>.answers.jsonl` in the benchmark's submission format, which its own `metrics_based_eval` script accepts.

## Results so far

[2026-12-08-smoke-hash-embeddings.md](2026-12-08-smoke-hash-embeddings.md) is a harness check only: it uses the
offline hash embedder (lexical features, no model), so the "dense" numbers say nothing about real embedding
models. Its useful finding is that BM25 alone is a strong baseline on this benchmark (Recall@10 0.877 on a
3,000-document slice), which any dense or hybrid configuration has to beat. Subset numbers are not comparable to
the public leaderboard, which uses the full corpus.
