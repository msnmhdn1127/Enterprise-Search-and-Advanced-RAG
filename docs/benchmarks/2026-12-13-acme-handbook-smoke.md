# Acme handbook golden set, offline embedder (2026-12-13)

`make bench-acme`: 8 documents (one per handbook section), 12 questions, every question has one gold document.

**Read this first:** the dense and hybrid rows use the offline **hash embedder** (lexical features, no model), not
bge-small, because the machine that produced them could not download models from Hugging Face. They check that the
pipeline and metrics work; they say nothing about real embedding quality. `smoke-keyword` is plain BM25 and does not
depend on the embedder. Run `make bench-acme-ml` for real-embedding numbers.

| Config | Hit@1 | Recall@5 | Recall@10 | MRR | NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| smoke-dense (hash) | 0.75 | 0.92 | 1.00 | 0.83 | 0.87 |
| smoke-hybrid (hash + BM25, RRF) | 0.83 | 0.92 | 1.00 | 0.89 | 0.91 |
| smoke-hybrid-lexical-rerank | 0.92 | 0.92 | 1.00 | 0.93 | 0.94 |
| smoke-keyword (BM25) | 0.92 | 0.92 | 0.92 | 0.92 | 0.92 |

Retrieval latency is under 1 ms P95 for all configs at this size.

Finding: BM25 alone returns nothing for "What is the minimum password length?" because the handbook says
"Passwords must be at least 14 characters": no stemming, and "minimum" and "length" do not occur. Every hybrid
configuration recovers it through the dense side, which is the case for hybrid retrieval in miniature.
Dense MRR can differ in the third decimal between runs because of score ties.
