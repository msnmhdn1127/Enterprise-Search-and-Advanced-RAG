# Architecture

## Paths

**Ingest.** A connector (or upload) yields `SourceDocument`s with text, ACL and metadata. The parser normalizes
text and keeps page or heading offsets. The configured chunker splits it; each chunk is embedded with its title
and section prepended, then written to the vector store (Qdrant or pgvector), the keyword index
(Elasticsearch) and the documents table (Postgres). A content hash makes unchanged re-syncs no-ops. Every
successful ingest bumps the cache version.

**Query.** `POST /api/chat` loads the conversation, checks the answer cache (first turns only), rewrites the
question with Claude into a standalone query plus up to two paraphrases, runs dense and BM25 retrieval for each
variant concurrently with the caller's ACL and metadata filters inside every engine query, fuses all lists with
Reciprocal Rank Fusion, re-ranks the candidates, and streams a Claude answer that cites sources as `[n]`.
Citations actually used in the answer are stored with the message.

## Key decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Backend language | Python FastAPI | Retrieval, embedding and evaluation libraries are Python-first |
| ACL enforcement | Filter inside each engine query | Post-filtering leaks through caches and starves top-k |
| Hybrid fusion | RRF by default, weighted optional | RRF needs no score calibration between BM25 and cosine |
| Orchestration | Own thin pipeline | Keeps ACL filters, fusion and per-stage tracing explicit and testable |
| Cache | Exact + semantic, partitioned by access scope, corpus-versioned | Never serve an answer built from documents the caller cannot read |
| Admin read access | Admins follow ACLs | Management rights are not data rights |
| LLM | Claude (`claude-opus-5-5` default), server-side refusal fallback on | Configurable per deployment; effort is the cost lever |

## Phases

1. Foundation: repo, compose stack, FastAPI, auth, RBAC, CI.
2. Ingestion and retrieval core.
3. Answering: rewrite, rerank, Claude with citations, history, cache, tracing.
4. Evaluation on EnterpriseRAG-Bench: IR metrics, RAGAS, DeepEval, latency, cost, architecture matrix.
5. Connectors (Jira, Confluence, Slack, email, SharePoint) and Angular frontend.
