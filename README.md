# Enterprise Knowledge Intelligence Platform

Hybrid retrieval-augmented generation over an organization's documents, tickets, wiki pages, chat and email,
with document-level access control, source citations and a benchmark harness.

```
Connectors -> Parse -> Chunk -> Embed -> Index (Qdrant | pgvector, Elasticsearch, Postgres)
Ask -> Cache -> Rewrite -> Hybrid retrieve (dense + BM25, RRF, ACL filter inside every query) -> Rerank -> Claude answer with [n] citations
```

The architecture and phased plan are in [docs/architecture.md](docs/architecture.md).

## Status

| Area | State |
| --- | --- |
| FastAPI backend, JWT auth, roles (viewer, editor, admin), document ACLs | done |
| PDF, Word, HTML, Markdown, text, .eml parsing | done |
| Chunking: fixed, recursive, sentence, semantic, markdown-aware | done |
| Embeddings: Sentence Transformers (bge, e5, ...), offline hash embedder for tests | done |
| Vector stores: Qdrant, pgvector, in-memory | done, integration-tested |
| Keyword search: Elasticsearch BM25, in-memory BM25 | done, integration-tested |
| Hybrid search (RRF or weighted), metadata filters, ACL filtering in-engine | done |
| Query rewriting (Claude, heuristic), re-ranking (cross-encoder, lexical) | done |
| Claude answers with streaming (SSE) and citations, extractive fallback | done |
| Conversation history, exact + semantic answer cache (Redis), corpus-versioned | done |
| OpenTelemetry spans per stage, Langfuse export, token cost per query | done |
| Evaluation on EnterpriseRAG-Bench (Recall@K, Precision@K, MRR, NDCG, RAGAS, DeepEval, latency, cost) | done, see docs/benchmarks |
| Jira, Confluence, Slack, email (IMAP, mbox/eml), SharePoint connectors with permission mapping | done |
| Angular frontend: streaming chat with citation chips, sources panel, filters, documents, admin | done |

## Screenshots

**Ask:** questions about the Acme Robotics employee handbook, answered with numbered citations and the matching source passage in the side panel.

![Ask page answering handbook questions with citations](docs/img/ask-page.png)

**Documents:** upload files with access rules and tags, and see each document's source, access level, chunk count and last update.

![Documents page listing the indexed handbook](docs/img/documents-page.png)

**Chat with cited sources** across several document types.

![Chat with cited sources](docs/img/chat.png)

## Quick start (no external services)

```bash
make install        # venv + backend with dev extras
make test           # unit and API tests
make dev            # API on :8000 with in-memory stores, hash embeddings, extractive answers
```

Open http://localhost:8000/docs. The first account you register becomes admin.

For the UI, in another terminal: `cd frontend && npm install && npx ng serve`, then open
http://localhost:4200 (API calls are proxied to :8000).

## Full stack

```bash
cp .env.example .env              # set ANTHROPIC_API_KEY and RAG_JWT_SECRET
make services                     # Postgres+pgvector, Qdrant, Elasticsearch, Redis
pip install -e "backend[ml,pgvector,observability]"
make integration                  # contract tests against the real services
make up                           # or run the API in Docker too
docker compose -f deploy/docker-compose.yml --profile observability up -d   # Jaeger :16686, Langfuse :3000
```

For Claude on a dev machine you can also run `ant auth login` instead of setting `ANTHROPIC_API_KEY`.

## Evaluation

The harness in `eval/run_benchmark.py` indexes a corpus, runs each retrieval configuration in `eval/configs/`, and
reports Recall@K, Precision@K, Hit@K, MRR, NDCG and latency; with `--generate --judge` it also has Claude answer and
scores correctness, completeness, faithfulness and cost per query (RAGAS and DeepEval with `--ragas --deepeval`).
Results go to `eval/results/<timestamp>/` (`report.md`, `summary.json`, per-question JSONL).

**Golden set on the Acme handbook** ([eval/golden/acme](eval/golden/acme)), 8 documents and 12 questions:

```bash
make bench-acme       # offline, seconds
make bench-acme-ml    # real embeddings and cross-encoder (pip install -e "backend[ml]")
```

| Config | Hit@1 | Recall@5 | Recall@10 | MRR |
| --- | --- | --- | --- | --- |
| Dense (hash embedder) | 0.75 | 0.92 | 1.00 | 0.83 |
| Hybrid, RRF (hash + BM25) | 0.83 | 0.92 | 1.00 | 0.89 |
| Hybrid + lexical rerank | 0.92 | 0.92 | 1.00 | 0.93 |
| BM25 only | 0.92 | 0.92 | 0.92 | 0.92 |

These numbers come from the **offline hash embedder**, not a real embedding model, so they check the pipeline rather
than embedding quality; details in [docs/benchmarks/2026-12-13-acme-handbook-smoke.md](docs/benchmarks/2026-12-13-acme-handbook-smoke.md).
The same folder layout works for your own documents and questions.

**EnterpriseRAG-Bench** (511,962 documents, 500 questions): `make bench-smoke` and `make bench`; setup and metric
definitions in [docs/benchmarks](docs/benchmarks/README.md).

## API

| Method | Path | Role | Purpose |
| --- | --- | --- | --- |
| POST | /api/auth/register, /api/auth/token | none | account, JWT |
| GET | /api/auth/me | viewer | current user |
| GET, PATCH | /api/admin/users | admin | roles and groups |
| POST | /api/documents/upload | editor | multipart file + `acl` + `tags` |
| POST | /api/documents/text | editor | raw text document |
| GET, DELETE | /api/documents[/{id}] | viewer / editor | list (only readable docs), delete |
| POST | /api/search | viewer | hybrid search with filters, returns chunks and per-stage timings |
| POST | /api/chat | viewer | answer with citations; SSE stream (`meta`, `sources`, `delta`, `done`) or JSON |
| GET, DELETE | /api/conversations[/{id}] | viewer | history |

## Access control

Each chunk stores an ACL such as `["group:engineering", "user:42"]` or `["public"]`. A user matches
`public`, `user:<their id>` and `group:<each group>`. That set is passed as a filter into Qdrant, pgvector and
Elasticsearch queries, so restricted chunks are never retrieved, ranked, cached for, or cited to a user without
access. Admins follow ACLs too: being admin grants management rights, not read access to every document.
Editors can only share documents with the public, themselves and groups they belong to.

The answer cache is partitioned by access scope, filters and pipeline configuration, and is invalidated on
every ingest or delete.

## Connectors

Copy `connectors.example.yaml` to `backend/connectors.yaml`, put secrets in environment variables, and trigger
syncs from the Admin page or `POST /api/admin/connectors/<name>/sync`. Each connector keeps an incremental
cursor and maps source permissions to ACLs:

| Connector | Unit | Incremental by | Access mapping |
| --- | --- | --- | --- |
| Jira Cloud | issue with comments | `updated` (JQL) | project key via `acl_map` |
| Confluence Cloud | page | `lastmodified` (CQL) | page read restrictions, else space via `acl_map` |
| Slack | thread, or channel-day of loose messages | message `ts` per channel | private channel members by email; public channels to a configurable group |
| Email (IMAP, mbox/.eml) | message | UID per folder | sender and recipients by email, plus mailbox owner, or a fixed ACL |
| SharePoint / OneDrive | file (PDF, Word, HTML, text) | Graph delta link, including deletes | item permissions: users, groups, organization links |

When a source item's permissions cannot be determined, connectors use a restrictive default group, never public.

## Configuration

All settings are environment variables with the `RAG_` prefix; see `backend/app/core/config.py` and
`.env.example`. Every retrieval component (chunker, embedder, vector store, retriever, fusion, reranker,
rewriter, LLM) is selected by name, which is what the benchmark harness varies.

## License

Released under the [MIT License](LICENSE).
