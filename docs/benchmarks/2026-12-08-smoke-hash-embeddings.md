# EnterpriseRAG-Bench results (2026-12-08)

Corpus: 3000 documents (gold documents plus random distractors, seed 13). Questions: 500 (all types). Ranking metrics are document-level over questions with gold documents.

| Config | Recall@5 | Recall@10 | Precision@5 | MRR | NDCG@10 | Retrieval P95 ms | P99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| smoke-dense | 0.220 | 0.299 | 0.078 | 0.248 | 0.232 | 84.1 | 96.5 |
| smoke-hybrid | 0.747 | 0.801 | 0.204 | 0.591 | 0.616 | 160.3 | 182.5 |
| smoke-hybrid-lexical-rerank | 0.813 | 0.867 | 0.233 | 0.723 | 0.743 | 153.9 | 179.9 |
| smoke-keyword | 0.824 | 0.877 | 0.240 | 0.798 | 0.806 | 74.8 | 88.4 |

Recall@10 by question type:

| Config | basic | completeness | conflicting_info | constrained | intra_document_reasoning | miscellaneous | project_related | semantic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| smoke-dense | 0.286 | 0.348 | 0.675 | 0.717 | 0.425 | 0.300 | 0.369 | 0.088 |
| smoke-hybrid | 0.903 | 0.631 | 0.950 | 0.933 | 0.975 | 0.900 | 0.649 | 0.608 |
| smoke-hybrid-lexical-rerank | 0.949 | 0.744 | 1.000 | 0.983 | 1.000 | 0.950 | 0.825 | 0.680 |
| smoke-keyword | 0.943 | 0.734 | 1.000 | 0.983 | 1.000 | 1.000 | 0.925 | 0.688 |
