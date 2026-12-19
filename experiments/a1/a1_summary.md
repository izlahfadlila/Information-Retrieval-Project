# Ablation A1 Summary (`val.csv`, n=100, model=none/retrieval_only)

| chunking_mode | total_chunks | policy_chunks | index_file_kb | passage_recall_at_3 | passage_recall_at_5 | context_words_mean | context_words_p95 | context_groundedness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 802 | 20 | 553.95 | 0.35 | 0.485 | 619.8 | 711.0 | 0.35 |
| heading_aware | 803 | 21 | 548.56 | 0.405 | 0.59 | 607.2 | 771.8 | 0.405 |
| hierarchical | 803 | 21 | 609.0 | 0.56 | 0.79 | 944.2 | 1233.0 | 0.4 |
