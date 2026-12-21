# Ablation A6 Summary (`val`, max_retries=2)

| policy_mode | seed | sent_macro_f1 | emo_macro_f1 | unsupported_claims_rate | false_refusal_rate | retry_rate | avg_llm_calls | total_tokens | tokens_per_emo_f1 | latency_ms_per_emo_f1 | avg_lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 42 | 0.9282 | 0.5664 | 0.0000 | 0.0600 | 0.1100 | 1.4700 | 622526 | 10991.3207 | 4860.7768 | 2753.0449 |
| adaptive | 42 | 0.9339 | 0.6259 | 0.0000 | 0.0500 | 0.1200 | 1.3800 | 410564 | 6559.5667 | 3975.9518 | 2488.5526 |

## Breakdown per Slice

| policy_mode | seed | slice | n | sent_macro_f1 | emo_macro_f1 | unsupported_claims_rate | false_refusal_rate | avg_retry_count | avg_tokens | avg_lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 42 | easy | 53 | 0.8910 | 0.4869 | 0.0000 | 0.0755 | 0.19 | 6565.8 | 2720.7 |
| fixed | 42 | multi_hop | 33 | 0.8079 | 0.5530 | 0.0000 | 0.0303 | 0.18 | 5827.6 | 2805.0 |
| fixed | 42 | conflict | 13 | 0.9706 | 0.2424 | 0.0000 | 0.0769 | 0.15 | 6055.8 | 2842.9 |
| fixed | 42 | no_evidence | 1 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 3503.0 | 1584.0 |
| adaptive | 42 | easy | 53 | 0.8977 | 0.3578 | 0.0000 | 0.0566 | 0.13 | 2966.1 | 2378.9 |
| adaptive | 42 | multi_hop | 33 | 0.8079 | 0.6725 | 0.0000 | 0.0303 | 0.12 | 4909.1 | 2416.1 |
| adaptive | 42 | conflict | 13 | 0.9706 | 0.2424 | 0.0000 | 0.0769 | 0.15 | 6272.2 | 2967.2 |
| adaptive | 42 | no_evidence | 1 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 1.00 | 9819.0 | 4471.3 |
