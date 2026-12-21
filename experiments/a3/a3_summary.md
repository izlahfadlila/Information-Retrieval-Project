# Ablation A3 Summary (`val`, max_retries=2)

| ablation_variant | seed | parse_rate | sent_macro_f1 | emo_macro_f1 | unsupported_claims_rate | false_refusal_rate | sent_ev_support | emo_ev_support | retry_improved | retry_degraded | avg_llm_calls | total_tokens | avg_lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_verifier | 42 | 1.0000 | 0.9395 | 0.6906 | 0.0944 | 0.0400 | 0.8958 | 0.9167 | 0 | 0 | 1.0000 | 290899 | 1877.8088 |
| verifier_plus_repair | 42 | 1.0000 | 0.9339 | 0.6259 | 0.0000 | 0.0500 | 1.0000 | 1.0000 | 3 | 0 | 1.3800 | 410564 | 2495.4573 |
