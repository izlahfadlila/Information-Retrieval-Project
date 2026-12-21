import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import f1_score

from llm_utils import (
    SentimentEmotionOutput,
    normalize_parsed_dict,
    parse_json_with_fallback,
    strip_outer_quotes,
)

RUNS_DIR = Path("results/runs")
CONFIGS = ["B0", "B1"]
EMOTION_CLASSES = ["joy", "sadness", "anger", "disgust", "fear"]
SENTIMENT_CLASSES = ["positive", "negative"]


def norm_text(s: str) -> str:
    return " ".join(str(s).lower().split())


def check_exact_span(span, text: str) -> bool:
    if not span:
        return False
    return norm_text(strip_outer_quotes(span)) in norm_text(text)


def evaluate_file(jsonl_path: Path):
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = len(records)
    if n == 0:
        return None, Counter()

    strict_ok = 0
    norm_ok = 0
    y_true_sent, y_pred_sent = [], []
    y_true_emo_bin, y_pred_emo_bin = [], []
    sent_ev_ok, emo_ev_ok, ev_total_sent, ev_total_emo = 0, 0, 0, 0
    abstain_sent, abstain_emo, abstain_violations = 0, 0, 0
    latencies, in_toks, out_toks = [], [], []
    error_counter = Counter()

    for r in records:
        text = r.get("text", "")
        gold_s = str(r.get("gold_sentimen", "")).strip().lower()
        gold_e_raw = str(r.get("gold_emosi", "")).strip().lower()
        gold_e_set = {e.strip() for e in gold_e_raw.split(",") if e.strip()}

        latencies.append(r.get("latency_ms", 0.0))
        in_toks.append(r.get("input_tokens", 0))
        out_toks.append(r.get("output_tokens", 0))

        y_true_sent.append(gold_s)
        y_true_emo_bin.append([1 if c in gold_e_set else 0 for c in EMOTION_CLASSES])

        if r.get("parse_ok"):
            strict_ok += 1

        # Parse ulang dari raw_output dengan fallback parser + normalisasi alias & kutip
        parsed_norm = None
        try:
            raw_dict, _ = parse_json_with_fallback(r.get("raw_output", ""))
            clean_dict = normalize_parsed_dict(raw_dict)
            validated = SentimentEmotionOutput.model_validate(clean_dict)
            parsed_norm = validated.model_dump()
            norm_ok += 1
        except (ValidationError, ValueError, TypeError) as e:
            err = str(e).splitlines()[0]
            error_counter[err[:100]] += 1

        if parsed_norm:
            pred_s = str(parsed_norm.get("sentimen", "")).strip().lower()
            pred_e_set = {str(e).strip().lower() for e in (parsed_norm.get("emosi") or [])}

            y_pred_sent.append(pred_s)
            y_pred_emo_bin.append([1 if c in pred_e_set else 0 for c in EMOTION_CLASSES])

            if pred_s == "abstain":
                abstain_sent += 1
                if pred_e_set:
                    abstain_violations += 1
            else:
                ev_total_sent += 1
                if check_exact_span(parsed_norm.get("sentiment_evidence"), text):
                    sent_ev_ok += 1

            if not pred_e_set:
                abstain_emo += 1
            else:
                ev_total_emo += 1
                emo_evs = parsed_norm.get("emotion_evidence") or []
                if emo_evs and all(check_exact_span(ev, text) for ev in emo_evs):
                    emo_ev_ok += 1
        else:
            y_pred_sent.append("__parse_error__")
            y_pred_emo_bin.append([0] * len(EMOTION_CLASSES))

    metrics = {
        "file": jsonl_path.name,
        "n": n,
        "strict_parse_rate": strict_ok / n,
        "norm_parse_rate": norm_ok / n,
        "sent_macro_f1": f1_score(
            y_true_sent, y_pred_sent, labels=SENTIMENT_CLASSES, average="macro", zero_division=0
        ),
        "emo_macro_f1": f1_score(y_true_emo_bin, y_pred_emo_bin, average="macro", zero_division=0),
        "emo_micro_f1": f1_score(y_true_emo_bin, y_pred_emo_bin, average="micro", zero_division=0),
        "sent_ev_support": (sent_ev_ok / ev_total_sent) if ev_total_sent > 0 else 0.0,
        "emo_ev_support": (emo_ev_ok / ev_total_emo) if ev_total_emo > 0 else 0.0,
        "abstain_rate_sent": abstain_sent / n,
        "abstain_rate_emo": abstain_emo / n,
        "abstain_violations": abstain_violations,
        "avg_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }
    return metrics, error_counter


def main():
    all_rows = []
    for cfg in CONFIGS:
        files = sorted(RUNS_DIR.glob(f"{cfg}_seed*.jsonl"))
        if not files:
            print(f"Tidak ada file untuk {cfg} di {RUNS_DIR}")
            continue

        cfg_metrics = []
        total_errors = Counter()
        for f in files:
            m, errs = evaluate_file(f)
            if m:
                m["config"] = cfg
                cfg_metrics.append(m)
                all_rows.append(m)
                total_errors.update(errs)

        df_cfg = pd.DataFrame(cfg_metrics)
        print(f"\n================ {cfg} (n_runs={len(df_cfg)}) ================")
        for col, label in [
            ("strict_parse_rate", "Strict Parse Rate"),
            ("norm_parse_rate", "Normalized Parse Rate"),
            ("sent_macro_f1", "Sentiment Macro-F1"),
            ("emo_macro_f1", "Emotion Macro-F1"),
            ("emo_micro_f1", "Emotion Micro-F1"),
            ("sent_ev_support", "Sent. Evidence Support"),
            ("emo_ev_support", "Emo. Evidence Support"),
            ("abstain_rate_sent", "Abstain Rate (Sent)"),
            ("abstain_rate_emo", "Abstain Rate (Emo)"),
            ("avg_latency_ms", "Avg Latency (ms)"),
            ("p95_latency_ms", "P95 Latency (ms)"),
        ]:
            mean_v = df_cfg[col].mean()
            std_v = df_cfg[col].std(ddof=0)
            if "latency" in col:
                print(f"  {label:<24}: {mean_v:.1f} ± {std_v:.1f}")
            else:
                print(f"  {label:<24}: {mean_v:.4f} ± {std_v:.4f}")

        if total_errors:
            print(f"\n  Top Remaining Errors ({cfg}):")
            for msg, cnt in total_errors.most_common(3):
                print(f"    - [{cnt}x] {msg}")

    if all_rows:
        out_csv = RUNS_DIR / "eval_b0_b1_summary.csv"
        pd.DataFrame(all_rows).to_csv(out_csv, index=False)
        print(f"\nRekap per-run disimpan ke: {out_csv}")


if __name__ == "__main__":
    main()