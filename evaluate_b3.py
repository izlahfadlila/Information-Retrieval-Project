"""Evaluasi hasil B3 (val untuk pemilihan k_policy/k_train, atau test 3 seed).
Menghitung metrik generasi (termasuk per-class F1 & abstain_rate), evidence support,
metrik IR terhadap qrels (Recall@5, Recall@10, MRR@10, nDCG@10), dan breakdown latensi.
"""

import argparse
import json
import math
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

EMOTION_CLASSES = ["joy", "sadness", "anger", "disgust", "fear"]
SENTIMENT_CLASSES = ["positive", "negative"]


def norm_text(s: str) -> str:
    return " ".join(str(s).lower().split())


def check_exact_span(span, text: str) -> bool:
    if not span:
        return False
    return norm_text(strip_outer_quotes(span)) in norm_text(text)


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    if not qrels_path.exists():
        return qrels
    for line in qrels_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("qid") or line.startswith("query_id"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        qid, doc_id, rel = parts[0], parts[1], parts[2]
        if len(parts) == 4 and parts[1].isdigit() and not parts[2].isdigit():
            qid, doc_id, rel = parts[0], parts[2], parts[3]
        try:
            rel_i = int(float(rel))
        except ValueError:
            continue
        qrels.setdefault(str(qid), {})[str(doc_id)] = rel_i
    return qrels


def compute_ir_metrics_at_k(retrieved_ids: list[str], rel_map: dict[str, int], k: int) -> tuple[float, float, float] | None:
    topk = retrieved_ids[:k]
    relevant_docs = {d for d, r in rel_map.items() if r > 0}
    if not relevant_docs:
        return None
    recall = sum(1 for d in topk if d in relevant_docs) / len(relevant_docs)
    mrr = next((1.0 / rank for rank, d in enumerate(topk, start=1) if d in relevant_docs), 0.0)
    dcg = sum((2**rel_map[d] - 1) / math.log2(rank + 1) for rank, d in enumerate(topk, start=1) if rel_map.get(d, 0) > 0)
    ideal_rels = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
    return recall, mrr, (dcg / idcg if idcg > 0 else 0.0)


def evaluate_jsonl(jsonl_path: Path, qrels: dict[str, dict[str, int]]):
    records = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(records)
    if n == 0:
        return None

    strict_parse_ok = 0
    parse_ok = 0
    recovered_count = 0
    y_true_sent, y_pred_sent = [], []
    y_true_emo_bin, y_pred_emo_bin = [], []
    sent_ev_ok, emo_ev_ok, ev_total_sent, ev_total_emo = 0, 0, 0, 0
    abstain_sent, abstain_emo, abstain_violations = 0, 0, 0
    latencies, ret_lats, rer_lats, in_toks = [], [], [], []
    r5s, r10s, mrr10s, ndcg10s = [], [], [], []

    for r in records:
        text = r.get("text", "")
        qid = str(r.get("text_id", ""))
        gold_s = str(r.get("gold_sentimen", "")).strip().lower()
        gold_e_set = {e.strip() for e in str(r.get("gold_emosi", "")).strip().lower().split(",") if e.strip()}

        y_true_sent.append(gold_s)
        y_true_emo_bin.append([1 if c in gold_e_set else 0 for c in EMOTION_CLASSES])
        latencies.append(r.get("latency_ms", 0.0))
        ret_lats.append(r.get("retrieval_ms", 0.0))
        rer_lats.append(r.get("rerank_ms", 0.0))
        in_toks.append(r.get("input_tokens", 0))

        if qid in qrels and r.get("retrieved_doc_ids"):
            m5 = compute_ir_metrics_at_k(r["retrieved_doc_ids"], qrels[qid], 5)
            m10 = compute_ir_metrics_at_k(r["retrieved_doc_ids"], qrels[qid], 10)
            if m5 is not None and m10 is not None:
                r5s.append(m5[0])
                r10s.append(m10[0])
                mrr10s.append(m10[1])
                ndcg10s.append(m10[2])

        if r.get("parse_ok"):
            strict_parse_ok += 1

        parsed = None
        if r.get("raw_output"):
            try:
                raw_dict, used_fb = parse_json_with_fallback(r["raw_output"])
                clean_dict = normalize_parsed_dict(raw_dict)
                parsed = SentimentEmotionOutput.model_validate(clean_dict).model_dump()
                if used_fb:
                    recovered_count += 1
            except (ValidationError, ValueError, TypeError):
                parsed = None
        elif r.get("parse_ok") and r.get("parsed"):
            parsed = normalize_parsed_dict(dict(r["parsed"]))

        if parsed:
            parse_ok += 1
            pred_s = str(parsed.get("sentimen", "")).strip().lower()
            pred_e_set = {str(e).strip().lower() for e in (parsed.get("emosi") or [])}
            y_pred_sent.append(pred_s)
            y_pred_emo_bin.append([1 if c in pred_e_set else 0 for c in EMOTION_CLASSES])

            if pred_s == "abstain":
                abstain_sent += 1
                if pred_e_set:
                    abstain_violations += 1
            else:
                ev_total_sent += 1
                if check_exact_span(parsed.get("sentiment_evidence"), text):
                    sent_ev_ok += 1

            if not pred_e_set:
                abstain_emo += 1
            else:
                ev_total_emo += 1
                emo_evs = parsed.get("emotion_evidence") or []
                if emo_evs and all(check_exact_span(ev, text) for ev in emo_evs):
                    emo_ev_ok += 1
        else:
            y_pred_sent.append("__parse_error__")
            y_pred_emo_bin.append([0] * len(EMOTION_CLASSES))

    per_class_emo = f1_score(y_true_emo_bin, y_pred_emo_bin, average=None, zero_division=0)
    row = {
        "file": jsonl_path.name,
        "k": records[0].get("top_k"),
        "k_policy": records[0].get("k_policy"),
        "k_train": records[0].get("k_train"),
        "strict_parse_rate": strict_parse_ok / n,
        "parse_rate": parse_ok / n,
        "recovered_json_count": recovered_count,
        "sent_macro_f1": f1_score(y_true_sent, y_pred_sent, labels=SENTIMENT_CLASSES, average="macro", zero_division=0),
        "emo_macro_f1": f1_score(y_true_emo_bin, y_pred_emo_bin, average="macro", zero_division=0),
        "emo_micro_f1": f1_score(y_true_emo_bin, y_pred_emo_bin, average="micro", zero_division=0),
        **{f"f1_{cls}": float(per_class_emo[i]) for i, cls in enumerate(EMOTION_CLASSES)},
        "sent_ev_support": (sent_ev_ok / ev_total_sent) if ev_total_sent else 0.0,
        "emo_ev_support": (emo_ev_ok / ev_total_emo) if ev_total_emo else 0.0,
        "abstain_rate_sent": abstain_sent / n,
        "abstain_rate_emo": abstain_emo / n,
        "abstain_violations": abstain_violations,
        "recall_at_5": float(np.mean(r5s)) if r5s else 0.0,
        "recall_at_10": float(np.mean(r10s)) if r10s else 0.0,
        "mrr_at_10": float(np.mean(mrr10s)) if mrr10s else 0.0,
        "ndcg_at_10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        "avg_in_tok": float(np.mean(in_toks)),
        "avg_retrieval_ms": float(np.mean(ret_lats)),
        "avg_rerank_ms": float(np.mean(rer_lats)),
        "avg_lat_ms": float(np.mean(latencies)),
        "p95_lat_ms": float(np.percentile(latencies, 95)),
    }
    return row


def main():
    parser = argparse.ArgumentParser(description="Evaluasi hasil B3 (val atau test).")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)
    files = sorted(Path("results/runs").glob(f"B3_{args.split}_*_seed*.jsonl"))
    if not files:
        print(f"Tidak ada file B3_{args.split}_*_seed*.jsonl di results/runs/")
        return

    rows = [r for r in (evaluate_jsonl(f, qrels) for f in files) if r is not None]
    df = pd.DataFrame(rows)
    out_csv = Path(f"results/runs/eval_b3_{args.split}_summary.csv")
    df.to_csv(out_csv, index=False)

    print(f"=== Ringkasan B3 ({args.split}) ===")
    cols = ["file", "strict_parse_rate", "parse_rate", "sent_macro_f1", "emo_macro_f1", "sent_ev_support", "emo_ev_support", "recall_at_5", "recall_at_10", "ndcg_at_10", "avg_rerank_ms", "avg_lat_ms", "p95_lat_ms"]
    print(df[cols].to_string(index=False))
    print(f"\nRekap disimpan ke: {out_csv}")


if __name__ == "__main__":
    main()
