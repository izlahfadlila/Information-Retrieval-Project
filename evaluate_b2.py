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
        # Jika format TREC 4 kolom (qid iter doc_id rel)
        if len(parts) == 4 and parts[1].isdigit() and not parts[2].isdigit():
            qid, doc_id, rel = parts[0], parts[2], parts[3]
        try:
            rel_i = int(float(rel))
        except ValueError:
            continue
        qrels.setdefault(str(qid), {})[str(doc_id)] = rel_i
    return qrels

def compute_ir_metrics(retrieved_ids: list[str], rel_map: dict[str, int], k: int):
    topk = retrieved_ids[:k]
    relevant_docs = {d for d, r in rel_map.items() if r > 0}
    if not relevant_docs:
        return None

    # Recall@k
    hits = sum(1 for d in topk if d in relevant_docs)
    recall = hits / len(relevant_docs)

    # MRR@k
    mrr = 0.0
    for rank, d in enumerate(topk, start=1):
        if d in relevant_docs:
            mrr = 1.0 / rank
            break

    # nDCG@k
    dcg = 0.0
    for rank, d in enumerate(topk, start=1):
        rel = rel_map.get(d, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)
    ideal_rels = sorted([r for r in rel_map.values() if r > 0], reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return recall, mrr, ndcg


def evaluate_jsonl(jsonl_path: Path, qrels: dict[str, dict[str, int]]):
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = len(records)
    if n == 0:
        return None

    k = int(records[0].get("top_k", 5))
    strict_parse_ok = 0
    parse_ok = 0
    recovered_count = 0
    y_true_sent, y_pred_sent = [], []
    y_true_emo_bin, y_pred_emo_bin = [], []
    sent_ev_ok, emo_ev_ok, ev_total_sent, ev_total_emo = 0, 0, 0, 0
    abstain_sent, abstain_emo, abstain_violations = 0, 0, 0
    latencies, in_toks = [], []
    recalls, mrrs, ndcgs = [], [], []

    for r in records:
        text = r.get("text", "")
        qid = str(r.get("text_id", ""))
        gold_s = str(r.get("gold_sentimen", "")).strip().lower()
        gold_e_raw = str(r.get("gold_emosi", "")).strip().lower()
        gold_e_set = {e.strip() for e in gold_e_raw.split(",") if e.strip()}

        y_true_sent.append(gold_s)
        y_true_emo_bin.append([1 if c in gold_e_set else 0 for c in EMOTION_CLASSES])
        latencies.append(r.get("latency_ms", 0.0))
        in_toks.append(r.get("input_tokens", 0))

        # Evaluasi IR
        if qid in qrels and r.get("retrieved_doc_ids"):
            ir_m = compute_ir_metrics(r["retrieved_doc_ids"], qrels[qid], k)
            if ir_m is not None:
                recalls.append(ir_m[0])
                mrrs.append(ir_m[1])
                ndcgs.append(ir_m[2])

        # Evaluasi Generasi (re-parse dari raw_output agar konsisten dengan strict & fallback)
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

    return {
        "file": jsonl_path.name,
        "k": k,
        "strict_parse_rate": strict_parse_ok / n,
        "parse_rate": parse_ok / n,
        "recovered_json_count": recovered_count,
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
        "ir_matched_q": len(recalls),
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "mrr_at_k": float(np.mean(mrrs)) if mrrs else 0.0,
        "ndcg_at_k": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "avg_in_tok": float(np.mean(in_toks)),
        "avg_lat_ms": float(np.mean(latencies)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)
    print(f"Memuat qrels: {qrels_path} ({len(qrels)} query)")

    files = sorted(Path("results/runs").glob(f"B2_{args.split}_k*_seed*.jsonl"))
    if not files:
        print(f"Tidak ada file B2_{args.split}_k*_seed*.jsonl di results/runs/")
        return

    rows = [evaluate_jsonl(f, qrels) for f in files]
    rows = [r for r in rows if r is not None]
    df = pd.DataFrame(rows)

    print(f"\n=== Ringkasan B2 ({args.split}) ===")
    for _, row in df.iterrows():
        print(
            f"k={int(row['k']):<2} | Parse={row['parse_rate']:.3f} | "
            f"SentF1={row['sent_macro_f1']:.4f} | EmoMacF1={row['emo_macro_f1']:.4f} | "
            f"EmoMicF1={row['emo_micro_f1']:.4f} | EvS={row['sent_ev_support']:.3f} | "
            f"EvE={row['emo_ev_support']:.3f} | R@k={row['recall_at_k']:.3f} | "
            f"nDCG@k={row['ndcg_at_k']:.3f} | Tok={row['avg_in_tok']:.0f} | "
            f"Lat={row['avg_lat_ms']:.0f}ms | {row['file']}"
        )

    out_csv = Path(f"results/runs/eval_b2_{args.split}_summary.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nRekap disimpan ke: {out_csv}")


if __name__ == "__main__":
    main()