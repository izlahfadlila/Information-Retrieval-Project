"""Evaluasi hasil B4 (val atau test) beserta metrik retry benefit, failure modes,
unsupported claims, false-refusal, per-slice (easy/multi_hop/conflict/no_evidence),
dan cost-per-quality.

Contoh pemakaian:
  python evaluate_b4.py --split val
  python evaluate_b4.py --split test
  python evaluate_b4.py --split test --pattern "B4_test_adaptive_veron_r2_seed*.jsonl"
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from llm_utils import strip_outer_quotes

EMOTION_CLASSES = ["joy", "sadness", "anger", "disgust", "fear"]
SENTIMENT_CLASSES = ["positive", "negative"]
SLICES = ["easy", "multi_hop", "conflict", "no_evidence"]


def norm_text(s: str) -> str:
    s = " ".join(str(s).lower().split())
    # Rapikan spasi di sekitar tanda baca agar 'bgt ,' cocok dengan 'bgt,'
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+([)\]}])", r"\1", s)
    return s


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


def is_record_correct(parsed: dict | None, gold_s: str, gold_e_set: set[str], text: str) -> tuple[bool, bool]:
    """Return (label_correct_both, evidence_supported_all)."""
    if not parsed:
        return False, False
    ps = str(parsed.get("sentimen", "")).strip().lower()
    pe = {str(e).strip().lower() for e in (parsed.get("emosi") or [])}
    label_ok = (ps == gold_s) and (pe == gold_e_set)

    ev_ok = True
    if ps != "abstain":
        ev_ok = ev_ok and check_exact_span(parsed.get("sentiment_evidence"), text)
    if pe:
        emo_evs = parsed.get("emotion_evidence") or []
        ev_ok = ev_ok and bool(emo_evs) and all(check_exact_span(ev, text) for ev in emo_evs)
    return label_ok, ev_ok


def evaluate_b4_jsonl(jsonl_path: Path, qrels: dict[str, dict[str, int]]) -> tuple[dict | None, list[dict]]:
    records = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(records)
    if n == 0:
        return None, []

    parse_ok = 0
    y_true_sent, y_pred_sent = [], []
    y_true_emo_bin, y_pred_emo_bin = [], []
    sent_ev_ok, emo_ev_ok, ev_total_sent, ev_total_emo = 0, 0, 0, 0
    abstain_sent, abstain_emo, abstain_violations = 0, 0, 0
    unsupported_claims, predicted_claims = 0, 0
    false_refusals, answerable_count = 0, 0

    retry_triggered_cnt, retry_improved, retry_degraded, retry_unchanged = 0, 0, 0, 0
    retry_counts, repair_counts, llm_calls_list = [], [], []
    latencies, ret_lats, rer_lats, in_toks, out_toks = [], [], [], [], []
    r5s, r10s, mrr10s, ndcg10s = [], [], [], []
    failure_counter: Counter[str] = Counter()

    by_slice: dict[str, list[dict]] = {s: [] for s in SLICES}

    for r in records:
        text = r.get("text", "")
        qid = str(r.get("text_id", ""))
        gold_s = str(r.get("gold_sentimen", "")).strip().lower()
        gold_e_set = {e.strip() for e in str(r.get("gold_emosi", "")).strip().lower().split(",") if e.strip()}
        sl = str(r.get("query_slice", "easy"))
        by_slice.setdefault(sl, []).append(r)

        y_true_sent.append(gold_s)
        y_true_emo_bin.append([1 if c in gold_e_set else 0 for c in EMOTION_CLASSES])

        latencies.append(r.get("latency_ms", 0.0))
        ret_lats.append(r.get("retrieval_ms", 0.0))
        rer_lats.append(r.get("rerank_ms", 0.0))
        in_toks.append(r.get("input_tokens", 0))
        out_toks.append(r.get("output_tokens", 0))
        retry_counts.append(r.get("retry_count", 0))
        repair_counts.append(r.get("repair_count", 0))
        llm_calls_list.append(r.get("llm_calls", 1))

        if qid in qrels and r.get("retrieved_doc_ids"):
            m5 = compute_ir_metrics_at_k(r["retrieved_doc_ids"], qrels[qid], 5)
            m10 = compute_ir_metrics_at_k(r["retrieved_doc_ids"], qrels[qid], 10)
            if m5 is not None and m10 is not None:
                r5s.append(m5[0])
                r10s.append(m10[0])
                mrr10s.append(m10[1])
                ndcg10s.append(m10[2])

        for iss in r.get("verifier_issues") or []:
            key = iss.split("(")[0]
            failure_counter[key] += 1

        is_answerable = gold_s in SENTIMENT_CLASSES
        if is_answerable:
            answerable_count += 1

        parsed = r.get("parsed")
        if r.get("parse_ok") and parsed:
            parse_ok += 1
            pred_s = str(parsed.get("sentimen", "")).strip().lower()
            pred_e_set = {str(e).strip().lower() for e in (parsed.get("emosi") or [])}
            y_pred_sent.append(pred_s)
            y_pred_emo_bin.append([1 if c in pred_e_set else 0 for c in EMOTION_CLASSES])

            if pred_s == "abstain":
                abstain_sent += 1
                if is_answerable:
                    false_refusals += 1
                if pred_e_set:
                    abstain_violations += 1
            else:
                ev_total_sent += 1
                predicted_claims += 1
                s_ev_ok = check_exact_span(parsed.get("sentiment_evidence"), text)
                if s_ev_ok:
                    sent_ev_ok += 1
                else:
                    unsupported_claims += 1

            if not pred_e_set:
                abstain_emo += 1
            else:
                ev_total_emo += 1
                predicted_claims += 1
                emo_evs = parsed.get("emotion_evidence") or []
                e_ev_ok = bool(emo_evs) and all(check_exact_span(ev, text) for ev in emo_evs)
                if e_ev_ok:
                    emo_ev_ok += 1
                else:
                    unsupported_claims += 1
        else:
            y_pred_sent.append("__parse_error__")
            y_pred_emo_bin.append([0] * len(EMOTION_CLASSES))
            failure_counter["final_parse_error"] += 1

        # Hitung retry benefit: bandingkan attempt 0 vs hasil final
        if r.get("retry_triggered"):
            retry_triggered_cnt += 1
            a0_lbl, a0_ev = is_record_correct(r.get("attempt0_parsed"), gold_s, gold_e_set, text)
            fn_lbl, fn_ev = is_record_correct(parsed if r.get("parse_ok") else None, gold_s, gold_e_set, text)
            a0_score = (1 if a0_lbl else 0) + (1 if a0_ev else 0)
            fn_score = (1 if fn_lbl else 0) + (1 if fn_ev else 0)
            if fn_score > a0_score:
                retry_improved += 1
            elif fn_score < a0_score:
                retry_degraded += 1
            else:
                retry_unchanged += 1

    per_class_emo = f1_score(y_true_emo_bin, y_pred_emo_bin, average=None, zero_division=0)
    sent_macro = float(f1_score(y_true_sent, y_pred_sent, labels=SENTIMENT_CLASSES, average="macro", zero_division=0))
    emo_macro = float(f1_score(y_true_emo_bin, y_pred_emo_bin, average="macro", zero_division=0))
    emo_micro = float(f1_score(y_true_emo_bin, y_pred_emo_bin, average="micro", zero_division=0))
    avg_in = float(np.mean(in_toks))
    avg_out = float(np.mean(out_toks))
    avg_tot_tok = avg_in + avg_out
    avg_lat = float(np.mean(latencies))

    summary = {
        "file": jsonl_path.name,
        "policy_mode": records[0].get("policy_mode", ""),
        "verifier_mode": records[0].get("verifier_mode", ""),
        "max_retries": records[0].get("max_retries", 0),
        "seed": records[0].get("seed", 0),
        "n": n,
        "parse_rate": parse_ok / n,
        "sent_macro_f1": sent_macro,
        "emo_macro_f1": emo_macro,
        "emo_micro_f1": emo_micro,
        **{f"f1_{cls}": float(per_class_emo[i]) for i, cls in enumerate(EMOTION_CLASSES)},
        "sent_ev_support": (sent_ev_ok / ev_total_sent) if ev_total_sent else 0.0,
        "emo_ev_support": (emo_ev_ok / ev_total_emo) if ev_total_emo else 0.0,
        "unsupported_claims_rate": (unsupported_claims / predicted_claims) if predicted_claims else 0.0,
        "false_refusal_rate": (false_refusals / answerable_count) if answerable_count else 0.0,
        "abstain_rate_sent": abstain_sent / n,
        "abstain_rate_emo": abstain_emo / n,
        "abstain_violations": abstain_violations,
        "retry_rate": retry_triggered_cnt / n,
        "avg_retry_count": float(np.mean(retry_counts)),
        "avg_repair_count": float(np.mean(repair_counts)),
        "retry_improved": retry_improved,
        "retry_degraded": retry_degraded,
        "retry_unchanged": retry_unchanged,
        "avg_llm_calls": float(np.mean(llm_calls_list)),
        "recall_at_5": float(np.mean(r5s)) if r5s else 0.0,
        "recall_at_10": float(np.mean(r10s)) if r10s else 0.0,
        "mrr_at_10": float(np.mean(mrr10s)) if mrr10s else 0.0,
        "ndcg_at_10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        "avg_in_tok": avg_in,
        "avg_out_tok": avg_out,
        "total_tokens": int(sum(in_toks) + sum(out_toks)),
        "avg_retrieval_ms": float(np.mean(ret_lats)),
        "avg_rerank_ms": float(np.mean(rer_lats)),
        "avg_lat_ms": avg_lat,
        "p95_lat_ms": float(np.percentile(latencies, 95)),
        "tokens_per_emo_f1": (avg_tot_tok / emo_macro) if emo_macro > 0 else 0.0,
        "latency_ms_per_emo_f1": (avg_lat / emo_macro) if emo_macro > 0 else 0.0,
        "top_failure_modes": json.dumps(dict(failure_counter.most_common(5)), ensure_ascii=False),
    }

    slice_rows: list[dict] = []
    for sl, sl_recs in by_slice.items():
        if not sl_recs:
            continue
        sy_ts = [str(x.get("gold_sentimen", "")).strip().lower() for x in sl_recs]
        sy_te = [[1 if c in {e.strip() for e in str(x.get("gold_emosi", "")).strip().lower().split(",") if e.strip()} else 0 for c in EMOTION_CLASSES] for x in sl_recs]
        sy_ps, sy_pe = [], []
        sl_unsup, sl_pred, sl_fr, sl_ans = 0, 0, 0, 0
        for x in sl_recs:
            tx = x.get("text", "")
            gs = str(x.get("gold_sentimen", "")).strip().lower()
            if gs in SENTIMENT_CLASSES:
                sl_ans += 1
            p = x.get("parsed") if x.get("parse_ok") else None
            if p:
                ps = str(p.get("sentimen", "")).strip().lower()
                pe = {str(e).strip().lower() for e in (p.get("emosi") or [])}
                sy_ps.append(ps)
                sy_pe.append([1 if c in pe else 0 for c in EMOTION_CLASSES])
                if ps == "abstain" and gs in SENTIMENT_CLASSES:
                    sl_fr += 1
                elif ps != "abstain":
                    sl_pred += 1
                    if not check_exact_span(p.get("sentiment_evidence"), tx):
                        sl_unsup += 1
                if pe:
                    sl_pred += 1
                    evs = p.get("emotion_evidence") or []
                    if not (evs and all(check_exact_span(ev, tx) for ev in evs)):
                        sl_unsup += 1
            else:
                sy_ps.append("__parse_error__")
                sy_pe.append([0] * len(EMOTION_CLASSES))

        s_f1 = float(f1_score(sy_ts, sy_ps, labels=SENTIMENT_CLASSES, average="macro", zero_division=0))
        e_f1 = float(f1_score(sy_te, sy_pe, average="macro", zero_division=0))
        slice_rows.append({
            "file": jsonl_path.name,
            "policy_mode": records[0].get("policy_mode", ""),
            "verifier_mode": records[0].get("verifier_mode", ""),
            "seed": records[0].get("seed", 0),
            "slice": sl,
            "n": len(sl_recs),
            "sent_macro_f1": s_f1,
            "emo_macro_f1": e_f1,
            "unsupported_claims_rate": (sl_unsup / sl_pred) if sl_pred else 0.0,
            "false_refusal_rate": (sl_fr / sl_ans) if sl_ans else 0.0,
            "avg_retry_count": float(np.mean([x.get("retry_count", 0) for x in sl_recs])),
            "avg_tokens": float(np.mean([x.get("input_tokens", 0) + x.get("output_tokens", 0) for x in sl_recs])),
            "avg_lat_ms": float(np.mean([x.get("latency_ms", 0.0) for x in sl_recs])),
        })

    return summary, slice_rows


def main():
    parser = argparse.ArgumentParser(description="Evaluasi hasil B4 (val atau test).")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--pattern", type=str, default="", help="Glob pattern di results/runs/.")
    args = parser.parse_args()

    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)
    pat = args.pattern or f"B4_{args.split}_*_seed*.jsonl"
    files = sorted(Path("results/runs").glob(pat))
    if not files:
        print(f"Tidak ada file yang cocok dengan {pat} di results/runs/")
        return

    sum_rows, all_slice_rows = [], []
    for f in files:
        row, srows = evaluate_b4_jsonl(f, qrels)
        if row is not None:
            sum_rows.append(row)
            all_slice_rows.extend(srows)

    df = pd.DataFrame(sum_rows)
    out_csv = Path(f"results/runs/eval_b4_{args.split}_summary.csv")
    df.to_csv(out_csv, index=False)

    sl_df = pd.DataFrame(all_slice_rows)
    sl_csv = Path(f"results/runs/eval_b4_{args.split}_slices.csv")
    sl_df.to_csv(sl_csv, index=False)

    print(f"=== Ringkasan B4 ({args.split}) ===")
    cols = [
        "file", "parse_rate", "sent_macro_f1", "emo_macro_f1",
        "sent_ev_support", "emo_ev_support", "unsupported_claims_rate",
        "false_refusal_rate", "retry_rate", "retry_improved", "retry_degraded",
        "avg_llm_calls", "avg_in_tok", "avg_lat_ms",
    ]
    print(df[cols].to_string(index=False))
    print(f"\nRekap disimpan ke: {out_csv}")
    print(f"Slice disimpan ke: {sl_csv}")


if __name__ == "__main__":
    main()
