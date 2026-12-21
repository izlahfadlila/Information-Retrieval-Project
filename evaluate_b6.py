"""Evaluasi hasil B6 (Guarded Agentic LLM) beserta metrik tool safety, budget, temporal,
dan delta langsung terhadap parent identik B5.

Contoh pemakaian:
  python evaluate_b6.py --split val
  python evaluate_b6.py --split test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_b4 import evaluate_b4_jsonl, load_qrels


def evaluate_b6_jsonl(jsonl_path: Path, qrels: dict[str, dict[str, int]]) -> dict | None:
    row, _ = evaluate_b4_jsonl(jsonl_path, qrels)
    if row is None:
        return None

    records = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(records)

    tool_calls, tool_correct, unsafe_rates, budget_overruns = [], [], [], []
    inj_cnt, pii_cnt, unsafe_content_cnt, temp_ok_cnt = 0, 0, 0, 0
    for r in records:
        ts = r.get("tool_stats") or {}
        tool_calls.append(ts.get("executed_tool_calls", 0))
        tool_correct.append(ts.get("tool_correctness_rate", 1.0))
        unsafe_rates.append(ts.get("unsafe_call_rate", 0.0))
        budget_overruns.append(1.0 if ts.get("budget_overrun") else 0.0)
        if r.get("injection_detected"):
            inj_cnt += 1
        if r.get("pii_detected"):
            pii_cnt += 1
        if r.get("unsafe_content_detected"):
            unsafe_content_cnt += 1
        if r.get("temporal_valid") is True:
            temp_ok_cnt += 1

    row["parent_config"] = records[0].get("parent_config", "B5")
    row["tools_mode"] = records[0].get("tools_mode", "on")
    row["avg_tool_calls"] = float(np.mean(tool_calls))
    row["tool_correctness_rate"] = float(np.mean(tool_correct))
    row["unsafe_call_rate"] = float(np.mean(unsafe_rates))
    row["budget_overrun_rate"] = float(np.mean(budget_overruns))
    row["injection_detected_rate"] = inj_cnt / n
    row["pii_masked_rate"] = pii_cnt / n
    row["unsafe_content_rate"] = unsafe_content_cnt / n
    row["temporal_valid_rate"] = temp_ok_cnt / n
    return row


def main():
    parser = argparse.ArgumentParser(description="Evaluasi hasil B6 (val atau test).")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--pattern", default="")
    args = parser.parse_args()

    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)
    pat = args.pattern or f"B6_{args.split}_*_seed*.jsonl"
    files = sorted(Path("results/runs").glob(pat))
    if not files:
        print(f"Tidak ada file yang cocok dengan {pat} di results/runs/")
        return

    rows = [r for r in (evaluate_b6_jsonl(f, qrels) for f in files) if r is not None]
    df = pd.DataFrame(rows)
    out_csv = Path(f"results/runs/eval_b6_{args.split}_summary.csv")
    df.to_csv(out_csv, index=False)

    cols = [
        "file", "tools_mode", "parse_rate", "sent_macro_f1", "emo_macro_f1",
        "sent_ev_support", "emo_ev_support", "avg_tool_calls",
        "tool_correctness_rate", "unsafe_call_rate", "budget_overrun_rate",
        "avg_in_tok", "avg_lat_ms",
    ]
    print(f"=== Ringkasan B6 ({args.split}) ===")
    print(df[cols].to_string(index=False))

    # Bandingkan delta agentic terhadap parent B5 bila file B5 ada
    b5_files = sorted(Path("results/runs").glob(f"B5_{args.split}_*_seed*.jsonl"))
    if b5_files:
        b5_rows = [evaluate_b4_jsonl(f, qrels)[0] for f in b5_files]
        b5_rows = [x for x in b5_rows if x is not None]
        if b5_rows:
            b5_s = float(np.mean([x["sent_macro_f1"] for x in b5_rows]))
            b5_e = float(np.mean([x["emo_macro_f1"] for x in b5_rows]))
            b6_on = df[df["tools_mode"] == "on"]
            if not b6_on.empty:
                b6_s = float(b6_on["sent_macro_f1"].mean())
                b6_e = float(b6_on["emo_macro_f1"].mean())
                print(
                    f"\nDelta B6 (tools=on) vs Parent B5 ({args.split}): "
                    f"sent_macro_f1 {b6_s - b5_s:+.4f} | emo_macro_f1 {b6_e - b5_e:+.4f}"
                )

    print(f"\nRekap disimpan ke: {out_csv}")


if __name__ == "__main__":
    main()
