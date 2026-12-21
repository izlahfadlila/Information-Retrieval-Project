"""Ablation A3 pada B4: `no-verifier` vs `independent verifier + bounded repair`.

Satu variabel utama diubah: verifier + bounded repair (`off` vs `on`).
Retrieval policy (`adaptive`), max_retries (`2`), base model, dan korpus identik.

Metrik utama yang dilaporkan:
- unsupported_claims_rate
- false_refusal_rate
- sent_ev_support, emo_ev_support
- sent_macro_f1, emo_macro_f1
- retry_improved / retry_degraded, avg_llm_calls, total_tokens, avg_lat_ms

Contoh pemakaian:
  python run_ablation_a3.py --split val --seeds 42
  python run_ablation_a3.py --split test --seeds 42 100 207
"""

import argparse
from pathlib import Path

import pandas as pd

from evaluate_b4 import evaluate_b4_jsonl, load_qrels
from run_b3 import RERANKER_MODEL
from run_b4 import load_b4_components, run_b4_experiment


def main():
    parser = argparse.ArgumentParser(description="Ablation A3: no-verifier vs verifier + bounded repair pada B4.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--suff-threshold", type=float, default=0.55)
    parser.add_argument("--abstain-threshold", type=float, default=0.40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--reranker", default=RERANKER_MODEL)
    parser.add_argument("--out-dir", default="experiments/a3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)

    components = load_b4_components(args.reranker)
    summary_rows: list[dict] = []

    for ver_mode in ("off", "on"):
        prefix = f"a3_{args.split}_ver{ver_mode}_r{args.max_retries}"
        paths = run_b4_experiment(
            components=components,
            split=args.split,
            seeds=args.seeds,
            policy_mode="adaptive",
            verifier_mode=ver_mode,
            max_retries=args.max_retries,
            max_repairs=args.max_repairs if ver_mode == "on" else 0,
            suff_threshold=args.suff_threshold,
            abstain_threshold=args.abstain_threshold,
            out_dir=out_dir,
            prefix_override=prefix,
        )
        for p in paths:
            row, _ = evaluate_b4_jsonl(p, qrels)
            if row is not None:
                row["ablation_variant"] = "no_verifier" if ver_mode == "off" else "verifier_plus_repair"
                summary_rows.append(row)

    df = pd.DataFrame(summary_rows)
    out_csv = out_dir / "a3_summary.csv"
    df.to_csv(out_csv, index=False)

    md_cols = [
        "ablation_variant", "seed", "parse_rate", "sent_macro_f1", "emo_macro_f1",
        "unsupported_claims_rate", "false_refusal_rate", "sent_ev_support", "emo_ev_support",
        "retry_improved", "retry_degraded", "avg_llm_calls", "total_tokens", "avg_lat_ms",
    ]
    md_lines = [
        f"# Ablation A3 Summary (`{args.split}`, max_retries={args.max_retries})",
        "",
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join(["---"] * len(md_cols)) + " |",
    ]
    for _, r in df.iterrows():
        vals = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in md_cols]
        md_lines.append("| " + " | ".join(vals) + " |")

    out_md = out_dir / "a3_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== Ablation A3 Summary ===")
    print(df[md_cols].to_string(index=False))
    print(f"\nRekap disimpan ke: {out_csv} & {out_md}")


if __name__ == "__main__":
    main()
