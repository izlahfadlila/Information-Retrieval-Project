"""Ablation A6 pada B4: `fixed` vs `adaptive` retrieval policy.

Satu variabel utama diubah: kebijakan retrieval (`fixed` vs `adaptive`).
Verifier (`on`), bounded repair (`1`), max_retries (`2`), base model, dan korpus identik.

Metrik utama yang dilaporkan:
- Kualitas per slice: `easy`, `multi_hop`, `conflict`, `no_evidence`
- Biaya per kualitas: `tokens_per_emo_f1`, `latency_ms_per_emo_f1`

Contoh pemakaian:
  python run_ablation_a6.py --split val --seeds 42
  python run_ablation_a6.py --split test --seeds 42 100 207
"""

import argparse
from pathlib import Path

import pandas as pd

from evaluate_b4 import evaluate_b4_jsonl, load_qrels
from run_b3 import RERANKER_MODEL
from run_b4 import load_b4_components, run_b4_experiment


def main():
    parser = argparse.ArgumentParser(description="Ablation A6: fixed vs adaptive retrieval policy pada B4.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--suff-threshold", type=float, default=0.55)
    parser.add_argument("--abstain-threshold", type=float, default=0.40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--reranker", default=RERANKER_MODEL)
    parser.add_argument("--out-dir", default="experiments/a6")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)

    components = load_b4_components(args.reranker)
    summary_rows: list[dict] = []
    slice_rows: list[dict] = []

    for pol_mode in ("fixed", "adaptive"):
        prefix = f"a6_{args.split}_{pol_mode}_r{args.max_retries}"
        paths = run_b4_experiment(
            components=components,
            split=args.split,
            seeds=args.seeds,
            policy_mode=pol_mode,
            verifier_mode="on",
            max_retries=args.max_retries,
            max_repairs=args.max_repairs,
            suff_threshold=args.suff_threshold,
            abstain_threshold=args.abstain_threshold,
            out_dir=out_dir,
            prefix_override=prefix,
        )
        for p in paths:
            row, srows = evaluate_b4_jsonl(p, qrels)
            if row is not None:
                summary_rows.append(row)
                slice_rows.extend(srows)

    df = pd.DataFrame(summary_rows)
    out_csv = out_dir / "a6_summary.csv"
    df.to_csv(out_csv, index=False)

    sl_df = pd.DataFrame(slice_rows)
    sl_csv = out_dir / "a6_slices.csv"
    sl_df.to_csv(sl_csv, index=False)

    md_cols = [
        "policy_mode", "seed", "sent_macro_f1", "emo_macro_f1",
        "unsupported_claims_rate", "false_refusal_rate",
        "retry_rate", "avg_llm_calls", "total_tokens",
        "tokens_per_emo_f1", "latency_ms_per_emo_f1", "avg_lat_ms",
    ]
    md_lines = [
        f"# Ablation A6 Summary (`{args.split}`, max_retries={args.max_retries})",
        "",
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join(["---"] * len(md_cols)) + " |",
    ]
    for _, r in df.iterrows():
        vals = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in md_cols]
        md_lines.append("| " + " | ".join(vals) + " |")

    if not sl_df.empty:
        md_lines += [
            "",
            "## Breakdown per Slice",
            "",
            "| policy_mode | seed | slice | n | sent_macro_f1 | emo_macro_f1 | unsupported_claims_rate | false_refusal_rate | avg_retry_count | avg_tokens | avg_lat_ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in sl_df.iterrows():
            md_lines.append(
                f"| {r['policy_mode']} | {r['seed']} | {r['slice']} | {r['n']} | "
                f"{r['sent_macro_f1']:.4f} | {r['emo_macro_f1']:.4f} | "
                f"{r['unsupported_claims_rate']:.4f} | {r['false_refusal_rate']:.4f} | "
                f"{r['avg_retry_count']:.2f} | {r['avg_tokens']:.1f} | {r['avg_lat_ms']:.1f} |"
            )

    out_md = out_dir / "a6_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== Ablation A6 Summary ===")
    print(df[md_cols].to_string(index=False))
    print(f"\nRekap disimpan ke: {out_csv}, {sl_csv} & {out_md}")


if __name__ == "__main__":
    main()
