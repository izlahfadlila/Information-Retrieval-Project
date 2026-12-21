"""Ablation A5: `B6 without tool calling` vs `B6 with tool calling` pada parent B5 yang identik.

Satu variabel utama diubah: `tools_mode` (`off` vs `on`).
Metrik wajib:
- `tool_correctness_rate`
- `unsafe_call_rate`
- `budget_overrun_rate`
- End-task outcome: `sent_macro_f1`, `emo_macro_f1`, `emo_micro_f1`, `sent_ev_support`, `emo_ev_support`,
  `false_refusal_rate`, `avg_in_tok`, `avg_lat_ms`.

Contoh pemakaian:
  # Hemat waktu GPU: reuse hasil B5 sebagai `without_tools`, hanya jalankan B6 `with_tools`:
  python run_ablation_a5.py --split test --seeds 42 100 207 --reuse-b5 --adapter-dir adapters/b5_qwen25_3b_lora

  # Atau jalankan kedua varian fresh:
  python run_ablation_a5.py --split test --seeds 42 100 207 --adapter-dir adapters/b5_qwen25_3b_lora
"""

import argparse
from pathlib import Path

import pandas as pd
from peft import PeftModel

from evaluate_b4 import load_qrels
from evaluate_b6 import evaluate_b6_jsonl
from run_b3 import RERANKER_MODEL
from run_b4 import load_b4_components
from run_b6 import run_b6_experiment


def main():
    parser = argparse.ArgumentParser(description="Ablation A5: B6 without vs with tool calling (parent B5).")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--adapter-dir", default="adapters/b5_qwen25_3b_lora")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 207])
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-tool-calls", type=int, default=8)
    parser.add_argument("--reuse-b5", action="store_true", help="Reuse JSONL B5 di results/runs/ untuk varian without_tools.")
    parser.add_argument("--reranker", default=RERANKER_MODEL)
    parser.add_argument("--out-dir", default="experiments/a5")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)

    adapter_path = Path(args.adapter_dir)
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Adapter B5 tidak ditemukan di {adapter_path}. Jalankan di mesin GPU yang menyimpan adapter B5."
        )

    components = load_b4_components(args.reranker)
    print(f"Loading parent B5 LoRA adapter from: {adapter_path} ...")
    components["model"] = PeftModel.from_pretrained(components["model"], str(adapter_path))
    components["model"].eval()

    rows: list[dict] = []

    # 1. Varian without_tools (reuse B5 atau jalankan fresh)
    if args.reuse_b5:
        off_files = sorted(Path("results/runs").glob(f"B5_{args.split}_*_seed*.jsonl"))
        if not off_files:
            raise FileNotFoundError(f"Tidak ada file B5_{args.split}_*_seed*.jsonl di results/runs/ untuk --reuse-b5.")
    else:
        off_files = run_b6_experiment(
            components=components,
            split=args.split,
            seeds=args.seeds,
            tools_mode="off",
            parent_config="B5",
            adapter_path=str(adapter_path),
            max_retries=args.max_retries,
            max_tool_calls=args.max_tool_calls,
            out_dir=out_dir,
            prefix_override=f"a5_{args.split}_without_tools",
        )

    for p in off_files:
        r = evaluate_b6_jsonl(p, qrels)
        if r is not None:
            r["ablation_variant"] = "without_tools"
            r["tools_mode"] = "off"
            rows.append(r)

    # 2. Varian with_tools (B6 full)
    on_files = run_b6_experiment(
        components=components,
        split=args.split,
        seeds=args.seeds,
        tools_mode="on",
        parent_config="B5",
        adapter_path=str(adapter_path),
        max_retries=args.max_retries,
        max_tool_calls=args.max_tool_calls,
        out_dir=out_dir,
        prefix_override=f"a5_{args.split}_with_tools",
    )
    for p in on_files:
        r = evaluate_b6_jsonl(p, qrels)
        if r is not None:
            r["ablation_variant"] = "with_tools"
            r["tools_mode"] = "on"
            rows.append(r)

    df = pd.DataFrame(rows)
    out_csv = out_dir / "a5_summary.csv"
    df.to_csv(out_csv, index=False)

    off_df = df[df["ablation_variant"] == "without_tools"]
    on_df = df[df["ablation_variant"] == "with_tools"]

    cmp_cols = [
        "parse_rate", "sent_macro_f1", "emo_macro_f1", "emo_micro_f1",
        "sent_ev_support", "emo_ev_support", "false_refusal_rate",
        "avg_tool_calls", "tool_correctness_rate", "unsafe_call_rate",
        "budget_overrun_rate", "avg_in_tok", "avg_lat_ms",
    ]
    md = [
        f"# Ablation A5 Summary (`{args.split}`, parent=B5)",
        "",
        "| Metrik | without_tools mean±std | with_tools (B6) mean±std | Delta (on - off) |",
        "| --- | --- | --- | --- |",
    ]
    for c in cmp_cols:
        m0, s0 = float(off_df[c].mean()), float(off_df[c].std(ddof=0))
        m1, s1 = float(on_df[c].mean()), float(on_df[c].std(ddof=0))
        md.append(f"| `{c}` | {m0:.4f} ± {s0:.4f} | {m1:.4f} ± {s1:.4f} | {m1 - m0:+.4f} |")

    out_md = out_dir / "a5_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nRekap A5 disimpan ke: {out_csv} & {out_md}")


if __name__ == "__main__":
    main()
