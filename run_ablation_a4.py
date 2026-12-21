"""Ablation A4 pada parent B4: `no-adapter` (B4) vs `LoRA/QLoRA` (B5).

Satu variabel utama diubah: pemasangan LoRA adapter (`no_adapter` vs `lora`).
Base model, retrieval, index, planner, verifier, retry budget, dan prompt identik.

Mengukur & menyimpan:
- Gain: delta sent_macro_f1, emo_macro_f1, emo_micro_f1, per-class F1 (joy/sadness/anger/disgust/fear),
  sent_ev_support, emo_ev_support, abstain_rate_emo, unsupported_claims_rate, false_refusal_rate.
- Overfit: ringkasan `train_loss` vs `eval_loss` per epoch dari `training_logs.json`
  serta selisih F1 `val` vs `test` (jika hasil `val` tersedia).
- Resource: trainable_percent, adapter_size_mb, elapsed_seconds, peak_vram_mb,
  serta rata-rata token & latensi inferensi.
- OOD / Hard-slice: perbandingan slice `easy`, `multi_hop`, `conflict`, `no_evidence`,
  ditambah subset proxy OOD (`long_review_gt25w`, `code_mixed_en`, `hard_combined`).

Contoh pemakaian (bandingkan hasil B4 & B5 yang sudah dijalankan — hemat GPU!):
  python run_ablation_a4.py --split test --adapter-dir adapters/b5_qwen25_3b_lora

Atau jalankan kedua varian fresh sekaligus:
  python run_ablation_a4.py --split test --adapter-dir adapters/b5_qwen25_3b_lora --run-fresh --seeds 42 100 207
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from peft import PeftModel
from sklearn.metrics import f1_score

from evaluate_b4 import EMOTION_CLASSES, SENTIMENT_CLASSES, evaluate_b4_jsonl, load_qrels
from run_b3 import RERANKER_MODEL
from run_b4 import load_b4_components, run_b4_experiment

EN_CODE_MIX_WORDS = {
    "good", "bad", "best", "worst", "nice", "love", "fast", "slow", "recommended",
    "seller", "product", "original", "fake", "response", "service", "work", "working",
    "broken", "error", "ok", "okay", "not", "no", "very", "thank", "thanks", "repeat",
    "order", "delivery", "packing", "quality", "price", "worth", "disappointed",
}


def is_code_mixed(text: str) -> bool:
    toks = set(re.findall(r"[a-z]+", str(text).lower()))
    return len(toks & EN_CODE_MIX_WORDS) >= 1


def compute_ood_metrics(jsonl_path: Path, variant: str) -> list[dict]:
    records = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    subsets = {
        "long_review_gt25w": [r for r in records if len(str(r.get("text", "")).split()) > 25],
        "code_mixed_en": [r for r in records if is_code_mixed(r.get("text", ""))],
        "conflict_or_no_ev": [r for r in records if r.get("query_slice") in {"conflict", "no_evidence"}],
        "hard_combined_ood": [
            r
            for r in records
            if r.get("query_slice") in {"multi_hop", "conflict", "no_evidence"}
            or len(str(r.get("text", "")).split()) > 25
            or is_code_mixed(r.get("text", ""))
        ],
    }

    rows = []
    seed = records[0].get("seed", 0) if records else 0
    for name, recs in subsets.items():
        if not recs:
            continue
        yt_s = [str(x.get("gold_sentimen", "")).strip().lower() for x in recs]
        yt_e = [
            [1 if c in {e.strip() for e in str(x.get("gold_emosi", "")).strip().lower().split(",") if e.strip()} else 0 for c in EMOTION_CLASSES]
            for x in recs
        ]
        yp_s, yp_e = [], []
        for x in recs:
            p = x.get("parsed") if x.get("parse_ok") else None
            if p:
                ps = str(p.get("sentimen", "")).strip().lower()
                pe = {str(e).strip().lower() for e in (p.get("emosi") or [])}
                yp_s.append(ps)
                yp_e.append([1 if c in pe else 0 for c in EMOTION_CLASSES])
            else:
                yp_s.append("__parse_error__")
                yp_e.append([0] * len(EMOTION_CLASSES))

        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "ood_subset": name,
                "n": len(recs),
                "sent_macro_f1": round(float(f1_score(yt_s, yp_s, labels=SENTIMENT_CLASSES, average="macro", zero_division=0)), 4),
                "emo_macro_f1": round(float(f1_score(yt_e, yp_e, average="macro", zero_division=0)), 4),
                "emo_micro_f1": round(float(f1_score(yt_e, yp_e, average="micro", zero_division=0)), 4),
            }
        )
    return rows


def agg_mean(df: pd.DataFrame, col: str) -> float:
    return float(df[col].mean()) if (not df.empty and col in df.columns) else 0.0


def main():
    parser = argparse.ArgumentParser(description="Ablation A4: no-adapter (B4) vs LoRA (B5).")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--adapter-dir", default="adapters/b5_qwen25_3b_lora")
    parser.add_argument("--b4-pattern", default="", help="Glob di results/runs/ untuk B4.")
    parser.add_argument("--b5-pattern", default="", help="Glob di results/runs/ untuk B5.")
    parser.add_argument("--run-fresh", action="store_true", help="Jalankan inferensi B4 dan B5 ulang dari awal.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 207])
    parser.add_argument("--reranker", default=RERANKER_MODEL)
    parser.add_argument("--out-dir", default="experiments/a4")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = Path("benchmark/qrels_val.tsv" if args.split == "val" else "benchmark/qrels.tsv")
    qrels = load_qrels(qrels_path)

    if args.run_fresh:
        adapter_path = Path(args.adapter_dir)
        if not (adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(f"Adapter tidak ditemukan di {adapter_path}")
        components = load_b4_components(args.reranker)
        b4_files = run_b4_experiment(
            components=components,
            split=args.split,
            seeds=args.seeds,
            policy_mode="adaptive",
            verifier_mode="on",
            max_retries=2,
            out_dir=out_dir,
            prefix_override=f"a4_{args.split}_no_adapter",
            config_id="B4",
        )
        components["model"] = PeftModel.from_pretrained(components["model"], str(adapter_path))
        components["model"].eval()
        b5_files = run_b4_experiment(
            components=components,
            split=args.split,
            seeds=args.seeds,
            policy_mode="adaptive",
            verifier_mode="on",
            max_retries=2,
            out_dir=out_dir,
            prefix_override=f"a4_{args.split}_lora",
            config_id="B5",
            adapter_path=str(adapter_path),
        )
    else:
        b4_pat = args.b4_pattern or f"B4_{args.split}_*_seed*.jsonl"
        b5_pat = args.b5_pattern or f"B5_{args.split}_*_seed*.jsonl"
        b4_files = sorted(Path("results/runs").glob(b4_pat))
        b5_files = sorted(Path("results/runs").glob(b5_pat))
        if not b4_files or not b5_files:
            raise FileNotFoundError(
                f"File JSONL belum lengkap di results/runs/ (B4={len(b4_files)}, B5={len(b5_files)}). "
                "Jalankan run_b5.py terlebih dahulu atau pakai --run-fresh."
            )

    sum_rows, slice_rows, ood_rows = [], [], []
    for variant, files in (("no_adapter_B4", b4_files), ("lora_B5", b5_files)):
        for f in files:
            row, srows = evaluate_b4_jsonl(f, qrels)
            if row is not None:
                row["ablation_variant"] = variant
                sum_rows.append(row)
                for sr in srows:
                    sr["ablation_variant"] = variant
                    slice_rows.append(sr)
            ood_rows.extend(compute_ood_metrics(f, variant))

    df = pd.DataFrame(sum_rows)
    sl_df = pd.DataFrame(slice_rows)
    ood_df = pd.DataFrame(ood_rows)

    df.to_csv(out_dir / "a4_summary.csv", index=False)
    sl_df.to_csv(out_dir / "a4_slices.csv", index=False)
    ood_df.to_csv(out_dir / "a4_ood.csv", index=False)

    b4_df = df[df["ablation_variant"] == "no_adapter_B4"]
    b5_df = df[df["ablation_variant"] == "lora_B5"]

    metrics_cmp = [
        "parse_rate", "sent_macro_f1", "emo_macro_f1", "emo_micro_f1",
        "f1_joy", "f1_sadness", "f1_anger", "f1_disgust", "f1_fear",
        "sent_ev_support", "emo_ev_support", "abstain_rate_emo",
        "unsupported_claims_rate", "false_refusal_rate", "avg_in_tok", "avg_lat_ms",
    ]
    md = [
        f"# Ablation A4 Summary (`{args.split}`, parent=B4 adaptive/ver=on/r=2)",
        "",
        "| Metrik | no_adapter (B4) mean±std | LoRA (B5) mean±std | Delta (B5 - B4) |",
        "| --- | --- | --- | --- |",
    ]
    for m in metrics_cmp:
        m4, s4 = float(b4_df[m].mean()), float(b4_df[m].std(ddof=0))
        m5, s5 = float(b5_df[m].mean()), float(b5_df[m].std(ddof=0))
        md.append(f"| `{m}` | {m4:.4f} ± {s4:.4f} | {m5:.4f} ± {s5:.4f} | {m5 - m4:+.4f} |")

    # Overfit & Resource audit dari training_logs.json
    logs_path = Path(args.adapter_dir) / "training_logs.json"
    if logs_path.exists():
        tlog = json.loads(logs_path.read_text(encoding="utf-8"))
        md += [
            "",
            "## Resource & Overfit Audit (`training_logs.json`)",
            "",
            f"- Method: `{tlog.get('method')}` (`dtype={tlog.get('dtype')}`)",
            f"- Trainable params: `{tlog.get('trainable_params')}` / `{tlog.get('total_params')}` (`{tlog.get('trainable_percent')}%`)",
            f"- Adapter size: `{tlog.get('adapter_size_mb')} MB`",
            f"- Training time: `{tlog.get('elapsed_seconds')} s`",
            f"- Peak VRAM: `{tlog.get('peak_vram_mb')} MB`",
            f"- Best eval_loss: `{tlog.get('best_eval_loss')}` (checkpoint: `{tlog.get('best_model_checkpoint')}`)",
            "",
            "| epoch | train_loss | eval_loss | overfit_gap |",
            "| --- | --- | --- | --- |",
        ]
        for c in tlog.get("epoch_curves", []):
            md.append(f"| {c.get('epoch')} | {c.get('train_loss')} | {c.get('eval_loss')} | {c.get('overfit_gap')} |")

    # Cek gap val vs test untuk B5 jika val JSONL tersedia
    val_b5 = sorted(Path("results/runs").glob("B5_val_*_seed*.jsonl"))
    if args.split == "test" and val_b5:
        v_qrels = load_qrels(Path("benchmark/qrels_val.tsv"))
        v_rows = [evaluate_b4_jsonl(p, v_qrels)[0] for p in val_b5]
        v_rows = [x for x in v_rows if x is not None]
        if v_rows:
            v_sent = float(np.mean([x["sent_macro_f1"] for x in v_rows]))
            v_emo = float(np.mean([x["emo_macro_f1"] for x in v_rows]))
            t_sent = agg_mean(b5_df, "sent_macro_f1")
            t_emo = agg_mean(b5_df, "emo_macro_f1")
            md += [
                "",
                "## Generalization Gap (`val` vs `test` B5)",
                "",
                f"- `sent_macro_f1`: val=`{v_sent:.4f}`, test=`{t_sent:.4f}`, gap=`{v_sent - t_sent:+.4f}`",
                f"- `emo_macro_f1`: val=`{v_emo:.4f}`, test=`{t_emo:.4f}`, gap=`{v_emo - t_emo:+.4f}`",
            ]

    if not ood_df.empty:
        md += [
            "",
            "## OOD / Hard-Subset Breakdown (mean across seeds)",
            "",
            "| ood_subset | n | B4 sent_f1 | B5 sent_f1 | B4 emo_f1 | B5 emo_f1 | Delta emo_f1 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for sub_name in ood_df["ood_subset"].unique():
            o4 = ood_df[(ood_df["ood_subset"] == sub_name) & (ood_df["variant"] == "no_adapter_B4")]
            o5 = ood_df[(ood_df["ood_subset"] == sub_name) & (ood_df["variant"] == "lora_B5")]
            if not o4.empty and not o5.empty:
                md.append(
                    f"| `{sub_name}` | {int(o4['n'].iloc[0])} | "
                    f"{o4['sent_macro_f1'].mean():.4f} | {o5['sent_macro_f1'].mean():.4f} | "
                    f"{o4['emo_macro_f1'].mean():.4f} | {o5['emo_macro_f1'].mean():.4f} | "
                    f"{o5['emo_macro_f1'].mean() - o4['emo_macro_f1'].mean():+.4f} |"
                )

    out_md = out_dir / "a4_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nRekap A4 disimpan ke: {out_dir / 'a4_summary.csv'}, {out_dir / 'a4_ood.csv'}, {out_md}")


if __name__ == "__main__":
    main()
