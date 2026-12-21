"""Siapkan dataset Supervised Fine-Tuning (SFT) untuk B5 (LoRA pada Qwen2.5-3B-Instruct).

Prinsip anti-leakage & kesetaraan dengan B4:
1. HANYA membaca `data/splits/train.csv` dan `data/splits/val.csv` (`test.csv` TIDAK disentuh).
2. Bobot kelas (`sample_weight`) dihitung HANYA dari distribusi emosi `train.csv`
   menggunakan square-root inverse-frequency yang dinormalisasi ke mean = 1.0.
   (`val_sft.jsonl` memakai `sample_weight = 1.0` agar `eval_loss` tidak bias.)
3. Format prompt & target JSON mengikuti kontrak output B4 secara identik:
   - `evidence_sentiment` & `evidence_emotion` adalah substring verbatim tanpa tanda kutip tambahan.
   - Contoh referensi opsional di dalam prompt (mode `--with-examples`) diambil HANYA dari
     `train.csv` dan WAJIB mengecualikan baris itu sendiri (`exclude self`).

Output di `data/sft/`:
- `train_sft.jsonl`
- `val_sft.jsonl`
- `class_weights.json`
- `sft_manifest.json`

Contoh pemakaian:
  python prepare_sft_dataset.py
  python prepare_sft_dataset.py --weight-mode sqrt_norm --n-examples 0
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from llm_utils import strip_outer_quotes
from run_b4 import classify_query_slice

EMOTION_CLASSES = ["joy", "sadness", "anger", "disgust", "fear"]

COMPACT_POLICY_TEXT = """Ringkasan Label Policy v1.0 (single-label tertutup):
- sentimen: "positive" (memuji, puas, sesuai pesanan, terima kasih tanpa keluhan utama), "negative" (rusak, tidak berfungsi, palsu/KW, kecewa, mengeluh penjual/kurir), atau "abstain" (tanpa polaritas/pertanyaan murni/teks rusak).
- emosi dominan (tepat 1 jika sentimen bukan abstain):
  * joy: senang, puas, bangga, kagum, antusias, terima kasih, berharap positif.
  * sadness: kecewa, menyesal, sedih, tidak sesuai ekspektasi tanpa kemarahan keras ke agen.
  * anger: marah, kesal, menyalahkan penjual/kurir, menuding penipuan/respon buruk.
  * disgust: muak, jijik, menilai kualitas sangat buruk/kotor/karatan/cacat/tidak layak.
  * fear: cemas, takut, khawatir, ragu keaslian (ori/KW), potensi bahaya/rusak/trauma.
- Aturan dominansi: utamakan isi verbal & klausa setelah konjungsi kontras (tapi/namun/padahal); negasi membalik polaritas; jika sentimen="abstain" maka emosi WAJIB []."""

EMO_RATIONALE_TEMPLATES = {
    "joy": "Ulasan menunjukkan kepuasan/afek positif berdasarkan kutipan '{ev_e}' sesuai pedoman joy (v1.0).",
    "sadness": "Ulasan menunjukkan kekecewaan/afek negatif berdasarkan kutipan '{ev_e}' sesuai pedoman sadness (v1.0).",
    "anger": "Ulasan menunjukkan kekesalan/kemarahan berdasarkan kutipan '{ev_e}' sesuai pedoman anger (v1.0).",
    "disgust": "Ulasan menunjukkan penolakan terhadap kualitas buruk berdasarkan kutipan '{ev_e}' sesuai pedoman disgust (v1.0).",
    "fear": "Ulasan menunjukkan kekhawatiran/kecemasan berdasarkan kutipan '{ev_e}' sesuai pedoman fear (v1.0).",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_class_weights(train_df: pd.DataFrame, mode: str = "sqrt_norm") -> tuple[dict[str, float], dict[str, int]]:
    """Hitung bobot kelas emosi dari train_df saja.

    mode:
    - `none`: semua bobot 1.0
    - `sqrt_norm`: sqrt(N / (K * n_c)), dinormalisasi sehingga rata-rata tertimbang sampel = 1.0
    - `raw_inv`: N / (K * n_c) tanpa dampening (berisiko tidak stabil untuk kelas sangat kecil)
    """
    counts = Counter(str(e).strip().lower() for e in train_df["emosi"])
    n_total = sum(counts.get(c, 0) for c in EMOTION_CLASSES)
    k = len(EMOTION_CLASSES)

    if mode == "none":
        return {c: 1.0 for c in EMOTION_CLASSES}, {c: counts.get(c, 0) for c in EMOTION_CLASSES}

    raw = {}
    for c in EMOTION_CLASSES:
        nc = max(1, counts.get(c, 0))
        base = n_total / (k * nc)
        raw[c] = math.sqrt(base) if mode == "sqrt_norm" else base

    if mode == "sqrt_norm":
        weighted_mean = sum(raw[c] * counts.get(c, 0) for c in EMOTION_CLASSES) / max(1, n_total)
        weights = {c: round(raw[c] / weighted_mean, 4) for c in EMOTION_CLASSES}
    else:
        weights = {c: round(raw[c], 4) for c in EMOTION_CLASSES}

    return weights, {c: counts.get(c, 0) for c in EMOTION_CLASSES}


def build_prompt(review_text: str, slice_name: str, examples_block: str = "") -> str:
    ex_section = ""
    if examples_block:
        ex_section = f"\n\n=== CONTOH REFERENSI (TRAIN SPLIT) ===\n{examples_block}"

    return f"""Anda adalah analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Info planner: slice=`{slice_name}`.
Gunakan pedoman berikut untuk menentukan sentimen, emosi dominan (single-label), dan bukti kutipan teks:

=== PEDOMAN LABEL POLICY ===
{COMPACT_POLICY_TEXT}{ex_section}
=== AKHIR KONTEKS ===

Aturan output:
1. `sentimen`: HANYA pilih salah satu dari "positive", "negative", atau "abstain".
2. `emosi`: JSON array `[...]` berisi TEPAT 1 emosi dominan dari: "joy", "sadness", "anger", "disgust", "fear" (single-label, bukan lebih dari 1), atau `[]` jika emosi abstain. Jika `sentimen` = "abstain", `emosi` WAJIB `[]`.
3. `sentiment_evidence`: string kutipan persis dari teks ulasan, TANPA tanda kutip tambahan di dalam string.
4. `emotion_evidence`: JSON array `[...]` berisi KUTIPAN PERSIS dari teks ulasan yang mendukung emosi, TANPA tanda kutip tambahan di dalam string (BUKAN nama label seperti "sadness").
5. `rationale`: alasan singkat (1-2 kalimat) yang mengacu pada bukti teks dan pedoman.
6. `guideline_version`: "v1.0".
7. `abstain_reason`: null jika tidak abstain, atau string alasan jika abstain.
8. Keluarkan HANYA satu objek JSON valid tanpa teks tambahan.

Ulasan: {review_text}
Output JSON:"""


def pick_label_balanced_examples(train_df: pd.DataFrame, exclude_id: str, seed: int) -> str:
    """Ambil maksimal 1 contoh pendek per emosi dari train_df dengan mengecualikan exclude_id."""
    blocks = []
    for i, emo in enumerate(EMOTION_CLASSES):
        sub = train_df[(train_df["emosi"].str.lower() == emo) & (train_df["instance_id"].astype(str) != exclude_id)]
        if sub.empty:
            continue
        short_sub = sub[sub["Ulasan"].str.len() <= 140]
        pool = short_sub if not short_sub.empty else sub
        row = pool.sample(n=1, random_state=seed + i).iloc[0]
        blocks.append(
            f"- Ulasan: {row['Ulasan']} -> sentimen={row['sentimen']}, emosi=[{row['emosi']}], "
            f"sentiment_evidence={strip_outer_quotes(row['evidence_sentiment'])}, "
            f"emotion_evidence=[{strip_outer_quotes(row['evidence_emotion'])}]"
        )
    return "\n".join(blocks)


def row_to_completion(row: pd.Series) -> dict:
    sent = str(row["sentimen"]).strip().lower()
    emo = str(row["emosi"]).strip().lower()
    ev_s = strip_outer_quotes(str(row.get("evidence_sentiment", "")).strip())
    ev_e = strip_outer_quotes(str(row.get("evidence_emotion", "")).strip())

    # Pastikan evidence tetap terisi rapi sesuai teks ulasan
    if not ev_s:
        ev_s = str(row["Ulasan"]).strip()[:80]
    if not ev_e:
        ev_e = ev_s

    rationale = EMO_RATIONALE_TEMPLATES.get(
        emo,
        f"Ulasan mengarah ke sentimen {sent} berdasarkan bukti '{ev_s}' sesuai pedoman v1.0.",
    ).format(ev_e=ev_e[:80])

    return {
        "sentimen": sent,
        "emosi": [emo] if emo in EMOTION_CLASSES else [],
        "sentiment_evidence": ev_s,
        "emotion_evidence": [ev_e] if emo in EMOTION_CLASSES else [],
        "rationale": rationale,
        "guideline_version": "v1.0",
        "abstain_reason": None,
    }


def write_split_jsonl(
    df: pd.DataFrame,
    out_path: Path,
    weights: dict[str, float],
    is_train: bool,
    train_pool_df: pd.DataFrame,
    with_examples: bool,
    seed: int,
) -> int:
    count = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, row in df.iterrows():
            instance_id = str(row.get("instance_id", idx))
            ulasan = str(row["Ulasan"]).strip()
            sent = str(row["sentimen"]).strip().lower()
            emo = str(row["emosi"]).strip().lower()
            slice_name = classify_query_slice(ulasan)

            ex_block = (
                pick_label_balanced_examples(train_pool_df, exclude_id=instance_id, seed=seed + idx)
                if with_examples
                else ""
            )
            prompt = build_prompt(ulasan, slice_name=slice_name, examples_block=ex_block)
            completion_obj = row_to_completion(row)
            completion = json.dumps(completion_obj, ensure_ascii=False)
            weight = float(weights.get(emo, 1.0)) if is_train else 1.0

            rec = {
                "instance_id": instance_id,
                "split": "train" if is_train else "val",
                "sentimen": sent,
                "emosi": emo,
                "query_slice": slice_name,
                "sample_weight": weight,
                "prompt": prompt,
                "completion": completion,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Buat dataset SFT bebas leakage untuk B5 LoRA.")
    parser.add_argument("--train-csv", default="data/splits/train.csv")
    parser.add_argument("--val-csv", default="data/splits/val.csv")
    parser.add_argument("--out-dir", default="data/sft")
    parser.add_argument("--weight-mode", choices=["sqrt_norm", "raw_inv", "none"], default="sqrt_norm")
    parser.add_argument("--with-examples", action="store_true", help="Sertakan 1 contoh train seimbang per kelas (exclude self).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = Path(args.train_csv)
    val_path = Path(args.val_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path, encoding="utf-8-sig", keep_default_na=False)
    val_df = pd.read_csv(val_path, encoding="utf-8-sig", keep_default_na=False)

    # Guard anti-leakage: pastikan tidak ada overlap instance_id antara train dan val
    overlap = set(train_df["instance_id"].astype(str)) & set(val_df["instance_id"].astype(str))
    if overlap:
        raise ValueError(f"Leakage terdeteksi! Overlap instance_id train/val: {sorted(overlap)[:5]}")

    weights, counts = compute_class_weights(train_df, mode=args.weight_mode)
    weights_path = out_dir / "class_weights.json"
    weights_path.write_text(
        json.dumps(
            {
                "mode": args.weight_mode,
                "source_split": str(train_path),
                "total_train_rows": int(len(train_df)),
                "class_counts": counts,
                "class_weights": weights,
                "weighted_mean_check": round(
                    sum(weights[c] * counts[c] for c in EMOTION_CLASSES) / max(1, len(train_df)), 6
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    train_out = out_dir / "train_sft.jsonl"
    val_out = out_dir / "val_sft.jsonl"
    n_train = write_split_jsonl(train_df, train_out, weights, True, train_df, args.with_examples, args.seed)
    n_val = write_split_jsonl(val_df, val_out, weights, False, train_df, args.with_examples, args.seed + 1000)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "weight_mode": args.weight_mode,
        "with_examples": bool(args.with_examples),
        "test_split_used": False,
        "train_rows": n_train,
        "val_rows": n_val,
        "class_counts": counts,
        "class_weights": weights,
        "sha256": {
            str(train_path): sha256_file(train_path),
            str(val_path): sha256_file(val_path),
            str(train_out): sha256_file(train_out),
            str(val_out): sha256_file(val_out),
            str(weights_path): sha256_file(weights_path),
        },
    }
    manifest_path = out_dir / "sft_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== SFT Dataset Siap ({out_dir}) ===")
    print(f"  train_sft.jsonl : {n_train} baris")
    print(f"  val_sft.jsonl   : {n_val} baris")
    print(f"  weight_mode     : {args.weight_mode}")
    print(f"  class_counts    : {counts}")
    print(f"  class_weights   : {weights}")
    print(f"  manifest        : {manifest_path}")


if __name__ == "__main__":
    main()
