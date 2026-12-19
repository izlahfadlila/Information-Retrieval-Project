"""Cek dan drop baris duplikat persis berdasarkan kolom 'Ulasan' (keep='first'),
tampilkan distribusi baris yang di-drop per label, dan simpan ke file CSV baru.
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Deduplikasi berdasarkan kolom Ulasan.")
    parser.add_argument(
        "--input",
        default="backup blm dikurangin_merged_emotion_gemini_qwen_fixxx.csv",
        help="File CSV input.",
    )
    parser.add_argument(
        "--output",
        default="backup_merged_emotion_gemini_qwen_fixxx_dedup.csv",
        help="File CSV output tanpa duplikat Ulasan.",
    )
    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string", "label": "string"},
    )

    dup_mask = df["Ulasan"].duplicated(keep="first")
    dropped_df = df[dup_mask].copy()
    dedup_df = df[~dup_mask].copy().reset_index(drop=True)

    dedup_df.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"File input           : {args.input}")
    print(f"Kolom                : {list(df.columns)}")
    print(f"Total baris awal     : {len(df)}")
    print(f"Jumlah baris di-drop : {len(dropped_df)}")
    print(f"Total baris akhir    : {len(dedup_df)}")

    label_cols = [c for c in ("sentimen", "label", "emosi", "emosi_gemini", "emosi_qwen") if c in df.columns]
    for col in label_cols:
        print(f"\nDistribusi baris yang di-drop berdasarkan {col}:")
        print(dropped_df[col].value_counts().to_string())

    for col in label_cols:
        print(f"\nDistribusi {col} setelah dedup:")
        print(dedup_df[col].value_counts().to_string())

    print(f"\nFile baru disimpan ke: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
