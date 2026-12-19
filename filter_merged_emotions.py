"""Filter merged_emotion_gemini_qwen.csv:
- Pertahankan semua baris dengan is_agree == True.
- Jika is_agree == False:
  - Pertahankan baris jika salah satu/kedua emosi adalah 'disgust' atau 'fear'.
  - Drop baris jika kedua emosi hanya berasal dari 'joy', 'sadness', 'anger'.
- Urutkan baris is_agree == False (disgust/fear) di paling atas.
"""

import argparse
from pathlib import Path

import pandas as pd

KEEP_FALSE_EMOTIONS = {"disgust", "fear"}


def main():
    parser = argparse.ArgumentParser(
        description="Filter dan urutkan hasil merge emosi berdasarkan is_agree dan kategori emosi."
    )
    parser.add_argument(
        "--input",
        default="merged_emotion_gemini_qwen.csv",
        help="File CSV hasil merge (default: merged_emotion_gemini_qwen.csv).",
    )
    parser.add_argument(
        "--output",
        default="merged_emotion_gemini_qwen_filtered.csv",
        help="File CSV output hasil filter (default: merged_emotion_gemini_qwen_filtered.csv).",
    )
    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string", "label": "string"},
    )

    is_agree = df["is_agree"].astype(str).str.strip().str.lower().eq("true")
    e1 = df["emosi_gemini"].astype(str).str.strip().str.lower()
    e2 = df["emosi_qwen"].astype(str).str.strip().str.lower()

    has_disgust_or_fear = e1.isin(KEEP_FALSE_EMOTIONS) | e2.isin(KEEP_FALSE_EMOTIONS)
    keep_mask = is_agree | (~is_agree & has_disgust_or_fear)

    filtered = df[keep_mask].copy()
    # Taruh baris is_agree == False di urutan paling atas (False < True saat ascending=True).
    filtered["_sort_agree"] = is_agree[keep_mask].astype(int)
    filtered = filtered.sort_values("_sort_agree", kind="mergesort").drop(columns=["_sort_agree"])
    filtered = filtered.reset_index(drop=True)

    filtered.to_csv(args.output, index=False, encoding="utf-8-sig")

    total_awal = len(df)
    total_akhir = len(filtered)
    dropped = total_awal - total_akhir
    kept_false = int((~is_agree & has_disgust_or_fear).sum())
    kept_true = int(is_agree.sum())

    print(f"Total baris awal                : {total_awal}")
    print(f"Baris di-drop (False joy/sad/ang): {dropped}")
    print(f"Baris dipertahankan (False d/f) : {kept_false} (di urutan paling atas)")
    print(f"Baris dipertahankan (True)      : {kept_true}")
    print(f"Total baris akhir               : {total_akhir}")
    print(f"Output disimpan ke              : {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
