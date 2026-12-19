"""Merge hasil anotasi emosi dua model (Gemini & Qwen) dan hitung Cohen's Kappa."""

import argparse
from pathlib import Path

import pandas as pd

LABELS = ("joy", "sadness", "anger", "disgust", "fear")


def interpret_kappa(kappa: float) -> str:
    """Interpretasi nilai Cohen's Kappa menurut Landis & Koch (1977)."""
    if kappa < 0:
        return "Poor (kurang dari kebetulan)"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def cohens_kappa(y1: list[str], y2: list[str], labels: tuple[str, ...] = LABELS) -> tuple[float, float, float]:
    """Hitung Cohen's Kappa tanpa bergantung pada scikit-learn."""
    n = len(y1)
    if n == 0 or n != len(y2):
        raise ValueError("Panjang label kedua annotator harus sama dan tidak kosong.")

    agree = sum(1 for a, b in zip(y1, y2) if a == b)
    p_o = agree / n

    p_e = 0.0
    for label in labels:
        p1 = sum(1 for a in y1 if a == label) / n
        p2 = sum(1 for b in y2 if b == label) / n
        p_e += p1 * p2

    if p_e == 1.0:
        kappa = 1.0 if p_o == 1.0 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return kappa, p_o, p_e


def main():
    parser = argparse.ArgumentParser(
        description="Merge hasil anotasi Gemini & Qwen dan hitung Cohen's Kappa."
    )
    parser.add_argument(
        "--file1",
        default="emotion_annotation_gemini_gemini_3_5_flash_lite_member_1.csv",
        help="File CSV hasil anotasi pertama (default: Gemini).",
    )
    parser.add_argument(
        "--file2",
        default="emotion_annotation_groq_qwen_qwen3_8_27b_member_2.csv",
        help="File CSV hasil anotasi kedua (default: Qwen).",
    )
    parser.add_argument(
        "--out-merged",
        default="merged_emotion_gemini_qwen.csv",
        help="Path output CSV hasil merge.",
    )
    parser.add_argument(
        "--out-disagreements",
        default="disagreements_gemini_qwen.csv",
        help="Path output CSV khusus baris yang berbeda label.",
    )
    args = parser.parse_args()

    df1 = pd.read_csv(args.file1, encoding="utf-8-sig", keep_default_na=False, dtype={"Id Produk": "string", "label": "string"})
    df2 = pd.read_csv(args.file2, encoding="utf-8-sig", keep_default_na=False, dtype={"Id Produk": "string", "label": "string"})

    if len(df1) != len(df2):
        raise ValueError(f"Jumlah baris berbeda: {len(df1)} vs {len(df2)}")

    for col in ("Id Produk", "Ulasan", "label"):
        if df1[col].tolist() != df2[col].tolist():
            raise ValueError(f"Kolom '{col}' tidak sejajar antara {args.file1} dan {args.file2}.")

    e1 = df1["emosi"].astype(str).str.strip().str.lower()
    e2 = df2["emosi"].astype(str).str.strip().str.lower()

    valid_mask = e1.isin(LABELS) & e2.isin(LABELS)
    if not valid_mask.all():
        invalid_count = int((~valid_mask).sum())
        print(f"Peringatan: {invalid_count} baris memiliki label kosong/tidak valid dan dilewati dalam perhitungan Kappa.")

    merged = df1[["Id Produk", "Nama Produk", "Ulasan", "label", "sentimen"]].copy()
    merged["emosi_gemini"] = e1
    merged["emosi_qwen"] = e2
    merged["is_agree"] = e1 == e2
    merged.to_csv(args.out_merged, index=False, encoding="utf-8-sig")

    disagreements = merged[~merged["is_agree"]].copy()
    disagreements.to_csv(args.out_disagreements, index=False, encoding="utf-8-sig")

    y1 = e1[valid_mask].tolist()
    y2 = e2[valid_mask].tolist()
    kappa, p_o, p_e = cohens_kappa(y1, y2, LABELS)

    print("=" * 64)
    print("HASIL MERGE & COHEN'S KAPPA (GEMINI vs QWEN)")
    print("=" * 64)
    print(f"Total baris dibandingkan : {len(y1)}")
    print(f"Sepakat (Agree)          : {sum(a == b for a, b in zip(y1, y2))} ({p_o * 100:.2f}%)")
    print(f"Berbeda (Disagree)       : {sum(a != b for a, b in zip(y1, y2))} ({(1 - p_o) * 100:.2f}%)")
    print(f"Expected Agreement (Pe)  : {p_e:.4f}")
    print(f"Cohen's Kappa            : {kappa:.4f} ({interpret_kappa(kappa)})")

    print("\nCohen's Kappa per kelas (one-vs-rest):")
    for label in LABELS:
        b1 = [label if a == label else "other" for a in y1]
        b2 = [label if b == label else "other" for b in y2]
        k_cls, po_cls, _ = cohens_kappa(b1, b2, (label, "other"))
        print(f"  - {label:<8}: kappa = {k_cls:.4f} (agree = {po_cls * 100:.2f}%)")

    print("\nMatriks Kesepakatan (baris = Gemini, kolom = Qwen):")
    cm = pd.crosstab(
        pd.Series(y1, name="Gemini"),
        pd.Series(y2, name="Qwen"),
        dropna=False,
    ).reindex(index=LABELS, columns=LABELS, fill_value=0)
    print(cm.to_string())

    print(f"\nFile merge disimpan ke        : {Path(args.out_merged).resolve()}")
    print(f"File disagreement disimpan ke : {Path(args.out_disagreements).resolve()}")


if __name__ == "__main__":
    main()
