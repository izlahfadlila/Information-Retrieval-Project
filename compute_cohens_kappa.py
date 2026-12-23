"""Hitung Cohen's Kappa antara kolom emosi_1 dan emosi_2
pada FIXXX_merged_emotion_evidence_clean - Copy.csv.
"""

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
        description="Hitung Cohen's Kappa antara emosi_1 dan emosi_2."
    )
    parser.add_argument(
        "--input",
        default="FIXXX_merged_emotion_evidence_clean - Copy.csv",
        help="File CSV input (default: FIXXX_merged_emotion_evidence_clean - Copy.csv).",
    )
    parser.add_argument(
        "--col1",
        default="emosi_1",
        help="Nama kolom anotator pertama (default: emosi_1).",
    )
    parser.add_argument(
        "--col2",
        default="emosi_2",
        help="Nama kolom anotator kedua (default: emosi_2).",
    )
    parser.add_argument(
        "--out-disagreements",
        default="disagreements_emosi_1_2.csv",
        help="Path output CSV khusus baris yang berbeda label.",
    )
    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string"},
    )

    e1 = df[args.col1].astype(str).str.strip().str.lower()
    e2 = df[args.col2].astype(str).str.strip().str.lower()

    valid_mask = e1.isin(LABELS) & e2.isin(LABELS)
    if not valid_mask.all():
        invalid_count = int((~valid_mask).sum())
        print(f"Peringatan: {invalid_count} baris memiliki label kosong/tidak valid dan dilewati.")

    y1 = e1[valid_mask].tolist()
    y2 = e2[valid_mask].tolist()

    kappa, p_o, p_e = cohens_kappa(y1, y2, LABELS)

    print("=" * 64)
    print(f"HASIL COHEN'S KAPPA ({args.col1} vs {args.col2})")
    print("=" * 64)
    print(f"File input               : {args.input}")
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

    print(f"\nMatriks Kesepakatan (baris = {args.col1}, kolom = {args.col2}):")
    cm = pd.crosstab(
        pd.Series(y1, name=args.col1),
        pd.Series(y2, name=args.col2),
        dropna=False,
    ).reindex(index=LABELS, columns=LABELS, fill_value=0)
    print(cm.to_string())

    disagreements = df[e1 != e2].copy()
    disagreements.to_csv(args.out_disagreements, index=False, encoding="utf-8-sig")
    print(f"\nFile disagreement disimpan ke : {Path(args.out_disagreements).resolve()}")


if __name__ == "__main__":
    main()
