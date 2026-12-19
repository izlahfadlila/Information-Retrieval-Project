"""Bersihkan entitas HTML dan whitespace pada Ulasan, evidence_sentiment, evidence_emotion,
normalisasi sentimen ('positif'->'positive', 'negatif'->'negative'),
lalu buat ulang split train/val/test dan benchmark dengan seed=42.
"""

import html
import re
from pathlib import Path

import pandas as pd

from split_dataset_benchmark import sha256_file, sha256_text, stratified_exact_split

SENTIMENT_NORM = {"positif": "positive", "negatif": "negative", "positive": "positive", "negative": "negative"}


def clean_text(text: str) -> str:
    s = html.unescape(str(text))
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def align_clean_span(span: str, clean_ulasan: str) -> str:
    c_span = clean_text(span)
    if c_span in clean_ulasan:
        return c_span
    idx = clean_ulasan.lower().find(c_span.lower())
    if idx != -1:
        return clean_ulasan[idx:idx + len(c_span)]
    raise ValueError(f"Span bersih tidak ditemukan di Ulasan bersih: {c_span!r} | {clean_ulasan!r}")


def main():
    src = Path("FIXXX_merged_emotion_evidence_llm.csv")
    out_clean = Path("FIXXX_merged_emotion_evidence_clean.csv")

    df = pd.read_csv(src, encoding="utf-8-sig", keep_default_na=False, dtype={"Id Produk": "string"})
    df["Ulasan"] = df["Ulasan"].apply(clean_text)
    df["sentimen"] = df["sentimen"].astype(str).str.strip().str.lower().map(SENTIMENT_NORM)
    df["evidence_sentiment"] = [
        align_clean_span(es, u) for es, u in zip(df["evidence_sentiment"], df["Ulasan"])
    ]
    df["evidence_emotion"] = [
        align_clean_span(ee, u) for ee, u in zip(df["evidence_emotion"], df["Ulasan"])
    ]
    df.to_csv(out_clean, index=False, encoding="utf-8-sig")

    # Tambahkan instance_id unik dan split ulang secara identik (seed=42)
    df_split = df.copy().reset_index(drop=True)
    df_split.insert(0, "instance_id", [f"ecom_{i + 1:04d}" for i in range(len(df_split))])

    train_idx, val_idx, test_idx = stratified_exact_split(df_split, n_test=100, n_val=100, seed=42)
    split_map = {i: "train" for i in train_idx}
    split_map.update({i: "val" for i in val_idx})
    split_map.update({i: "test" for i in test_idx})

    splits_dir = Path("data/splits")
    bench_dir = Path("benchmark")
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    train_df = df_split.loc[train_idx].reset_index(drop=True)
    val_df = df_split.loc[val_idx].reset_index(drop=True)
    test_df = df_split.loc[test_idx].reset_index(drop=True)

    train_path = splits_dir / "train.csv"
    val_path = splits_dir / "val.csv"
    test_path = splits_dir / "test.csv"
    bench_path = bench_dir / "benchmark.csv"
    manifest_path = bench_dir / "split_manifest.csv"
    hashes_path = bench_dir / "dataset_hashes.txt"

    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    val_df.to_csv(val_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(bench_path, index=False, encoding="utf-8-sig")

    manifest_df = pd.DataFrame({
        "instance_id": df_split["instance_id"],
        "Id Produk": df_split["Id Produk"],
        "split": [split_map[i] for i in range(len(df_split))],
        "sentimen": df_split["sentimen"],
        "emosi": df_split["emosi"],
        "sha256_ulasan": [sha256_text(u) for u in df_split["Ulasan"]],
    })
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    files_to_hash = [out_clean, train_path, val_path, test_path, bench_path, manifest_path]
    with hashes_path.open("w", encoding="utf-8") as f:
        f.write("# SHA-256 Clean Dataset & Split Hashes (seed=42)\n")
        for p in files_to_hash:
            f.write(f"{sha256_file(p)}  {p.as_posix()}\n")

    print("CLEANING & RESPLIT PASSED:", len(df_split))
    print("Sentimen:", df_split["sentimen"].value_counts().to_dict())
    print("Emosi:", df_split["emosi"].value_counts().to_dict())
    assert all(es in u for es, u in zip(df["evidence_sentiment"], df["Ulasan"]))
    assert all(ee in u for ee, u in zip(df["evidence_emotion"], df["Ulasan"]))
    print("100% verbatim span check PASSED!")


if __name__ == "__main__":
    main()
