"""Split FIXXX_merged_emotion_evidence_llm.csv menjadi:
- train (sisa = 782), val (100), test/benchmark (100)
dengan stratifikasi berdasarkan kombinasi (emosi, sentimen) agar distribusi merata.

Membuat:
- data/splits/train.csv, val.csv, test.csv
- benchmark/benchmark.csv, split_manifest.csv, dataset_hashes.txt
"""

import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_exact_split(
    df: pd.DataFrame,
    n_test: int = 100,
    n_val: int = 100,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Bagi indeks menjadi (train, val, test) dengan ukuran tepat dan stratifikasi (emosi, sentimen)."""
    rng = random.Random(seed)
    n_total = len(df)
    if n_test + n_val >= n_total:
        raise ValueError("n_test + n_val harus lebih kecil dari total baris.")

    # Kelompokkan berdasarkan (emosi, sentimen); gabung ke emosi saja jika strata < 3 baris.
    combo = df["emosi"].astype(str).str.strip() + "__" + df["sentimen"].astype(str).str.strip()
    counts = combo.value_counts()
    strata_key = [
        c if counts[c] >= 3 else str(e).strip()
        for c, e in zip(combo, df["emosi"])
    ]

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, key in zip(df.index.tolist(), strata_key):
        groups[key].append(idx)

    for key in groups:
        rng.shuffle(groups[key])

    def allocate_counts(target_total: int, pool_sizes: dict[str, int]) -> dict[str, int]:
        total_pool = sum(pool_sizes.values())
        exact = {k: (sz / total_pool) * target_total for k, sz in pool_sizes.items()}
        alloc = {k: int(v) for k, v in exact.items()}
        remainder = target_total - sum(alloc.values())
        # Largest remainder method
        order = sorted(exact.keys(), key=lambda k: (exact[k] - alloc[k], pool_sizes[k]), reverse=True)
        for k in order[:remainder]:
            if alloc[k] < pool_sizes[k]:
                alloc[k] += 1
        return alloc

    pool_sizes = {k: len(v) for k, v in groups.items()}
    test_alloc = allocate_counts(n_test, pool_sizes)

    test_idx: list[int] = []
    remaining_groups: dict[str, list[int]] = {}
    for k, idxs in groups.items():
        take = test_alloc[k]
        test_idx.extend(idxs[:take])
        remaining_groups[k] = idxs[take:]

    rem_sizes = {k: len(v) for k, v in remaining_groups.items()}
    val_alloc = allocate_counts(n_val, rem_sizes)

    val_idx: list[int] = []
    train_idx: list[int] = []
    for k, idxs in remaining_groups.items():
        take = val_alloc[k]
        val_idx.extend(idxs[:take])
        train_idx.extend(idxs[take:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def main():
    parser = argparse.ArgumentParser(description="Split dataset menjadi train, val, test/benchmark.")
    parser.add_argument("--input", default="FIXXX_merged_emotion_evidence_llm.csv")
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--n-val", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string"},
    ).reset_index(drop=True)

    # Tambahkan instance_id unik karena Id Produk bisa berulang.
    df.insert(0, "instance_id", [f"ecom_{i + 1:04d}" for i in range(len(df))])

    train_idx, val_idx, test_idx = stratified_exact_split(
        df, n_test=args.n_test, n_val=args.n_val, seed=args.seed
    )

    split_map = {}
    for i in train_idx:
        split_map[i] = "train"
    for i in val_idx:
        split_map[i] = "val"
    for i in test_idx:
        split_map[i] = "test"

    splits_dir = Path("data/splits")
    bench_dir = Path("benchmark")
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df = df.loc[val_idx].reset_index(drop=True)
    test_df = df.loc[test_idx].reset_index(drop=True)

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
        "instance_id": df["instance_id"],
        "Id Produk": df["Id Produk"],
        "split": [split_map[i] for i in range(len(df))],
        "sentimen": df["sentimen"],
        "emosi": df["emosi"],
        "sha256_ulasan": [sha256_text(u) for u in df["Ulasan"]],
    })
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    files_to_hash = [
        Path(args.input),
        train_path,
        val_path,
        test_path,
        bench_path,
        manifest_path,
    ]
    with hashes_path.open("w", encoding="utf-8") as f:
        f.write(f"# SHA-256 Dataset & Split Hashes (seed={args.seed})\n")
        for p in files_to_hash:
            f.write(f"{sha256_file(p)}  {p.as_posix()}\n")

    n = len(df)
    print(f"Total data : {n}")
    print(f"Train      : {len(train_df)} ({len(train_df)/n*100:.2f}%)")
    print(f"Validation : {len(val_df)} ({len(val_df)/n*100:.2f}%)")
    print(f"Test/Bench : {len(test_df)} ({len(test_df)/n*100:.2f}%)")

    print("\nDistribusi Emosi per Split:")
    summary_emo = pd.DataFrame({
        "train": train_df["emosi"].value_counts(),
        "val": val_df["emosi"].value_counts(),
        "test": test_df["emosi"].value_counts(),
    }).fillna(0).astype(int)
    print(summary_emo.to_string())

    print("\nDistribusi Sentimen per Split:")
    summary_sent = pd.DataFrame({
        "train": train_df["sentimen"].value_counts(),
        "val": val_df["sentimen"].value_counts(),
        "test": test_df["sentimen"].value_counts(),
    }).fillna(0).astype(int)
    print(summary_sent.to_string())


if __name__ == "__main__":
    main()
