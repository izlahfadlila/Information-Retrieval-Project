"""Merge member LLM labels and calculate Fleiss' kappa for INSET + two LLMs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["negatif", "netral", "positif"]
SEED = 42


def load_provider_outputs(data_dir: Path, provider: str) -> pd.DataFrame:
    parts = []
    for member_id in (1, 2, 3):
        path = data_dir / f"llm_annotation_{provider}_member_{member_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"File anotasi tidak ditemukan: {path}")
        frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        required = {"id", "text_clean", "sentiment_inset", "member_id", "label_llm"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} tidak memiliki kolom: {sorted(missing)}")
        if frame["id"].duplicated().any():
            raise ValueError(f"ID duplikat ditemukan pada {path.name}")
        frame["label_llm"] = frame["label_llm"].astype(str).str.strip().str.lower()
        invalid = sorted(set(frame["label_llm"]) - set(LABELS))
        if invalid:
            raise ValueError(f"Label tidak valid di {path.name}: {invalid}")
        frame["sentiment_inset"] = frame["sentiment_inset"].astype(str).str.strip().str.lower()
        invalid_inset = sorted(set(frame["sentiment_inset"]) - set(LABELS))
        if invalid_inset:
            raise ValueError(f"Label INSET tidak valid di {path.name}: {invalid_inset}")
        parts.append(frame)

    merged = pd.concat(parts, ignore_index=True)
    if merged["id"].duplicated().any():
        raise ValueError(f"ID duplikat ditemukan setelah menggabungkan file {provider}")
    return merged


def fleiss_kappa(ratings: pd.DataFrame, rating_columns: list[str]) -> float:
    """Fleiss' kappa for fixed three-category ratings with the same raters per item."""
    labels = ratings[rating_columns]
    if labels.empty:
        raise ValueError("Tidak ada baris berlabel untuk menghitung Fleiss' kappa")
    if labels.isna().any().any() or labels.astype(str).apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Ada label kosong; Fleiss' kappa memerlukan semua rater melabeli item yang sama")

    counts = np.column_stack([
        labels.eq(label).sum(axis=1).to_numpy()
        for label in LABELS
    ])
    n_items = len(labels)
    n_raters = len(rating_columns)
    if n_raters < 2 or not np.all(counts.sum(axis=1) == n_raters):
        raise ValueError("Setiap item harus punya jumlah rating yang sama dari minimal dua rater")

    p_item = (np.square(counts).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_category = counts.sum(axis=0) / (n_items * n_raters)
    p_expected = float(np.square(p_category).sum())
    denominator = 1 - p_expected
    if np.isclose(denominator, 0):
        return 1.0 if np.isclose(p_item.mean(), 1) else 0.0
    return float((p_item.mean() - p_expected) / denominator)


def summarize(ratings: pd.DataFrame, scope: str, raters: list[str]) -> dict:
    kappa = fleiss_kappa(ratings, raters)
    unanimous = float((ratings[raters].nunique(axis=1) == 1).mean() * 100)
    class_counts = ratings[raters].stack().value_counts().reindex(LABELS, fill_value=0)
    return {
        "scope": scope,
        "n_texts": len(ratings),
        "n_raters": len(raters),
        "raters": "; ".join(raters),
        "fleiss_kappa": kappa,
        "unanimous_percent": unanimous,
        "negative_ratings": int(class_counts["negatif"]),
        "neutral_ratings": int(class_counts["netral"]),
        "positive_ratings": int(class_counts["positif"]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Gabungkan label atau hitung Fleiss' kappa dari kolom rater yang dipilih."
    )
    parser.add_argument("--data-dir", default=".", help="Folder berisi enam file hasil anotasi anggota")
    parser.add_argument(
        "--ratings-file", default=None,
        help="CSV gabungan yang sudah ada; jika dipakai, proses merge file anggota dilewati.",
    )
    parser.add_argument(
        "--raters", default="sentiment_inset,label_gemini,label_qwen",
        help="Daftar nama kolom rater dipisahkan koma, mis. sentiment_inset,label_gemini,label_qwen.",
    )
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="Opsional: hitung juga pada subsampel acak sebesar N; default menghitung seluruh 1.000 teks.",
    )
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    raters = [column.strip() for column in args.raters.split(",") if column.strip()]
    if len(raters) < 2 or len(set(raters)) != len(raters):
        raise ValueError("Pilih minimal dua kolom rater yang unik.")

    if args.ratings_file:
        ratings_path = Path(args.ratings_file)
        if not ratings_path.is_absolute():
            ratings_path = data_dir / ratings_path
        combined = pd.read_csv(ratings_path, encoding="utf-8-sig", keep_default_na=False)
        missing_columns = set(raters) - set(combined.columns)
        if missing_columns:
            raise ValueError(f"Kolom rater tidak ditemukan di {ratings_path.name}: {sorted(missing_columns)}")
        for column in raters:
            combined[column] = combined[column].astype(str).str.strip().str.lower()
            invalid = sorted(set(combined[column]) - set(LABELS))
            if invalid:
                raise ValueError(f"Label tidak valid di kolom {column}: {invalid}")
        merged_path = ratings_path
        result_dir = ratings_path.parent
    else:
        if raters != ["sentiment_inset", "label_gemini", "label_qwen"]:
            raise ValueError("Saat merge otomatis, --raters harus kolom default. Untuk kolom lain gunakan --ratings-file.")
        gemini = load_provider_outputs(data_dir, "gemini")
        qwen = load_provider_outputs(data_dir, "llama")
        if set(gemini["id"]) != set(qwen["id"]):
            raise ValueError("ID Gemini dan Qwen berbeda; pastikan kedua model melabeli sampel yang sama")

        gemini = gemini.set_index("id", drop=False).sort_index()
        qwen = qwen.set_index("id", drop=False).loc[gemini.index]
        for column in ("text_clean", "sentiment_inset", "member_id"):
            if not gemini[column].equals(qwen[column]):
                raise ValueError(f"Kolom {column} tidak sama antara file Gemini dan Qwen")

        combined = gemini[[
            "id", "video_id", "author_channel_id", "type", "text_raw", "text_clean",
            "inset_positive_score", "inset_negative_score", "inset_score", "inset_hits",
            "sentiment_inset", "member_id",
        ]].copy()
        combined["label_gemini"] = gemini["label_llm"]
        combined["label_qwen"] = qwen["label_llm"]
        combined = combined.reset_index(drop=True)

        missing_counts = combined[raters].isna().sum()
        if missing_counts.any():
            raise ValueError(f"Ada label kosong: {missing_counts.to_dict()}")

        merged_path = data_dir / "sentiment_annotations_merged_1000.csv"
        combined.to_csv(merged_path, index=False, encoding="utf-8-sig")
        result_dir = data_dir

    results = [summarize(combined, f"seluruh_sampel_{len(combined)}", raters)]
    if args.sample_size is not None:
        if not 2 <= args.sample_size <= len(combined):
            raise ValueError(f"sample-size harus antara 2 dan {len(combined)}")
        sample = combined.sample(n=args.sample_size, random_state=SEED)
        results.append(summarize(sample, f"subsampel_acak_{args.sample_size}_seed_{SEED}", raters))

    result_frame = pd.DataFrame(results)
    summary_path = result_dir / "fleiss_kappa_summary.csv"
    result_frame.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Dataset gabungan: {merged_path} ({len(combined)} teks)")
    print(f"Label marginal pada {len(combined)} teks:")
    print(combined[raters].apply(
        lambda col: col.value_counts().reindex(LABELS, fill_value=0)
    ))
    for row in results:
        print(
            f"{row['scope']}: n={row['n_texts']}, Fleiss' kappa={row['fleiss_kappa']:.4f}, "
            f"unanimous={row['unanimous_percent']:.2f}%"
        )
    print(f"Ringkasan tersimpan: {summary_path}")
    print("Catatan: INSET dihitung sebagai rater/metode ketiga; jelaskan hal ini saat melaporkan hasil.")


if __name__ == "__main__":
    main()
