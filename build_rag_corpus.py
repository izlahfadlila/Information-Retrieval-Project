"""Bangun corpus RAG siap-embed dan siap-index (BM25 + Dense) ke rag_corpus/chunks.jsonl.

Sumber corpus (zero data leakage):
1. guideline/label_policy_guideline.md (doc_type='label_policy')
   - Mendukung mode chunking: heading_aware (default), fixed, hierarchical (untuk Ablation A1).
2. data/splits/train.csv saja (doc_type='train_example')
   - 1 baris = 1 chunk; text_for_embedding hanya berisi kolom 'Ulasan'.
   - Kolom 'Id Produk' dan 'Nama Produk' diabaikan.
   - Label & evidence disimpan di metadata (dan prompt_context).
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

TAG_RE = re.compile(r"^`\[([^\]]+)\]`\s*$", re.MULTILINE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_tag_metadata(block: str) -> dict[str, str]:
    m = TAG_RE.search(block)
    if not m:
        return {}
    meta: dict[str, str] = {}
    for part in m.group(1).split("|"):
        if ":" in part:
            k, v = part.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def chunk_policy_heading_aware(md_text: str, guideline_version: str) -> list[dict]:
    chunks: list[dict] = []
    current_h2 = ""
    lines = md_text.splitlines()
    buf: list[str] = []
    current_h3 = ""

    def flush():
        if not current_h3:
            return
        raw_block = "\n".join(buf).strip()
        meta = parse_tag_metadata(raw_block)
        # Bersihkan baris tag metadata dari teks embedding agar fokus ke isi aturan.
        clean_body = TAG_RE.sub("", raw_block).strip()
        text_for_embedding = f"{current_h2}\n{current_h3}\n\n{clean_body}".strip()
        cid = meta.get("chunk_id", current_h3.split()[0])
        chunks.append({
            "chunk_id": f"policy::{cid}",
            "text_for_embedding": text_for_embedding,
            "prompt_context": text_for_embedding,
            "metadata": {
                "doc_type": "label_policy",
                "guideline_version": guideline_version,
                "section": meta.get("section", "general_policy"),
                "subsection": meta.get("subsection", cid),
                "label_type": meta.get("label_type", "general_policy"),
                "label_name": meta.get("label_name"),
                "parent_heading": current_h2,
                "heading": current_h3,
                "word_count": len(text_for_embedding.split()),
            },
        })

    for line in lines:
        if line.startswith("## "):
            flush()
            buf = []
            current_h3 = ""
            current_h2 = line.lstrip("#").strip()
        elif line.startswith("### "):
            flush()
            buf = []
            current_h3 = line.lstrip("#").strip()
        elif current_h3:
            buf.append(line)
    flush()
    return chunks


def chunk_policy_fixed(md_text: str, guideline_version: str, max_words: int = 180, overlap: int = 30) -> list[dict]:
    """Fixed-size word chunking untuk baseline Ablation A1."""
    words = TAG_RE.sub("", md_text).split()
    chunks: list[dict] = []
    step = max(1, max_words - overlap)
    idx = 0
    part_num = 1
    while idx < len(words):
        seg = " ".join(words[idx:idx + max_words])
        chunks.append({
            "chunk_id": f"policy::fixed_{part_num:03d}",
            "text_for_embedding": seg,
            "prompt_context": seg,
            "metadata": {
                "doc_type": "label_policy",
                "guideline_version": guideline_version,
                "chunking_mode": "fixed",
                "word_count": len(seg.split()),
            },
        })
        idx += step
        part_num += 1
    return chunks


def chunk_policy_hierarchical(md_text: str, guideline_version: str) -> list[dict]:
    """Hierarchical chunking: child (###) menyimpan parent_context (##) di metadata untuk Ablation A1."""
    child_chunks = chunk_policy_heading_aware(md_text, guideline_version)
    h2_sections = re.split(r"(?=^## )", md_text, flags=re.MULTILINE)
    parent_map: dict[str, str] = {}
    for sec in h2_sections:
        if sec.startswith("## "):
            h2_title = sec.splitlines()[0].lstrip("#").strip()
            parent_map[h2_title] = TAG_RE.sub("", sec).strip()

    for ch in child_chunks:
        p_title = ch["metadata"].get("parent_heading", "")
        ch["metadata"]["chunking_mode"] = "hierarchical"
        ch["metadata"]["parent_context"] = parent_map.get(p_title, "")
    return child_chunks


def build_train_example_chunks(train_df: pd.DataFrame, guideline_version: str) -> list[dict]:
    chunks: list[dict] = []
    for _, row in train_df.iterrows():
        instance_id = str(row["instance_id"]).strip()
        ulasan = str(row["Ulasan"]).strip()
        sentimen = str(row["sentimen"]).strip()
        emosi = str(row["emosi"]).strip()
        ev_s = str(row["evidence_sentiment"]).strip()
        ev_e = str(row["evidence_emotion"]).strip()

        prompt_context = (
            f"Contoh [{instance_id}]:\n"
            f"Ulasan: {ulasan}\n"
            f"Sentimen: {sentimen} (evidence: \"{ev_s}\")\n"
            f"Emosi: {emosi} (evidence: \"{ev_e}\")"
        )
        chunks.append({
            "chunk_id": f"train::{instance_id}",
            "text_for_embedding": ulasan,
            "prompt_context": prompt_context,
            "metadata": {
                "doc_type": "train_example",
                "split": "train",
                "guideline_version": guideline_version,
                "instance_id": instance_id,
                "sentimen": sentimen,
                "emosi": emosi,
                "evidence_sentiment": ev_s,
                "evidence_emotion": ev_e,
                "word_count": len(ulasan.split()),
            },
        })
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Bangun corpus RAG (chunks.jsonl) dari guideline dan train split.")
    parser.add_argument("--guideline", default="guideline/label_policy_guideline.md")
    parser.add_argument("--train", default="data/splits/train.csv")
    parser.add_argument("--val", default="data/splits/val.csv")
    parser.add_argument("--test", default="data/splits/test.csv")
    parser.add_argument(
        "--policy-chunking",
        choices=("heading_aware", "fixed", "hierarchical"),
        default="heading_aware",
    )
    parser.add_argument("--out-dir", default="rag_corpus")
    parser.add_argument("--guideline-version", default="v1.0")
    args = parser.parse_args()

    guideline_path = Path(args.guideline)
    train_path = Path(args.train)
    md_text = guideline_path.read_text(encoding="utf-8")
    train_df = pd.read_csv(train_path, encoding="utf-8-sig", keep_default_na=False)

    # Guardrail anti-leakage: pastikan tidak ada instance_id dari val/test di train_df.
    forbidden_ids: set[str] = set()
    for p in (Path(args.val), Path(args.test)):
        if p.exists():
            forbidden_ids.update(pd.read_csv(p, encoding="utf-8-sig")["instance_id"].astype(str).tolist())
    overlap = set(train_df["instance_id"].astype(str)) & forbidden_ids
    if overlap:
        raise ValueError(f"DATA LEAKAGE TERDETEKSI! {len(overlap)} ID val/test ada di train.")

    if args.policy_chunking == "heading_aware":
        policy_chunks = chunk_policy_heading_aware(md_text, args.guideline_version)
        out_name = "chunks.jsonl"
    elif args.policy_chunking == "fixed":
        policy_chunks = chunk_policy_fixed(md_text, args.guideline_version)
        out_name = "chunks_fixed.jsonl"
    else:
        policy_chunks = chunk_policy_hierarchical(md_text, args.guideline_version)
        out_name = "chunks_hierarchical.jsonl"

    train_chunks = build_train_example_chunks(train_df, args.guideline_version)
    all_chunks = policy_chunks + train_chunks

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name

    with out_path.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    manifest = {
        "policy_chunking_mode": args.policy_chunking,
        "guideline_version": args.guideline_version,
        "total_chunks": len(all_chunks),
        "policy_chunks": len(policy_chunks),
        "train_example_chunks": len(train_chunks),
        "sources": {
            guideline_path.as_posix(): sha256_file(guideline_path),
            train_path.as_posix(): sha256_file(train_path),
        },
        "output_file": out_path.as_posix(),
        "output_sha256": sha256_file(out_path),
    }
    manifest_path = out_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Policy chunking mode : {args.policy_chunking}")
    print(f"Policy chunks        : {len(policy_chunks)}")
    print(f"Train example chunks : {len(train_chunks)}")
    print(f"Total corpus chunks  : {len(all_chunks)}")
    print(f"Zero-leakage check   : PASSED (0 overlap dengan val/test)")
    print(f"Output               : {out_path.resolve()}")
    print(f"Manifest             : {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
