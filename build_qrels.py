"""Bangun qrels (graded relevance 0, 1, 2) untuk data val dan test/benchmark
menggunakan IR Pooling (TF-IDF + Dense ChromaDB jika tersedia) dan LLM Judge (Gemini / Anggota 1).

Aturan relevance:
- 0: Tidak relevan
- 1: Relevan (contoh train berlabel sama / aturan pendukung seperti negasi, kontras, sarkasme)
- 2: Sangat relevan (aturan definisi sentimen & emosi target, atau contoh train berlabel & kasus sangat mirip)

Semua kandidat train_example yang relevan (1 atau 2) dimasukkan ke qrels (tidak dibatasi 2).
Hasil:
- benchmark/qrels_val.tsv & benchmark/qrels_judgments_val.jsonl (resumable)
- benchmark/qrels.tsv     & benchmark/qrels_judgments_test.jsonl (resumable)
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SENT_POLICY = {"positive": "policy::B.1", "negative": "policy::B.2"}
EMO_POLICY = {
    "joy": "policy::C.1",
    "sadness": "policy::C.2",
    "anger": "policy::C.3",
    "disgust": "policy::C.4",
    "fear": "policy::C.5",
}
SPECIAL_POLICY_IDS = [
    "policy::D.1", "policy::E.1", "policy::E.2", "policy::E.3", "policy::E.4",
    "policy::F.1", "policy::G.1", "policy::H.1",
]

SYSTEM_PROMPT = (
    "Anda adalah penilai relevansi Information Retrieval (IR Qrels Judge) untuk proyek "
    "Evidence-Aware Sentiment & Emotion Classification pada ulasan e-commerce Indonesia.\n"
    "Diberikan 1 [QUERY] (ulasan beserta label target sentimen & emosi) dan daftar [CANDIDATES] "
    "(potongan aturan policy dan contoh ulasan dari train split).\n"
    "Nilai relevansi SETIAP kandidat terhadap [QUERY] dengan skala:\n"
    "- 2 = Sangat relevan: aturan inti yang langsung menentukan sentimen/emosi query, "
    "atau contoh train dengan sentimen & emosi SAMA serta pola/kasus/alasan sangat mirip.\n"
    "- 1 = Relevan: aturan pendukung (mis. negasi, kontras, sarkasme, tie-breaker, relasi atipikal) yang berlaku pada query, "
    "atau contoh train dengan sentimen & emosi SAMA meski topiknya agak berbeda.\n"
    "- 0 = Tidak relevan: aturan yang tidak berlaku pada query, atau contoh train dengan label/kasus yang tidak relevan.\n"
    "Balas HANYA JSON array valid untuk seluruh doc_id kandidat:\n"
    '[{"doc_id":"...","relevance":2}, ...]'
)


def load_corpus(corpus_path: Path) -> tuple[dict[str, dict], list[dict]]:
    by_id: dict[str, dict] = {}
    train_list: list[dict] = []
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ch = json.loads(line)
                by_id[ch["chunk_id"]] = ch
                if ch["metadata"]["doc_type"] == "train_example":
                    train_list.append(ch)
    return by_id, train_list


def make_gemini_caller(tokens_path: Path, member_id: int = 1):
    from google import genai
    from google.genai import types

    cfg = json.load(tokens_path.open(encoding="utf-8"))
    m = cfg["members"][str(member_id)]
    if m["provider"].lower() != "gemini":
        raise ValueError(f"Anggota {member_id} bukan Gemini: {m['provider']}")
    keys = [k for k in m["api_keys"] if k and not str(k).startswith("ISI_") and k != "API KEY NYA"]
    if not keys:
        raise ValueError(f"API key Gemini untuk anggota {member_id} belum diisi di {tokens_path}.")

    model_name = m["model"]
    state = {"idx": 0, "client": genai.Client(api_key=keys[0])}

    def call(prompt: str) -> str:
        for attempt in range(max(4, len(keys) * 2)):
            try:
                resp = state["client"].models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                return resp.text or ""
            except Exception as err:
                msg = str(err).lower()
                if any(t in msg for t in ("429", "quota", "resource_exhausted", "401", "403")) and state["idx"] + 1 < len(keys):
                    state["idx"] += 1
                    state["client"] = genai.Client(api_key=keys[state["idx"]])
                    print(f"  beralih ke Gemini key #{state['idx'] + 1}/{len(keys)}")
                    time.sleep(1)
                    continue
                if attempt == max(4, len(keys) * 2) - 1:
                    raise
                time.sleep(min(20, 2 ** (attempt + 1)))
        return ""

    return model_name, call


def parse_judgments(raw: str, expected_ids: set[str]) -> dict[str, int]:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"JSON array tidak ditemukan: {text[:250]}")
    items = json.loads(m.group(0))
    out: dict[str, int] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        did = str(it.get("doc_id", "")).strip()
        if did in expected_ids:
            rel = int(it.get("relevance", 0))
            out[did] = max(0, min(2, rel))
    return out


def build_dense_pool(queries: list[str], db_dir: Path, collection_name: str, top_n: int) -> dict[int, list[str]]:
    """Ambil kandidat train_example dari ChromaDB jika index tersedia."""
    if not db_dir.exists():
        return {}
    try:
        import chromadb
        from fastembed import TextEmbedding

        manifest_path = db_dir.parent / "index_manifest.json"
        model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        if manifest_path.exists():
            model_name = json.loads(manifest_path.read_text(encoding="utf-8")).get("embedding_model", model_name)

        client = chromadb.PersistentClient(path=str(db_dir))
        col = client.get_collection(collection_name)
        fe = TextEmbedding(model_name=model_name)
        q_embs = [v.tolist() for v in fe.embed(queries)]
        res = col.query(
            query_embeddings=q_embs,
            n_results=top_n,
            where={"doc_type": "train_example"},
        )
        return {i: res["ids"][i] for i in range(len(queries))}
    except Exception as err:
        print(f"Info: Dense pool ChromaDB dilewati ({err}); memakai TF-IDF pool.")
        return {}


def process_split(
    split_name: str,
    split_csv: Path,
    out_tsv: Path,
    out_jsonl: Path,
    corpus_by_id: dict[str, dict],
    train_chunks: list[dict],
    db_dir: Path,
    collection_name: str,
    pool_k: int,
    caller,
    model_name: str,
    sleep_sec: float,
    limit: int | None,
    dry_run: bool,
):
    df = pd.read_csv(split_csv, encoding="utf-8-sig", keep_default_na=False)
    if limit is not None:
        df = df.head(limit)

    queries = df["Ulasan"].tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    tr_mat = vec.fit_transform([c["text_for_embedding"] for c in train_chunks])
    sims = cosine_similarity(vec.transform(queries), tr_mat)

    dense_pool = build_dense_pool(queries, db_dir, collection_name, top_n=pool_k)

    existing: dict[str, dict] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["query_id"]] = rec

    print(f"\n[{split_name}] Total query: {len(df)} | Sudah selesai: {len(existing)}")

    for i, row in df.iterrows():
        qid = str(row["instance_id"])
        if qid in existing:
            continue

        ulasan = str(row["Ulasan"])
        gold_s = str(row["sentimen"]).strip().lower()
        gold_e = str(row["emosi"]).strip().lower()

        # 1. Policy inti pasti rel=2
        fixed_core = {SENT_POLICY[gold_s]: 2, EMO_POLICY[gold_e]: 2}

        # 2. Pool train_example: gabungan TF-IDF top-k + Dense top-k + TF-IDF top-5 berlabel sama
        tfidf_top = [train_chunks[j]["chunk_id"] for j in np.argsort(sims[i])[::-1][:pool_k]]
        same_label_idx = [
            j for j, ch in enumerate(train_chunks)
            if ch["metadata"]["sentimen"] == gold_s and ch["metadata"]["emosi"] == gold_e
        ]
        same_top = [
            train_chunks[j]["chunk_id"]
            for j in sorted(same_label_idx, key=lambda j: sims[i][j], reverse=True)[:8]
        ]
        dense_top = dense_pool.get(i, [])

        pool_ids = list(dict.fromkeys([*SPECIAL_POLICY_IDS, *tfidf_top, *dense_top, *same_top]))

        if dry_run:
            judgments = {**fixed_core, **{pid: 1 for pid in same_top[:3]}}
            rec = {
                "query_id": qid,
                "split": split_name,
                "pool_size": len(pool_ids),
                "judgments": judgments,
                "judged_by": "dry_run",
            }
            existing[qid] = rec
            continue

        cand_blocks = []
        for cid in pool_ids:
            ch = corpus_by_id[cid]
            cand_blocks.append({
                "doc_id": cid,
                "doc_type": ch["metadata"]["doc_type"],
                "content": ch["prompt_context"][:450],
            })

        prompt = json.dumps({
            "QUERY": {
                "query_id": qid,
                "ulasan": ulasan,
                "gold_sentimen": gold_s,
                "gold_emosi": gold_e,
            },
            "CANDIDATES": cand_blocks,
        }, ensure_ascii=False)

        raw = caller(prompt)
        llm_scores = parse_judgments(raw, set(pool_ids))
        judgments = {**llm_scores, **fixed_core}

        rec = {
            "query_id": qid,
            "split": split_name,
            "pool_size": len(pool_ids),
            "judgments": judgments,
            "judged_by": f"gemini/{model_name}",
        }
        existing[qid] = rec
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"  [{split_name}] {len(existing)}/{len(df)} selesai (rel>0: {sum(1 for v in judgments.values() if v > 0)})")
        time.sleep(sleep_sec)

    # Tulis TSV akhir (hanya relevance >= 1)
    rows_tsv = []
    for qid in df["instance_id"].astype(str).tolist():
        rec = existing.get(qid)
        if not rec:
            continue
        for did, rel in rec["judgments"].items():
            if rel >= 1:
                doc_type = corpus_by_id[did]["metadata"]["doc_type"]
                rows_tsv.append({
                    "query_id": qid,
                    "doc_id": did,
                    "relevance": int(rel),
                    "doc_type": doc_type,
                    "guideline_version": "v1.0",
                    "annotation_rule": "pooling_tfidf_dense_gemini_graded_0_2",
                })

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_tsv).to_csv(out_tsv, sep="\t", index=False, encoding="utf-8")
    print(f"Disimpan: {out_tsv} ({len(rows_tsv)} baris relevan)")


def main():
    parser = argparse.ArgumentParser(description="Bangun qrels val dan test menggunakan Gemini (Anggota 1).")
    parser.add_argument("--corpus", default="rag_corpus/chunks_hierarchical.jsonl")
    parser.add_argument("--val", default="data/splits/val.csv")
    parser.add_argument("--test", default="data/splits/test.csv")
    parser.add_argument("--db-dir", default="vector_db/chroma_hierarchical")
    parser.add_argument("--collection", default="ecom_hierarchical_v1")
    parser.add_argument("--tokens", default="api_tokens.json")
    parser.add_argument("--member-id", type=int, default=1)
    parser.add_argument("--pool-k", type=int, default=15)
    parser.add_argument("--sleep", type=float, default=1.5)
    parser.add_argument("--split", choices=("both", "val", "test"), default="both")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Uji alur pooling lokal tanpa memanggil API Gemini.")
    args = parser.parse_args()

    corpus_by_id, train_chunks = load_corpus(Path(args.corpus))
    model_name, caller = ("dry_run", None) if args.dry_run else make_gemini_caller(Path(args.tokens), args.member_id)

    if args.split in ("both", "val"):
        process_split(
            "val", Path(args.val), Path("benchmark/qrels_val.tsv"), Path("benchmark/qrels_judgments_val.jsonl"),
            corpus_by_id, train_chunks, Path(args.db_dir), args.collection,
            args.pool_k, caller, model_name, args.sleep, args.limit, args.dry_run,
        )
    if args.split in ("both", "test"):
        process_split(
            "test", Path(args.test), Path("benchmark/qrels.tsv"), Path("benchmark/qrels_judgments_test.jsonl"),
            corpus_by_id, train_chunks, Path(args.db_dir), args.collection,
            args.pool_k, caller, model_name, args.sleep, args.limit, args.dry_run,
        )


if __name__ == "__main__":
    main()
