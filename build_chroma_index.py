"""Bangun index ChromaDB permanen dari rag_corpus/chunks_hierarchical.jsonl
menggunakan embedding model lokal (Ollama atau FastEmbed).

Contoh penggunaan:
- FastEmbed (tanpa perlu install Ollama, berbasis ONNX):
  pip install fastembed
  python build_chroma_index.py --backend fastembed

- Ollama:
  ollama pull bge-m3
  python build_chroma_index.py --backend ollama
"""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

import chromadb


def get_ollama_embeddings(
    texts: list[str],
    model: str,
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    """Panggil endpoint /api/embed Ollama lokal secara batch."""
    url = f"{base_url.rstrip('/')}/api/embed"
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "embeddings" in data:
            return data["embeddings"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ollama HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Tidak dapat terhubung ke Ollama di {base_url}. "
            "Pastikan Ollama sudah terpasang dan sedang berjalan."
        ) from e

    raise RuntimeError(f"Respons Ollama tidak memuat field 'embeddings': {data}")


def sanitize_metadata(meta: dict, prompt_context: str) -> dict[str, str | int | float | bool]:
    """Pastikan seluruh nilai metadata bertipe primitif (tanpa None/null) untuk ChromaDB."""
    clean: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = json.dumps(v, ensure_ascii=False)
    clean["prompt_context"] = prompt_context
    return clean


def load_corpus(jsonl_path: Path) -> list[dict]:
    chunks = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def make_embedder(backend: str, model: str, ollama_url: str):
    if backend == "ollama":
        def embed_fn(texts: list[str]) -> list[list[float]]:
            return get_ollama_embeddings(texts, model=model, base_url=ollama_url)
        return embed_fn

    if backend == "fastembed":
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise ImportError(
                "Paket fastembed belum terpasang. Jalankan: pip install fastembed"
            ) from e
        fe_model = TextEmbedding(model_name=model)

        def embed_fn(texts: list[str]) -> list[list[float]]:
            return [vec.tolist() for vec in fe_model.embed(texts)]
        return embed_fn

    raise ValueError(f"Backend tidak didukung: {backend!r}")


def main():
    parser = argparse.ArgumentParser(description="Embed corpus ke ChromaDB memakai Ollama atau FastEmbed.")
    parser.add_argument("--backend", choices=("fastembed", "ollama"), default="fastembed")
    parser.add_argument("--corpus", default="rag_corpus/chunks_hierarchical.jsonl")
    parser.add_argument("--db-dir", default="vector_db/chroma_hierarchical")
    parser.add_argument("--collection", default="ecom_hierarchical_v1")
    parser.add_argument(
        "--model",
        default=None,
        help="Model embedding (default: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 untuk fastembed, bge-m3 untuk ollama).",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    model_name = args.model or ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" if args.backend == "fastembed" else "bge-m3")
    embed_fn = make_embedder(args.backend, model_name, args.ollama_url)

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        raise FileNotFoundError(f"File corpus tidak ditemukan: {corpus_path}")

    chunks = load_corpus(corpus_path)
    print(f"Memuat {len(chunks)} chunk dari {corpus_path} (backend={args.backend}, model={model_name})...")

    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(
        name=args.collection,
        metadata={"hnsw:space": "cosine", "embedding_model": model_name, "backend": args.backend},
    )

    vector_dim = None
    for start in range(0, len(chunks), args.batch_size):
        batch = chunks[start:start + args.batch_size]
        ids = [c["chunk_id"] for c in batch]
        docs = [c["text_for_embedding"] for c in batch]
        metas = [sanitize_metadata(c["metadata"], c["prompt_context"]) for c in batch]

        embs = embed_fn(docs)
        if vector_dim is None and embs:
            vector_dim = len(embs[0])

        collection.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
        print(f"  terindeks {min(start + len(batch), len(chunks))}/{len(chunks)}")

    manifest = {
        "backend": args.backend,
        "collection": args.collection,
        "db_dir": db_dir.as_posix(),
        "corpus": corpus_path.as_posix(),
        "embedding_model": model_name,
        "distance_metric": "cosine",
        "total_vectors": collection.count(),
        "vector_dimension": vector_dim,
    }
    manifest_path = db_dir.parent / "index_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sanity check query
    test_q = "Barang bagus sesuai pesanan tapi pengiriman agak lama"
    q_emb = embed_fn([test_q])[0]
    pol_res = collection.query(query_embeddings=[q_emb], n_results=2, where={"doc_type": "label_policy"})
    tr_res = collection.query(query_embeddings=[q_emb], n_results=2, where={"doc_type": "train_example"})

    print("\n=== INDEX SELESAI ===")
    print(f"Total vektor   : {collection.count()} (dimensi: {vector_dim})")
    print(f"Manifest       : {manifest_path.resolve()}")
    print(f"Test query     : {test_q!r}")
    print(f"Policy hits    : {pol_res['ids'][0]}")
    print(f"Train hits     : {tr_res['ids'][0]}")


if __name__ == "__main__":
    main()
