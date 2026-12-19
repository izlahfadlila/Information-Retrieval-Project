"""Ablation A2: dense vs bm25 vs hybrid vs hybrid_rerank pada qrels identik (val.csv + qrels_val.tsv).
Melaporkan Recall@5, Recall@10, nDCG@10, MRR@10, serta tambahan latensi retrieval/rerank.
"""

import argparse
import json
import time
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
from fastembed import TextEmbedding

from evaluate_b3 import compute_ir_metrics_at_k, load_qrels
from run_b3 import (
    CORPUS_PATH,
    MANIFEST_PATH,
    RERANKER_MODEL,
    SimpleBM25,
    expand_policy_query,
    load_corpus_by_type,
    rrf_fuse,
    tokenize_bm25,
)


def main():
    parser = argparse.ArgumentParser(description="Jalankan Ablation A2 pada val.csv + qrels_val.tsv.")
    parser.add_argument("--val", default="data/splits/val.csv")
    parser.add_argument("--qrels", default="benchmark/qrels_val.tsv")
    parser.add_argument("--reranker", default=RERANKER_MODEL, help="Model CrossEncoder atau 'none'.")
    parser.add_argument("--out-dir", default="experiments/a2")
    parser.add_argument("--pool-n", type=int, default=15)
    args = parser.parse_args()

    val_df = pd.read_csv(args.val, encoding="utf-8-sig", keep_default_na=False)
    qrels = load_qrels(Path(args.qrels))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    embed_model = TextEmbedding(model_name=manifest["embedding_model"])
    collection = chromadb.PersistentClient(path=manifest["db_dir"]).get_collection(manifest["collection"])
    policy_chunks, train_chunks, by_id = load_corpus_by_type(CORPUS_PATH)

    bm25_pol = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in policy_chunks])
    bm25_tr = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in train_chunks])

    reranker = None
    if args.reranker.lower() != "none":
        import torch
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(args.reranker, device="cuda" if torch.cuda.is_available() else "cpu")

    modes = ["dense", "bm25", "hybrid", "hybrid_rerank"] if reranker else ["dense", "bm25", "hybrid"]
    summary = []

    for mode in modes:
        r5s, r10s, mrr10s, ndcg10s, lats = [], [], [], [], []
        for _, row in val_df.iterrows():
            qid = str(row["instance_id"])
            if qid not in qrels:
                continue
            q = str(row["Ulasan"])
            pq = expand_policy_query(q)
            t0 = time.perf_counter()

            if mode in ("dense", "hybrid", "hybrid_rerank"):
                q_pv, q_tv = list(embed_model.embed([pq, q]))
                p_dense = collection.query(query_embeddings=[q_pv.tolist()], n_results=min(args.pool_n, len(policy_chunks)), where={"doc_type": "label_policy"})["ids"][0]
                t_dense = collection.query(query_embeddings=[q_tv.tolist()], n_results=min(args.pool_n, len(train_chunks)), where={"$and": [{"doc_type": "train_example"}, {"split": "train"}]})["ids"][0]
            if mode in ("bm25", "hybrid", "hybrid_rerank"):
                ps = bm25_pol.get_scores(tokenize_bm25(pq))
                p_bm25 = [policy_chunks[i]["chunk_id"] for i in sorted(range(len(policy_chunks)), key=lambda i: ps[i], reverse=True)[:args.pool_n]]
                ts = bm25_tr.get_scores(tokenize_bm25(q))
                t_bm25 = [train_chunks[i]["chunk_id"] for i in sorted(range(len(train_chunks)), key=lambda i: ts[i], reverse=True)[:args.pool_n]]

            if mode == "dense":
                p_res, t_res = p_dense, t_dense
            elif mode == "bm25":
                p_res, t_res = p_bm25, t_bm25
            else:
                p_res = rrf_fuse(p_dense, p_bm25)[:args.pool_n]
                t_res = rrf_fuse(t_dense, t_bm25)[:args.pool_n]
                if mode == "hybrid_rerank":
                    p_sc = reranker.predict([(pq, by_id[c]["text_for_embedding"]) for c in p_res])
                    p_res = [c for c, _ in sorted(zip(p_res, p_sc), key=lambda x: x[1], reverse=True)]
                    t_sc = reranker.predict([(q, by_id[c]["text_for_embedding"]) for c in t_res])
                    t_res = [c for c, _ in sorted(zip(t_res, t_sc), key=lambda x: x[1], reverse=True)]

            lats.append((time.perf_counter() - t0) * 1000.0)
            # Gabungkan selang-seling top policy & top train agar cutoff @5 dan @10 mewakili keduanya
            merged_ids = []
            for i in range(max(len(p_res), len(t_res))):
                if i < len(p_res):
                    merged_ids.append(p_res[i])
                if i < len(t_res):
                    merged_ids.append(t_res[i])

            m5 = compute_ir_metrics_at_k(merged_ids, qrels[qid], 5)
            m10 = compute_ir_metrics_at_k(merged_ids, qrels[qid], 10)
            if m5 and m10:
                r5s.append(m5[0])
                r10s.append(m10[0])
                mrr10s.append(m10[1])
                ndcg10s.append(m10[2])

        summary.append({
            "mode": mode,
            "n_queries": len(r10s),
            "recall_at_5": round(float(np.mean(r5s)), 4),
            "recall_at_10": round(float(np.mean(r10s)), 4),
            "ndcg_at_10": round(float(np.mean(ndcg10s)), 4),
            "mrr_at_10": round(float(np.mean(mrr10s)), 4),
            "avg_latency_ms": round(float(np.mean(lats)), 2),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(out_dir / "a2_summary.csv", index=False)
    print("\n=== Ablation A2 Summary ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
