"""B3: Hybrid RAG (BM25 + Dense ChromaDB + RRF Fusion + Cross-Encoder Reranker + Metadata Filter)
dengan Rule-based Query Expansion untuk label_policy dan Hierarchical parent_context.

Alur penggunaan (konsisten dengan B2: k=5, k=7, k=10):
1. Tuning top-k di validation:
   python run_b3.py --split val --k 5 --seeds 42
   python run_b3.py --split val --k 7 --seeds 42
   python run_b3.py --split val --k 10 --seeds 42
   python evaluate_b3.py --split val

2. Jalankan k terbaik di test dengan 3 seed:
   python run_b3.py --split test --k 7 --seeds 42 100 207
   python evaluate_b3.py --split test
"""

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import chromadb
import pandas as pd
import torch
from fastembed import TextEmbedding
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_utils import (
    SentimentEmotionOutput,
    normalize_parsed_dict,
    parse_json_with_fallback,
)

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
MANIFEST_PATH = Path("vector_db/index_manifest.json")
CORPUS_PATH = Path("rag_corpus/chunks_hierarchical.jsonl")
RESULTS_DIR = Path("results/runs")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


class SimpleBM25:
    """BM25Okapi ringan tanpa ketergantungan eksternal (sama persis formulanya dengan rank_bm25)."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs = [Counter(doc) for doc in corpus_tokens]
        self.doc_len = [len(doc) for doc in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 1.0

        df: Counter[str] = Counter()
        for doc in self.doc_freqs:
            for term in doc:
                df[term] += 1
        self.idf = {
            term: math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        for q in query_tokens:
            if q not in self.idf:
                continue
            idf = self.idf[q]
            for i, freq_map in enumerate(self.doc_freqs):
                tf = freq_map.get(q, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def expand_policy_query(ulasan: str) -> str:
    """Rule-based Query Expansion ringan khusus untuk mencari dokumen label_policy."""
    low = str(ulasan).lower()
    tokens = set(tokenize_bm25(low))
    expansions = []

    if tokens & {"tidak", "tdk", "tak", "gak", "ga", "gk", "nggak", "ngga", "enggak", "engga", "bukan", "belum", "blm", "kurang", "not", "no"}:
        expansions.append("negasi membalik polaritas tidak sesuai")
    if tokens & {"tapi", "tetapi", "namun", "cuma", "walaupun", "padahal", "tp", "malah"}:
        expansions.append("konjungsi kontras opini ganda tie-breaker kualitas produk")
    has_pos = bool(tokens & {"mantap", "bagus", "hebat", "terima", "kasih", "makasih", "selamat", "oke"})
    has_neg = bool(tokens & {"error", "rusak", "jelek", "kecewa", "basi", "lama", "parah", "palsu", "gagal", "hahaha", "emosi"})
    if has_pos and has_neg:
        expansions.append("sarkasme ironi keluhan")
    if tokens & {"takut", "khawatir", "ngeri", "ngeriii", "trauma", "meledak", "mledak", "ori", "kw", "garansi", "ragu", "meragukan", "semoga", "bahaya"}:
        expansions.append("fear cemas khawatir keaslian berbahaya")
    if tokens & {"jelek", "karatan", "kotor", "sablon", "sablonan", "ancur", "malu", "berantakan", "copot"} or "not ok" in low:
        expansions.append("disgust muak kualitas buruk tidak layak")
    if tokens & {"penjual", "kurir", "penipuan", "tolong", "cek", "silent", "emosi"} or "bad response" in low or re.search(r"\b[A-Z]{4,}\b", ulasan):
        expansions.append("anger marah kesal menyalahkan penjual kurir")
    if "?" in ulasan and not (has_pos or has_neg):
        expansions.append("abstain pertanyaan informatif tanpa polaritas")

    if not expansions:
        return ulasan
    return f"{ulasan} | aturan: {' ; '.join(expansions)}"


def load_corpus_by_type(corpus_path: Path) -> tuple[list[dict], list[dict], dict[str, dict]]:
    policy_chunks, train_chunks = [], []
    by_id: dict[str, dict] = {}
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ch = json.loads(line)
            by_id[ch["chunk_id"]] = ch
            if ch["metadata"].get("doc_type") == "label_policy":
                policy_chunks.append(ch)
            elif ch["metadata"].get("doc_type") == "train_example" and ch["metadata"].get("split") == "train":
                train_chunks.append(ch)
    return policy_chunks, train_chunks, by_id


def rrf_fuse(dense_ids: list[str], bm25_ids: list[str], rrf_k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for rank, did in enumerate(dense_ids, start=1):
        scores[did] = scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
    for rank, did in enumerate(bm25_ids, start=1):
        scores[did] = scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
    return [did for did, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def retrieve_b3(
    query_text: str,
    embed_model: TextEmbedding,
    collection,
    bm25_policy: SimpleBM25,
    policy_chunks: list[dict],
    bm25_train: SimpleBM25,
    train_chunks: list[dict],
    by_id: dict[str, dict],
    reranker,
    k_policy: int,
    k_train: int,
    pool_n: int = 15,
):
    t_ret0 = time.perf_counter()
    policy_query = expand_policy_query(query_text)

    # 1. Dense search terpisah dengan metadata filter (doc_type)
    q_pol_vec, q_tr_vec = list(embed_model.embed([policy_query, query_text]))
    pol_dense = collection.query(
        query_embeddings=[q_pol_vec.tolist()],
        n_results=min(pool_n, len(policy_chunks)),
        where={"doc_type": "label_policy"},
    )["ids"][0]
    tr_dense = collection.query(
        query_embeddings=[q_tr_vec.tolist()],
        n_results=min(pool_n, len(train_chunks)),
        where={"$and": [{"doc_type": "train_example"}, {"split": "train"}]},
    )["ids"][0]

    # 2. BM25 search terpisah per doc_type
    pol_scores = bm25_policy.get_scores(tokenize_bm25(policy_query))
    pol_bm25 = [policy_chunks[i]["chunk_id"] for i in sorted(range(len(policy_chunks)), key=lambda i: pol_scores[i], reverse=True)[:pool_n]]

    tr_scores = bm25_train.get_scores(tokenize_bm25(query_text))
    tr_bm25 = [train_chunks[i]["chunk_id"] for i in sorted(range(len(train_chunks)), key=lambda i: tr_scores[i], reverse=True)[:pool_n]]

    # 3. RRF Fusion
    pol_fused = rrf_fuse(pol_dense, pol_bm25)[:pool_n]
    tr_fused = rrf_fuse(tr_dense, tr_bm25)[:pool_n]
    retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0

    # 4. Cross-Encoder Reranking
    t_rer0 = time.perf_counter()
    if reranker is not None:
        pol_pairs = [(policy_query, by_id[cid]["text_for_embedding"]) for cid in pol_fused]
        pol_ce = reranker.predict(pol_pairs)
        pol_ranked = [cid for cid, _ in sorted(zip(pol_fused, pol_ce), key=lambda x: x[1], reverse=True)]

        tr_pairs = [(query_text, by_id[cid]["text_for_embedding"]) for cid in tr_fused]
        tr_ce = reranker.predict(tr_pairs)
        tr_ranked = [cid for cid, _ in sorted(zip(tr_fused, tr_ce), key=lambda x: x[1], reverse=True)]
    else:
        pol_ranked = pol_fused
        tr_ranked = tr_fused
    rerank_ms = (time.perf_counter() - t_rer0) * 1000.0

    final_pol_ids = pol_ranked[:k_policy]
    final_tr_ids = tr_ranked[:k_train]
    return final_pol_ids, final_tr_ids, policy_query, round(retrieval_ms, 2), round(rerank_ms, 2)


def build_b3_prompt(
    review_text: str,
    pol_ids: list[str],
    tr_ids: list[str],
    by_id: dict[str, dict],
) -> str:
    # Hierarchical expand: ekspansi ke parent_context dengan deduplikasi parent_heading
    seen_parents: set[str] = set()
    pol_blocks: list[str] = []
    for cid in pol_ids:
        ch = by_id[cid]
        meta = ch["metadata"]
        p_head = meta.get("parent_heading", "")
        p_ctx = meta.get("parent_context", "")
        if p_ctx and p_head not in seen_parents:
            seen_parents.add(p_head)
            pol_blocks.append(f"[{cid} | Parent: {p_head}]\n{p_ctx}")
        elif not p_ctx:
            pol_blocks.append(f"[{cid}]\n{ch['prompt_context']}")

    tr_blocks = [by_id[cid]["prompt_context"] for cid in tr_ids]
    policy_str = "\n\n".join(pol_blocks)
    train_str = "\n\n".join(tr_blocks)

    return f"""Anda adalah analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Gunakan pedoman dan contoh referensi terverifikasi berikut untuk menentukan sentimen, emosi dominan (single-label), dan bukti kutipan teks:

=== PEDOMAN LABEL POLICY (HIERARCHICAL) ===
{policy_str}

=== CONTOH REFERENSI (TRAIN SPLIT) ===
{train_str}
=== AKHIR KONTEKS ===

Aturan output:
1. `sentimen`: HANYA pilih salah satu dari "positive", "negative", atau "abstain".
2. `emosi`: JSON array `[...]` berisi TEPAT 1 emosi dominan dari: "joy", "sadness", "anger", "disgust", "fear" (single-label, bukan lebih dari 1), atau `[]` jika emosi abstain. Jika `sentimen` = "abstain", `emosi` WAJIB `[]`.
3. `sentiment_evidence`: string kutipan persis dari teks ulasan, TANPA tanda kutip tambahan di dalam string.
4. `emotion_evidence`: JSON array `[...]` berisi KUTIPAN PERSIS dari teks ulasan yang mendukung emosi, TANPA tanda kutip tambahan di dalam string (BUKAN nama label seperti "sadness").
5. `rationale`: alasan singkat (1-2 kalimat) yang mengacu pada bukti teks dan pedoman.
6. `guideline_version`: "v1.0".
7. `abstain_reason`: null jika tidak abstain, atau string alasan jika abstain.
8. Keluarkan HANYA satu objek JSON valid tanpa teks tambahan.

Ulasan: {review_text}
Output JSON:"""


def resolve_csv_path(split: str) -> Path:
    for p in (Path(f"data/splits/{split}.csv"), Path(f"data/{split}.csv"), Path(f"{split}.csv")):
        if p.exists():
            return p
    raise FileNotFoundError(f"File {split}.csv tidak ditemukan.")


def generate_one(model, tokenizer, prompt: str, seed: int, max_new_tokens: int = 240):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    input_tokens = int(inputs["input_ids"].shape[1])

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ms = (time.perf_counter() - t0) * 1000.0
    gen_ids = outputs[0][input_tokens:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return raw_text, input_tokens, int(gen_ids.shape[0]), round(gen_ms, 2)


def main():
    parser = argparse.ArgumentParser(description="Jalankan B3 Hybrid RAG (BM25 + Dense + RRF + Reranker + Metadata Filter).")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=7, help="Total dokumen konteks (mis. 5, 7, 10; sama seperti B2).")
    parser.add_argument("--k-policy", type=int, default=None, help="Opsional: override jumlah chunk policy.")
    parser.add_argument("--k-train", type=int, default=None, help="Opsional: override jumlah contoh train.")
    parser.add_argument("--pool-n", type=int, default=15, help="Jumlah kandidat per retriever sebelum RRF & Rerank.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--reranker", default=RERANKER_MODEL, help="Nama CrossEncoder model atau 'none'.")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    if args.k_policy is not None and args.k_train is not None:
        k_policy, k_train = args.k_policy, args.k_train
    else:
        k_policy = args.k_policy if args.k_policy is not None else min(3, max(1, args.k // 2))
        k_train = args.k_train if args.k_train is not None else max(1, args.k - k_policy)
    total_k = k_policy + k_train

    csv_path = resolve_csv_path(args.split)
    df = pd.read_csv(csv_path, encoding="utf-8-sig", keep_default_na=False)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    embed_model = TextEmbedding(model_name=manifest["embedding_model"])
    collection = chromadb.PersistentClient(path=manifest["db_dir"]).get_collection(manifest["collection"])

    policy_chunks, train_chunks, by_id = load_corpus_by_type(CORPUS_PATH)
    bm25_policy = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in policy_chunks])
    bm25_train = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in train_chunks])

    reranker = None
    if args.reranker.lower() != "none":
        from sentence_transformers import CrossEncoder
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading CrossEncoder reranker: {args.reranker} ({device})...")
        reranker = CrossEncoder(args.reranker, device=device)

    print(f"Loading LLM: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    # Retrieval + Rerank dilakukan sekali per baris agar konsisten di semua seed
    retrieved_cache = []
    for _, row in df.iterrows():
        q = str(row["Ulasan"])
        pol_ids, tr_ids, pol_q, ret_ms, rer_ms = retrieve_b3(
            q, embed_model, collection,
            bm25_policy, policy_chunks,
            bm25_train, train_chunks,
            by_id, reranker,
            k_policy=k_policy, k_train=k_train, pool_n=args.pool_n,
        )
        retrieved_cache.append((pol_ids, tr_ids, pol_q, ret_ms, rer_ms))

    prefix = f"B3_{args.tag}" if args.tag else f"B3_{args.split}_k{total_k}"

    for seed in args.seeds:
        out_path = RESULTS_DIR / f"{prefix}_seed{seed}.jsonl"
        print(f"\n=== [{prefix}] seed={seed} | {len(df)} baris -> {out_path} ===")
        parse_ok_count = 0

        with out_path.open("w", encoding="utf-8") as fout:
            for idx, row in df.iterrows():
                review_text = str(row["Ulasan"])
                text_id = str(row.get("instance_id", idx))
                gold_sent = str(row.get("sentimen", "")).strip().lower()
                gold_emo = str(row.get("emosi", "")).strip().lower()

                pol_ids, tr_ids, pol_q, ret_ms, rer_ms = retrieved_cache[idx]
                prompt = build_b3_prompt(review_text, pol_ids, tr_ids, by_id)
                raw_text, in_tok, out_tok, gen_ms = generate_one(model, tokenizer, prompt, seed)

                parsed_json, parse_ok, parse_error = None, False, None
                used_fallback = False
                try:
                    raw_dict, used_fallback = parse_json_with_fallback(raw_text)
                    clean_dict = normalize_parsed_dict(raw_dict)
                    validated = SentimentEmotionOutput.model_validate(clean_dict)
                    parsed_json = validated.model_dump()
                    parse_ok = True
                    parse_ok_count += 1
                except (ValidationError, ValueError, TypeError) as e:
                    parse_error = str(e)

                record = {
                    "config_id": "B3",
                    "split": args.split,
                    "k_policy": k_policy,
                    "k_train": k_train,
                    "top_k": total_k,
                    "seed": seed,
                    "model_name": MODEL_NAME,
                    "reranker_model": args.reranker,
                    "prompt_version": f"b3-hybrid-rag-k{total_k}",
                    "text_id": text_id,
                    "text": review_text,
                    "gold_sentimen": gold_sent,
                    "gold_emosi": gold_emo,
                    "rewritten_policy_query": pol_q,
                    "retrieved_policy_ids": pol_ids,
                    "retrieved_train_ids": tr_ids,
                    "retrieved_doc_ids": pol_ids + tr_ids,
                    "raw_output": raw_text,
                    "parsed": parsed_json,
                    "parse_ok": parse_ok,
                    "used_json_fallback": used_fallback,
                    "parse_error": parse_error,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "retrieval_ms": ret_ms,
                    "rerank_ms": rer_ms,
                    "generation_ms": gen_ms,
                    "latency_ms": round(ret_ms + rer_ms + gen_ms, 2),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (idx + 1) % 20 == 0 or (idx + 1) == len(df):
                    print(f"  Progress: {idx + 1}/{len(df)} | parse_ok={parse_ok_count}/{idx + 1}")


if __name__ == "__main__":
    main()
