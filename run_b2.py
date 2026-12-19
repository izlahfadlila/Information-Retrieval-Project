import argparse
import json
import time
from pathlib import Path

import chromadb
import pandas as pd
import torch
from fastembed import TextEmbedding
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_utils import (
    SentimentEmotionOutput,
    extract_json_block,
    normalize_parsed_dict,
)

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MANIFEST_PATH = Path("vector_db/index_manifest.json")
RESULTS_DIR = Path("results/runs")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_retriever(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    embed_model = TextEmbedding(model_name=manifest["embedding_model"])
    client = chromadb.PersistentClient(path=manifest["db_dir"])
    collection = client.get_collection(name=manifest["collection"])
    return embed_model, collection, manifest


def retrieve_top_k(embed_model, collection, query_text: str, k: int):
    q_vec = list(embed_model.embed([query_text]))[0].tolist()
    res = collection.query(
        query_embeddings=[q_vec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = res["documents"][0] if res["documents"] else []
    ids = res["ids"][0] if res["ids"] else []
    dists = res["distances"][0] if res["distances"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    return ids, docs, dists, metas


def build_b2_prompt(
    review_text: str,
    retrieved_docs: list[str],
    retrieved_ids: list[str],
    retrieved_metas: list[dict] | None = None,
) -> str:
    ctx_blocks = []
    metas = retrieved_metas or [{} for _ in retrieved_ids]
    for i, (doc_id, doc, meta) in enumerate(zip(retrieved_ids, retrieved_docs, metas), start=1):
        content = (meta.get("prompt_context") or doc).strip()
        ctx_blocks.append(f"[Dokumen {i} | id={doc_id}]\n{content}")
    context_str = "\n\n".join(ctx_blocks)

    return f"""Anda adalah analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Gunakan informasi referensi yang diambil dari basis pengetahuan berikut untuk menentukan sentimen, emosi, dan bukti kutipan teks:

=== KONTEKS REFERENSI (TOP-K RAG) ===
{context_str}
=== AKHIR KONTEKS ===

Aturan output:
1. `sentimen`: HANYA pilih salah satu dari "positive", "negative", atau "abstain".
2. `emosi`: JSON array `[...]` berisi TEPAT 1 emosi dominan dari: "joy", "sadness", "anger", "disgust", "fear" (single-label, bukan lebih dari 1), atau `[]` jika emosi abstain. Jika `sentimen` = "abstain", `emosi` WAJIB `[]`. Jangan gunakan label lain seperti "neutral" atau "disappointment".
3. `sentiment_evidence`: string kutipan persis dari teks ulasan.
4. `emotion_evidence`: JSON array `[...]` berisi KUTIPAN PERSIS dari teks ulasan yang mendukung emosi (BUKAN nama label seperti "sadness" atau "anger"). Contoh salah: `["sadness"]`. Contoh benar: `["baterai cepat habis"]`.
5. `rationale`: alasan singkat (1-2 kalimat) yang mengacu pada bukti kutipan dan dokumen referensi.
6. `guideline_version`: "v1.0".
7. `abstain_reason`: null jika tidak abstain, atau string alasan jika abstain.
8. Keluarkan HANYA satu objek JSON valid tanpa teks tambahan.

Ulasan: {review_text}
Output JSON:"""


def resolve_csv_path(split: str) -> Path:
    candidates = [
        Path(f"data/splits/{split}.csv"),
        Path(f"data/{split}.csv"),
        Path(f"{split}.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"File {split}.csv tidak ditemukan di data/splits/, data/, maupun root.")


def get_text_col(df: pd.DataFrame) -> str:
    for col in ["Ulasan", "text", "ulasan"]:
        if col in df.columns:
            return col
    raise ValueError(f"Kolom teks tidak ditemukan. Kolom tersedia: {list(df.columns)}")


def get_id_col(df: pd.DataFrame) -> str:
    for col in ["instance_id", "text_id", "Id Produk", "id"]:
        if col in df.columns:
            return col
    return ""


def generate_one(model, tokenizer, prompt: str, seed: int, max_new_tokens: int = 220):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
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
    latency_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = outputs[0][input_tokens:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    output_tokens = int(gen_ids.shape[0])
    return raw_text, input_tokens, output_tokens, round(latency_ms, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--tag", type=str, default="", help="Opsional, misal val_k5")
    args = parser.parse_args()

    csv_path = resolve_csv_path(args.split)
    df = pd.read_csv(csv_path)
    text_col = get_text_col(df)
    id_col = get_id_col(df)

    print(f"Loading retriever dari {MANIFEST_PATH}...")
    embed_model, collection, manifest = load_retriever(MANIFEST_PATH)
    print(f"Retriever siap: {manifest['collection']} ({manifest['total_vectors']} vektor)")

    print(f"Loading LLM: {MODEL_NAME}")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    print(f"Model siap dalam {time.perf_counter() - t_load:.2f} detik.")

    # Retrieval dilakukan sekali per baris agar konsisten di semua seed
    retrieved_cache = []
    for _, row in df.iterrows():
        q = str(row[text_col])
        ids, docs, dists, metas = retrieve_top_k(embed_model, collection, q, k=args.k)
        retrieved_cache.append((ids, docs, [round(float(d), 4) for d in dists], metas))

    prefix = f"B2_{args.tag}" if args.tag else f"B2_{args.split}_k{args.k}"

    for seed in args.seeds:
        out_path = RESULTS_DIR / f"{prefix}_seed{seed}.jsonl"
        print(f"\n=== [{prefix}] seed={seed} | {len(df)} baris ({csv_path}) -> {out_path} ===")
        parse_ok_count = 0
        latencies = []

        with out_path.open("w", encoding="utf-8") as fout:
            for idx, row in df.iterrows():
                review_text = str(row[text_col])
                text_id = str(row[id_col]) if id_col else str(idx)
                gold_sent = str(row.get("sentimen", "")).strip().lower()
                gold_emo = str(row.get("emosi", "")).strip().lower()

                r_ids, r_docs, r_dists, r_metas = retrieved_cache[idx]
                prompt = build_b2_prompt(review_text, r_docs, r_ids, r_metas)
                raw_text, in_tok, out_tok, lat_ms = generate_one(model, tokenizer, prompt, seed)
                latencies.append(lat_ms)

                parsed_json = None
                parse_ok = False
                parse_error = None
                try:
                    candidate = extract_json_block(raw_text)
                    raw_dict = json.loads(candidate)
                    clean_dict = normalize_parsed_dict(raw_dict)
                    validated = SentimentEmotionOutput.model_validate(clean_dict)
                    parsed_json = validated.model_dump()
                    parse_ok = True
                    parse_ok_count += 1
                except (ValidationError, ValueError, TypeError) as e:
                    parse_error = str(e)

                record = {
                    "config_id": "B2",
                    "split": args.split,
                    "top_k": args.k,
                    "seed": seed,
                    "model_name": MODEL_NAME,
                    "prompt_version": f"b2-naive-rag-k{args.k}",
                    "text_id": text_id,
                    "text": review_text,
                    "gold_sentimen": gold_sent,
                    "gold_emosi": gold_emo,
                    "retrieved_doc_ids": r_ids,
                    "retrieved_distances": r_dists,
                    "raw_output": raw_text,
                    "parsed": parsed_json,
                    "parse_ok": parse_ok,
                    "parse_error": parse_error,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency_ms": lat_ms,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (idx + 1) % 20 == 0 or (idx + 1) == len(df):
                    print(f"  Progress: {idx + 1}/{len(df)} | parse_ok={parse_ok_count}/{idx + 1}")

        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        print(
            f"Selesai {out_path} | Parse rate: {parse_ok_count}/{len(df)} "
            f"({100.0 * parse_ok_count / len(df):.1f}%) | Avg latency: {avg_lat/1000:.2f}s/item"
        )


if __name__ == "__main__":
    main()