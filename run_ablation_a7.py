"""Ablation A7 pada B3 Hybrid RAG: membandingkan 2 level token/context budget
(default 1500 vs 4000 token konteks untuk Qwen2.5-3B-Instruct).

Mengukur dan menyimpan:
- Pareto quality: sent_macro_f1, emo_macro_f1, sent_ev_support, emo_ev_support
- Latensi: avg_latency_ms, p95_latency_ms
- Biaya / token: avg_input_tokens, p95_input_tokens, total_tokens (input + output)

Hasil disimpan ke experiments/a7/:
- a7_b3_<split>_budget<B>_seed<S>.jsonl
- a7_summary.csv dan a7_summary.md
"""

import argparse
import json
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
import torch
from fastembed import TextEmbedding
from pydantic import ValidationError
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_b3 import EMOTION_CLASSES, SENTIMENT_CLASSES, check_exact_span
from llm_utils import (
    SentimentEmotionOutput,
    normalize_parsed_dict,
    parse_json_with_fallback,
)
from run_b3 import (
    CORPUS_PATH,
    MANIFEST_PATH,
    MODEL_NAME,
    RERANKER_MODEL,
    SimpleBM25,
    generate_one,
    load_corpus_by_type,
    resolve_csv_path,
    retrieve_b3,
    tokenize_bm25,
)


def build_budgeted_prompt(
    review_text: str,
    pol_ids: list[str],
    tr_ids: list[str],
    by_id: dict[str, dict],
    tokenizer,
    max_context_tokens: int,
) -> tuple[str, list[str], list[str]]:
    """Kemas konteks hierarchical policy + train examples hingga batas max_context_tokens."""
    seen_parents: set[str] = set()
    pol_candidates: list[tuple[str, str]] = []
    for cid in pol_ids:
        ch = by_id[cid]
        meta = ch["metadata"]
        p_head = meta.get("parent_heading", "")
        p_ctx = meta.get("parent_context", "")
        if p_ctx and p_head not in seen_parents:
            seen_parents.add(p_head)
            pol_candidates.append((cid, f"[{cid} | Parent: {p_head}]\n{p_ctx}"))
        elif not p_ctx:
            pol_candidates.append((cid, f"[{cid}]\n{ch['prompt_context']}"))

    tr_candidates = [(cid, by_id[cid]["prompt_context"]) for cid in tr_ids]

    used_pol_blocks: list[str] = []
    used_pol_ids: list[str] = []
    used_tr_blocks: list[str] = []
    used_tr_ids: list[str] = []
    used_tokens = 0

    def count_toks(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    # Selang-seling agar budget rendah tetap mendapat minimal 1-2 aturan policy dan contoh train.
    max_len = max(len(pol_candidates), len(tr_candidates))
    for i in range(max_len):
        if i < len(pol_candidates):
            cid, blk = pol_candidates[i]
            t = count_toks(blk)
            if used_tokens + t <= max_context_tokens or not used_pol_blocks:
                used_pol_blocks.append(blk)
                used_pol_ids.append(cid)
                used_tokens += t
        if i < len(tr_candidates):
            cid, blk = tr_candidates[i]
            t = count_toks(blk)
            if used_tokens + t <= max_context_tokens:
                used_tr_blocks.append(blk)
                used_tr_ids.append(cid)
                used_tokens += t

    policy_str = "\n\n".join(used_pol_blocks)
    train_str = "\n\n".join(used_tr_blocks)

    prompt = f"""Anda adalah analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Gunakan pedoman dan contoh referensi terverifikasi berikut untuk menentukan sentimen, emosi dominan (single-label), dan bukti kutipan teks:

=== PEDOMAN LABEL POLICY (HIERARCHICAL) ===
{policy_str}

=== CONTOH REFERENSI (TRAIN SPLIT) ===
{train_str}
=== AKHIR KONTEKS ===

Aturan output:
1. `sentimen`: HANYA pilih salah satu dari "positive", "negative", atau "abstain".
2. `emosi`: JSON array `[...]` berisi TEPAT 1 emosi dominan dari: "joy", "sadness", "anger", "disgust", "fear" (single-label), atau `[]` jika emosi abstain. Jika `sentimen` = "abstain", `emosi` WAJIB `[]`.
3. `sentiment_evidence`: string kutipan persis dari teks ulasan, TANPA tanda kutip tambahan di dalam string.
4. `emotion_evidence`: JSON array `[...]` berisi KUTIPAN PERSIS dari teks ulasan, TANPA tanda kutip tambahan di dalam string (BUKAN nama label).
5. `rationale`: alasan singkat (1-2 kalimat) yang mengacu pada bukti teks dan pedoman.
6. `guideline_version`: "v1.0".
7. `abstain_reason`: null jika tidak abstain, atau string alasan jika abstain.
8. Keluarkan HANYA satu objek JSON valid tanpa teks tambahan.

Ulasan: {review_text}
Output JSON:"""
    return prompt, used_pol_ids, used_tr_ids


def main():
    parser = argparse.ArgumentParser(description="Ablation A7: 2 level token/context budget pada B3.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--budgets", type=int, nargs=2, default=[1500, 4000], help="2 level budget token konteks (default: 1500 4000).")
    parser.add_argument("--pool-n", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--reranker", default=RERANKER_MODEL)
    parser.add_argument("--out-dir", default="experiments/a7")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(resolve_csv_path(args.split), encoding="utf-8-sig", keep_default_na=False)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    embed_model = TextEmbedding(model_name=manifest["embedding_model"])
    collection = chromadb.PersistentClient(path=manifest["db_dir"]).get_collection(manifest["collection"])

    policy_chunks, train_chunks, by_id = load_corpus_by_type(CORPUS_PATH)
    bm25_pol = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in policy_chunks])
    bm25_tr = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in train_chunks])

    reranker = None
    if args.reranker.lower() != "none":
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(args.reranker, device="cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    # Ambil kandidat urutan teratas sekali untuk semua budget agar variabelnya murni context budget
    retrieved_cache = []
    for _, row in df.iterrows():
        pol_ids, tr_ids, pol_q, ret_ms, rer_ms = retrieve_b3(
            str(row["Ulasan"]), embed_model, collection,
            bm25_pol, policy_chunks, bm25_tr, train_chunks,
            by_id, reranker, k_policy=10, k_train=25, pool_n=args.pool_n,
        )
        retrieved_cache.append((pol_ids, tr_ids, pol_q, ret_ms, rer_ms))

    summary_rows = []
    for budget in args.budgets:
        for seed in args.seeds:
            out_path = out_dir / f"a7_b3_{args.split}_budget{budget}_seed{seed}.jsonl"
            y_true_s, y_pred_s = [], []
            y_true_e, y_pred_e = [], []
            sent_ev_ok, emo_ev_ok, ev_tot_s, ev_tot_e = 0, 0, 0, 0
            in_toks, out_toks, lats = [], [], []
            parse_ok_cnt = 0

            with out_path.open("w", encoding="utf-8") as fout:
                for idx, row in df.iterrows():
                    ulasan = str(row["Ulasan"])
                    gold_s = str(row["sentimen"]).strip().lower()
                    gold_e = str(row["emosi"]).strip().lower()
                    pol_ids, tr_ids, _, ret_ms, rer_ms = retrieved_cache[idx]

                    prompt, used_pol, used_tr = build_budgeted_prompt(
                        ulasan, pol_ids, tr_ids, by_id, tokenizer, budget
                    )
                    raw_text, in_tok, out_tok, gen_ms = generate_one(model, tokenizer, prompt, seed)
                    tot_lat = round(ret_ms + rer_ms + gen_ms, 2)

                    in_toks.append(in_tok)
                    out_toks.append(out_tok)
                    lats.append(tot_lat)
                    y_true_s.append(gold_s)
                    y_true_e.append([1 if c == gold_e else 0 for c in EMOTION_CLASSES])

                    parsed_json, parse_ok, used_fallback = None, False, False
                    try:
                        raw_dict, used_fallback = parse_json_with_fallback(raw_text)
                        clean = normalize_parsed_dict(raw_dict)
                        parsed_json = SentimentEmotionOutput.model_validate(clean).model_dump()
                        parse_ok = True
                        parse_ok_cnt += 1
                    except (ValidationError, ValueError, TypeError):
                        pass

                    if parse_ok and parsed_json:
                        ps = str(parsed_json["sentimen"]).strip().lower()
                        pe = {str(x).lower() for x in (parsed_json.get("emosi") or [])}
                        y_pred_s.append(ps)
                        y_pred_e.append([1 if c in pe else 0 for c in EMOTION_CLASSES])
                        if ps != "abstain":
                            ev_tot_s += 1
                            if check_exact_span(parsed_json.get("sentiment_evidence"), ulasan):
                                sent_ev_ok += 1
                        if pe:
                            ev_tot_e += 1
                            evs = parsed_json.get("emotion_evidence") or []
                            if evs and all(check_exact_span(ev, ulasan) for ev in evs):
                                emo_ev_ok += 1
                    else:
                        y_pred_s.append("__parse_error__")
                        y_pred_e.append([0] * len(EMOTION_CLASSES))

                    fout.write(json.dumps({
                        "instance_id": str(row.get("instance_id", idx)),
                        "text": ulasan,
                        "gold_sentimen": gold_s,
                        "gold_emosi": gold_e,
                        "budget_tokens": budget,
                        "seed": seed,
                        "used_policy_ids": used_pol,
                        "used_train_ids": used_tr,
                        "raw_output": raw_text,
                        "parsed": parsed_json,
                        "parse_ok": parse_ok,
                        "used_json_fallback": used_fallback,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "latency_ms": tot_lat,
                    }, ensure_ascii=False) + "\n")

            n = len(df)
            s_f1 = f1_score(y_true_s, y_pred_s, labels=SENTIMENT_CLASSES, average="macro", zero_division=0)
            e_f1 = f1_score(y_true_e, y_pred_e, average="macro", zero_division=0)
            summary_rows.append({
                "budget_tokens": budget,
                "seed": seed,
                "parse_rate": round(parse_ok_cnt / n, 4),
                "sent_macro_f1": round(float(s_f1), 4),
                "emo_macro_f1": round(float(e_f1), 4),
                "sent_ev_support": round(sent_ev_ok / ev_tot_s if ev_tot_s else 0.0, 4),
                "emo_ev_support": round(emo_ev_ok / ev_tot_e if ev_tot_e else 0.0, 4),
                "avg_input_tokens": round(float(np.mean(in_toks)), 1),
                "p95_input_tokens": round(float(np.percentile(in_toks, 95)), 1),
                "total_tokens": int(sum(in_toks) + sum(out_toks)),
                "avg_latency_ms": round(float(np.mean(lats)), 1),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 1),
            })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "a7_summary.csv", index=False)
    print("\n=== Ablation A7 (B3 Token/Context Budget) Summary ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()