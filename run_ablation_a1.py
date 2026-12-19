"""Ablation A1: fixed vs heading_aware vs hierarchical chunking pada split val (100 baris).

Mengukur dan mencatat:
- passage_recall (@3 dan @5 pada policy chunks)
- index_size (jumlah chunk, ukuran file JSONL KB, jumlah vektor)
- context_length (mean dan p95 jumlah kata konteks yang dikirim ke LLM)
- groundedness (verbatim evidence rate & policy citation groundedness)
- macro_f1 (sentiment_macro_f1, emotion_macro_f1, abstain_rate)

Hasil disimpan di experiments/a1/:
- a1_fixed.jsonl, a1_heading_aware.jsonl, a1_hierarchical.jsonl (resumable)
- a1_summary.csv, a1_summary.md
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

MODES = ("fixed", "heading_aware", "hierarchical")
CORPUS_FILES = {
    "fixed": "rag_corpus/chunks_fixed.jsonl",
    "heading_aware": "rag_corpus/chunks.jsonl",
    "hierarchical": "rag_corpus/chunks_hierarchical.jsonl",
}

EXPECTED_POLICY_MARKERS = {
    "positive": ("Sentimen Positive", "positive"),
    "negative": ("Sentimen Negative", "negative"),
    "joy": ("Emosi Joy", "joy"),
    "sadness": ("Emosi Sadness", "sadness"),
    "anger": ("Emosi Anger", "anger"),
    "disgust": ("Emosi Disgust", "disgust"),
    "fear": ("Emosi Fear", "fear"),
}

SYSTEM_PROMPT = (
    "Anda adalah sistem Evidence-Aware Sentiment & Emotion Classification untuk ulasan produk e-commerce Indonesia.\n"
    "Gunakan HANYA aturan pada [POLICY CONTEXT] dan contoh pada [TRAIN EXAMPLES] untuk mengklasifikasikan [INPUT ULASAN].\n"
    "Aturan wajib:\n"
    "- sentiment: 'positive', 'negative', atau 'abstain'.\n"
    "- emotion: 'joy', 'sadness', 'anger', 'disgust', 'fear', atau 'abstain'.\n"
    "- Jika sentiment = 'abstain', maka emotion WAJIB 'abstain'.\n"
    "- evidence_sentiment dan evidence_emotion HARUS substring PERSIS (verbatim) dari [INPUT ULASAN] (kosongkan jika abstain).\n"
    "- policy_refs: daftar ID/bagian policy yang dirujuk dari [POLICY CONTEXT] (mis. ['B.1', 'C.1']).\n"
    "Balas HANYA JSON object valid:\n"
    '{"sentiment":"...","emotion":"...","evidence_sentiment":"...","evidence_emotion":"...","policy_refs":["..."],"rationale":"..."}'
)


def load_chunks(path: Path) -> tuple[list[dict], list[dict]]:
    policy_chunks, train_chunks = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            ch = json.loads(line)
            if ch["metadata"]["doc_type"] == "label_policy":
                policy_chunks.append(ch)
            else:
                train_chunks.append(ch)
    return policy_chunks, train_chunks


def check_policy_hit(retrieved_texts: list[str], retrieved_metas: list[dict], target_label: str) -> bool:
    heading_kw, label_kw = EXPECTED_POLICY_MARKERS[target_label]
    for txt, meta in zip(retrieved_texts, retrieved_metas):
        if meta.get("label_name") == label_kw:
            return True
        if heading_kw.lower() in txt.lower():
            return True
    return False


def build_context(mode: str, pol_hits: list[dict], tr_hits: list[dict]) -> tuple[str, list[str]]:
    if mode == "hierarchical":
        seen_parents = set()
        pol_blocks = []
        pol_ids = []
        for ch in pol_hits[:2]:
            pol_ids.append(ch["chunk_id"])
            p_head = ch["metadata"].get("parent_heading", "")
            p_ctx = ch["metadata"].get("parent_context", "")
            if p_ctx and p_head not in seen_parents:
                seen_parents.add(p_head)
                pol_blocks.append(f"[{ch['chunk_id']} | Parent: {p_head}]\n{p_ctx}")
            else:
                pol_blocks.append(f"[{ch['chunk_id']}]\n{ch['prompt_context']}")
    else:
        pol_ids = [ch["chunk_id"] for ch in pol_hits]
        pol_blocks = [f"[{ch['chunk_id']}]\n{ch['prompt_context']}" for ch in pol_hits]

    tr_blocks = [ch["prompt_context"] for ch in tr_hits]
    context = "[POLICY CONTEXT]\n" + "\n\n".join(pol_blocks) + "\n\n[TRAIN EXAMPLES]\n" + "\n\n".join(tr_blocks)
    return context, pol_ids


def check_context_groundedness(context_str: str, gold_s: str, gold_e: str) -> float:
    """Ukur groundedness konteks tanpa LLM: apakah kriteria operasional sentimen & emosi
    hadir utuh (tidak terpotong) di dalam konteks ter-retrieve.
    Skor 1.0 jika keduanya utuh, 0.5 jika salah satu, 0.0 jika tidak ada.
    """
    low = context_str.lower()
    s_head = EXPECTED_POLICY_MARKERS[gold_s][0].lower()
    e_head = EXPECTED_POLICY_MARKERS[gold_e][0].lower()
    # Untuk dianggap utuh (grounded), judul aturan DAN bagian kriteria/indikatornya harus sama-sama ada.
    s_ok = (s_head in low) and ("kriteria pemberian label" in low or "indikator tekstual" in low)
    e_ok = (e_head in low) and ("kriteria pemberian label" in low or "indikator tekstual" in low)
    return (int(s_ok) + int(e_ok)) / 2.0


def parse_llm_json(raw: str, ulasan: str) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"JSON object tidak ditemukan: {text[:200]}")
    obj = json.loads(m.group(0))
    sent = str(obj.get("sentiment", "")).strip().lower()
    emo = str(obj.get("emotion", "")).strip().lower()
    if sent not in {"positive", "negative", "abstain"}:
        raise ValueError(f"Sentiment tidak valid: {sent}")
    if emo not in {"joy", "sadness", "anger", "disgust", "fear", "abstain"}:
        raise ValueError(f"Emotion tidak valid: {emo}")
    if sent == "abstain":
        emo = "abstain"
    ev_s = str(obj.get("evidence_sentiment", "")).strip()
    ev_e = str(obj.get("evidence_emotion", "")).strip()
    refs = obj.get("policy_refs", [])
    if not isinstance(refs, list):
        refs = [str(refs)]
    return {
        "sentiment": sent,
        "emotion": emo,
        "evidence_sentiment": ev_s,
        "evidence_emotion": ev_e,
        "policy_refs": [str(r) for r in refs],
        "rationale": str(obj.get("rationale", "")).strip(),
        "ev_s_verbatim": (sent == "abstain") or (bool(ev_s) and ev_s.lower() in ulasan.lower()),
        "ev_e_verbatim": (emo == "abstain") or (bool(ev_e) and ev_e.lower() in ulasan.lower()),
    }


def make_llm_caller(tokens_path: Path):
    from openai import OpenAI
    cfg = json.load(tokens_path.open(encoding="utf-8"))
    m = cfg["members"][str(cfg["active_member"])]
    provider = m["provider"]
    model = m["model"]
    keys = [k for k in m["api_keys"] if k and not str(k).startswith("ISI_")]
    if not keys:
        raise ValueError("API key tidak ditemukan di api_tokens.json")

    if provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=keys[0])

        def call(user_prompt: str) -> str:
            r = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return r.text or ""
        return provider, model, call

    client = OpenAI(api_key=keys[0], base_url=m.get("base_url"))

    def call(user_prompt: str) -> str:
        r = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return r.choices[0].message.content or ""

    return provider, model, call


def main():
    parser = argparse.ArgumentParser(description="Jalankan Ablation A1 pada val.csv.")
    parser.add_argument("--val", default="data/splits/val.csv")
    parser.add_argument("--tokens", default="api_tokens.json")
    parser.add_argument("--out-dir", default="experiments/a1")
    parser.add_argument("--top-k-policy", type=int, default=3)
    parser.add_argument("--top-k-train", type=int, default=3)
    parser.add_argument("--eval-rows", type=int, default=100, help="Jumlah baris val untuk LLM (maks 100).")
    parser.add_argument("--sleep", type=float, default=2.2)
    parser.add_argument("--retriever", choices=("auto", "dense", "tfidf"), default="auto")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    val_df = pd.read_csv(args.val, encoding="utf-8-sig", keep_default_na=False).head(args.eval_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = None
    if args.retriever in ("auto", "dense"):
        try:
            from sentence_transformers import SentenceTransformer
            print("Memuat embedding model paraphrase-multilingual-MiniLM-L12-v2...")
            embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
        except Exception as err:
            if args.retriever == "dense":
                raise
            print(f"Dense embedder tidak dapat dimuat ({err}); beralih ke TF-IDF (1-2 gram).")

    val_queries = val_df["Ulasan"].tolist()
    q_embs = embedder.encode(val_queries, normalize_embeddings=True, show_progress_bar=False) if embedder else None

    provider, model_name, caller = ("none", "retrieval_only", None)
    if not args.retrieval_only:
        provider, model_name, caller = make_llm_caller(Path(args.tokens))
        print(f"LLM aktif: {provider} / {model_name}")

    summary_rows = []

    for mode in MODES:
        corpus_path = Path(CORPUS_FILES[mode])
        pol_chunks, tr_chunks = load_chunks(corpus_path)
        file_kb = round(corpus_path.stat().st_size / 1024, 2)

        if embedder is not None:
            pol_embs = embedder.encode([c["text_for_embedding"] for c in pol_chunks], normalize_embeddings=True, show_progress_bar=False)
            tr_embs = embedder.encode([c["text_for_embedding"] for c in tr_chunks], normalize_embeddings=True, show_progress_bar=False)
            pol_sims = q_embs @ pol_embs.T
            tr_sims = q_embs @ tr_embs.T
        else:
            vec_pol = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            pol_mat = vec_pol.fit_transform([c["text_for_embedding"] for c in pol_chunks])
            pol_sims = cosine_similarity(vec_pol.transform(val_queries), pol_mat)

            vec_tr = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            tr_mat = vec_tr.fit_transform([c["text_for_embedding"] for c in tr_chunks])
            tr_sims = cosine_similarity(vec_tr.transform(val_queries), tr_mat)

        log_path = out_dir / f"a1_{mode}.jsonl"
        existing: dict[str, dict] = {}
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["instance_id"]] = rec

        records: list[dict] = []
        sent_hits_3, emo_hits_3, sent_hits_5, emo_hits_5 = 0, 0, 0, 0
        ctx_words = []
        ctx_grounded_scores = []

        for idx, row in val_df.iterrows():
            iid = row["instance_id"]
            ulasan = row["Ulasan"]
            gold_s = row["sentimen"]
            gold_e = row["emosi"]

            top5_pol_idx = np.argsort(pol_sims[idx])[::-1][:5]
            top_tr_idx = np.argsort(tr_sims[idx])[::-1][:args.top_k_train]

            pol_hits_5 = [pol_chunks[i] for i in top5_pol_idx]
            pol_hits_k = pol_hits_5[:args.top_k_policy]
            tr_hits_k = [tr_chunks[i] for i in top_tr_idx]

            # Untuk hierarchical, hitung recall termasuk parent_context yang ikut masuk konteks.
            def texts_for_recall(hits):
                if mode == "hierarchical":
                    return [h["metadata"].get("parent_context", "") + "\n" + h["prompt_context"] for h in hits]
                return [h["prompt_context"] for h in hits]

            if check_policy_hit(texts_for_recall(pol_hits_k), [h["metadata"] for h in pol_hits_k], gold_s):
                sent_hits_3 += 1
            if check_policy_hit(texts_for_recall(pol_hits_k), [h["metadata"] for h in pol_hits_k], gold_e):
                emo_hits_3 += 1
            if check_policy_hit(texts_for_recall(pol_hits_5), [h["metadata"] for h in pol_hits_5], gold_s):
                sent_hits_5 += 1
            if check_policy_hit(texts_for_recall(pol_hits_5), [h["metadata"] for h in pol_hits_5], gold_e):
                emo_hits_5 += 1

            context_str, retrieved_pol_ids = build_context(mode, pol_hits_k, tr_hits_k)
            c_len = len(context_str.split())
            ctx_words.append(c_len)
            ctx_grounded_scores.append(check_context_groundedness(context_str, gold_s, gold_e))

            if iid in existing and not args.retrieval_only:
                rec = existing[iid]
                records.append(rec)
                continue

            rec = {
                "instance_id": iid,
                "mode": mode,
                "gold_sentiment": gold_s,
                "gold_emotion": gold_e,
                "retrieved_policy_ids": retrieved_pol_ids,
                "retrieved_train_ids": [h["chunk_id"] for h in tr_hits_k],
                "context_words": c_len,
            }

            if caller is not None:
                user_prompt = f"{context_str}\n\n[INPUT ULASAN]\n{ulasan}"
                for attempt in range(4):
                    try:
                        raw = caller(user_prompt)
                        pred = parse_llm_json(raw, ulasan)
                        # Cek apakah policy_refs merujuk chunk yang benar-benar ter-retrieve
                        ctx_low = context_str.lower()
                        ref_ok = bool(pred["policy_refs"]) and any(
                            r.lower().replace("policy::", "") in ctx_low for r in pred["policy_refs"]
                        )
                        rec["prediction"] = pred
                        rec["citation_grounded"] = ref_ok
                        break
                    except Exception as err:
                        if attempt == 3:
                            raise RuntimeError(
                                f"Gagal pada {mode} {iid}: {err}. Progres sudah tersimpan di {log_path}; "
                                "jalankan ulang setelah kuota reset atau ganti active_member di api_tokens.json."
                            ) from err
                        else:
                            time.sleep(min(20, 2 ** (attempt + 1)))
                time.sleep(args.sleep)

            records.append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n = len(val_df)
        p_recall_3 = (sent_hits_3 + emo_hits_3) / (2 * n)
        p_recall_5 = (sent_hits_5 + emo_hits_5) / (2 * n)

        row_sum = {
            "chunking_mode": mode,
            "total_chunks": len(pol_chunks) + len(tr_chunks),
            "policy_chunks": len(pol_chunks),
            "index_file_kb": file_kb,
            "passage_recall_at_3": round(p_recall_3, 4),
            "passage_recall_at_5": round(p_recall_5, 4),
            "context_words_mean": round(float(np.mean(ctx_words)), 1),
            "context_words_p95": round(float(np.percentile(ctx_words, 95)), 1),
            "context_groundedness": round(float(np.mean(ctx_grounded_scores)), 4),
        }

        if not args.retrieval_only:
            preds = [r["prediction"] for r in records]
            ev_verbatim = sum(1 for p in preds if p["ev_s_verbatim"] and p["ev_e_verbatim"]) / n
            cit_ground = sum(1 for r in records if r.get("citation_grounded", False)) / n
            abstain_s = sum(1 for p in preds if p["sentiment"] == "abstain") / n
            abstain_e = sum(1 for p in preds if p["emotion"] == "abstain") / n

            y_true_s = [r["gold_sentiment"] for r in records]
            y_pred_s = [p["sentiment"] for p in preds]
            y_true_e = [r["gold_emotion"] for r in records]
            y_pred_e = [p["emotion"] for p in preds]

            s_f1 = f1_score(y_true_s, y_pred_s, labels=["positive", "negative"], average="macro", zero_division=0)
            e_f1 = f1_score(y_true_e, y_pred_e, labels=["joy", "sadness", "anger", "disgust", "fear"], average="macro", zero_division=0)

            row_sum.update({
                "ev_verbatim_rate": round(ev_verbatim, 4),
                "citation_grounded_rate": round(cit_ground, 4),
                "sentiment_macro_f1": round(float(s_f1), 4),
                "emotion_macro_f1": round(float(e_f1), 4),
                "abstain_rate_sent": round(abstain_s, 4),
                "abstain_rate_emo": round(abstain_e, 4),
            })

        summary_rows.append(row_sum)
        print(f"[{mode}] selesai ->", row_sum)

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "a1_summary.csv", index=False, encoding="utf-8-sig")

    cols = list(sum_df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows_md = ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in sum_df.iterrows()]
    md_lines = [
        f"# Ablation A1 Summary (`val.csv`, n={len(val_df)}, model={provider}/{model_name})\n",
        header,
        sep,
        *rows_md,
        "",
    ]
    (out_dir / "a1_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\nRingkasan disimpan ke experiments/a1/a1_summary.csv dan a1_summary.md")


if __name__ == "__main__":
    main()
