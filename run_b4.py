"""B4: Self-Corrective / Adaptive RAG pada base model Qwen/Qwen2.5-3B-Instruct.

Fitur pembeda dibanding B3 (base model, korpus, ChromaDB, BM25, dan reranker identik):
1. Query Planner (`adaptive` vs `fixed`):
   - Mengklasifikasikan kompleksitas ulasan ke slice: `easy`, `multi_hop`, `conflict`, `no_evidence`.
   - Menyesuaikan top-k (k_policy, k_train), pool kandidat, dan izin retry per slice.
2. Evidence Sufficiency Score:
   - Skor deterministik [0..1] dari skor reranker top-1/rata-rata, cakupan policy, dan kesepakatan contoh train.
3. Bounded Retrieval Retry (`--max-retries`, default 2):
   - Retry terbatas dengan query reformulasi terarah saat sufficiency rendah atau verifier gagal.
4. Independent Claim Verifier + Bounded Repair (`--verifier on|off`, `--max-repairs 1`):
   - Memeriksa dukungan evidence span verbatim, konsistensi abstain asimetris, dan indikasi konflik.
   - Jika gagal, melakukan repair terarah dengan umpan balik error dari verifier.
5. Calibrated Abstention:
   - Abstain beralasan saat sufficiency di bawah ambang atau evidence tetap tidak valid setelah retry/repair.

Contoh pemakaian:
  # Tuning / evaluasi di validation (seed 42):
  python run_b4.py --split val --seeds 42 --policy adaptive --verifier on --max-retries 2

  # Run final B4 di test (3 seed):
  python run_b4.py --split test --seeds 42 100 207 --policy adaptive --verifier on --max-retries 2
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
    strip_outer_quotes,
)
from run_b3 import (
    CORPUS_PATH,
    MANIFEST_PATH,
    MODEL_NAME,
    RERANKER_MODEL,
    SimpleBM25,
    expand_policy_query,
    generate_one,
    load_corpus_by_type,
    resolve_csv_path,
    rrf_fuse,
    tokenize_bm25,
)

RESULTS_DIR = Path("results/runs")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NEGATION_WORDS = {
    "tidak", "tdk", "tak", "gak", "ga", "gk", "nggak", "ngga",
    "enggak", "engga", "bukan", "belum", "blm", "kurang", "not", "no",
}
CONTRAST_WORDS = {"tapi", "tetapi", "namun", "cuma", "walaupun", "padahal", "tp", "malah", "meski"}
POS_HINT_WORDS = {
    "bagus", "mantap", "mantab", "puas", "oke", "ok", "recommended", "rekomen",
    "cepat", "cepet", "rapih", "rapi", "terima", "kasih", "makasih", "hebat",
    "keren", "suka", "ori", "sesuai", "top", "good", "nice", "best", "love",
}
NEG_HINT_WORDS = {
    "rusak", "jelek", "kecewa", "error", "palsu", "kw", "basi", "lama", "parah",
    "gagal", "cacat", "patah", "copot", "karatan", "kotor", "hancur", "ancur",
    "emosi", "penipuan", "bohong", "nyesel", "kapok", "buruk", "mledak", "meledak",
    "takut", "khawatir", "ngeri", "bahaya", "sia", "worst", "bad", "broken",
}
STRONG_ABSTAIN_PATTERNS = ("#name?", "n/a", "null", "-")


def norm_text(s: str) -> str:
    s = " ".join(str(s).lower().split())
    # Rapikan spasi di sekitar tanda baca agar 'bgt ,' cocok dengan 'bgt,'
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+([)\]}])", r"\1", s)
    return s


def check_verbatim_span(span: str | None, text: str) -> bool:
    if not span:
        return False
    return norm_text(strip_outer_quotes(span)) in norm_text(text)


def sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def classify_query_slice(ulasan: str) -> str:
    """Klasifikasikan ulasan ke slice untuk adaptive planner dan evaluasi A6.

    Slice:
    - `no_evidence`: teks rusak/terlalu pendek, atau pertanyaan informatif murni tanpa kata afektif/evaluatif.
    - `conflict`: ada sinyal positif & negatif bersamaan (potensi sarkasme/mixed) atau konjungsi kontras + polaritas ganda.
    - `multi_hop`: ada negasi atau konjungsi kontras atau teks panjang (>25 kata) yang butuh penalaran klausa.
    - `easy`: ulasan langsung tanpa negasi, kontras, atau ambiguitas kuat.
    """
    raw = str(ulasan).strip()
    low = raw.lower()
    tokens = set(tokenize_bm25(low))
    n_words = len(tokens)

    if not raw or low in STRONG_ABSTAIN_PATTERNS or n_words <= 1:
        return "no_evidence"

    has_pos = bool(tokens & POS_HINT_WORDS)
    has_neg = bool(tokens & NEG_HINT_WORDS)
    has_negation = bool(tokens & NEGATION_WORDS)
    has_contrast = bool(tokens & CONTRAST_WORDS)
    is_question = "?" in raw

    if is_question and not (has_pos or has_neg):
        return "no_evidence"
    if (has_pos and has_neg) or (has_contrast and (has_pos or has_neg) and has_negation):
        return "conflict"
    if has_contrast or has_negation or n_words > 25 or (is_question and (has_pos or has_neg)):
        return "multi_hop"
    return "easy"


def plan_retrieval(ulasan: str, policy_mode: str = "adaptive", max_retries: int = 2) -> dict:
    """Tentukan parameter retrieval berdasarkan mode kebijakan (`adaptive` vs `fixed`)."""
    slice_name = classify_query_slice(ulasan)

    if policy_mode == "fixed":
        return {
            "slice": slice_name,
            "policy_mode": "fixed",
            "k_policy": 3,
            "k_train": 7,
            "pool_n": 15,
            "max_retries_allowed": max_retries,
            "extra_terms": "",
        }

    # Mode adaptive: hemat budget di `easy`, fokus policy & retry penuh di kasus sulit.
    if slice_name == "easy":
        return {
            "slice": slice_name,
            "policy_mode": "adaptive",
            "k_policy": 1,
            "k_train": 3,
            "pool_n": 10,
            "max_retries_allowed": min(1, max_retries),
            "extra_terms": "",
        }
    if slice_name == "no_evidence":
        return {
            "slice": slice_name,
            "policy_mode": "adaptive",
            "k_policy": 3,
            "k_train": 3,
            "pool_n": 15,
            "max_retries_allowed": max_retries,
            "extra_terms": "abstain pertanyaan informatif tanpa polaritas insufficient text",
        }
    if slice_name == "conflict":
        return {
            "slice": slice_name,
            "policy_mode": "adaptive",
            "k_policy": 3,
            "k_train": 7,
            "pool_n": 20,
            "max_retries_allowed": max_retries,
            "extra_terms": "konjungsi kontras opini ganda sarkasme ironi tie-breaker emosi dominan",
        }
    # multi_hop
    return {
        "slice": slice_name,
        "policy_mode": "adaptive",
        "k_policy": 3,
        "k_train": 6,
        "pool_n": 18,
        "max_retries_allowed": max_retries,
        "extra_terms": "negasi membalik polaritas klausa utama aturan dominansi",
    }


def reformulate_query_for_retry(
    ulasan: str,
    attempt: int,
    slice_name: str,
    verifier_issues: list[str],
) -> tuple[str, str]:
    """Bangun query reformulasi untuk bounded retry (attempt 1 dan attempt 2)."""
    base_pol_q = expand_policy_query(ulasan)
    if attempt == 1:
        hints = ["emosi dominan joy sadness anger disgust fear", "bukti span verbatim"]
        if slice_name in {"conflict", "multi_hop"}:
            hints.append("sarkasme negasi konjungsi kontras klausa akhir")
        if any("evidence" in x for x in verifier_issues):
            hints.append("aturan kutipan bukti eksak")
        extra = " ; ".join(hints)
        return f"{base_pol_q} | retry1: {extra}", f"{ulasan} {extra}"

    # attempt >= 2: perluas cakupan ke kebijakan abstention & kelas emosi minoritas (fear/disgust/anger)
    extra = "abstain tidak ada polaritas fear cemas khawatir disgust muak anger marah kualitas produk"
    return f"{base_pol_q} | retry2: {extra}", f"{ulasan} {extra}"


def retrieve_b4(
    policy_query: str,
    train_query: str,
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
    """Hybrid retrieval (Dense + BM25 + RRF + Cross-Encoder Rerank) dengan skor sufficiency."""
    t_ret0 = time.perf_counter()

    q_pol_vec, q_tr_vec = list(embed_model.embed([policy_query, train_query]))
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

    pol_bm25_scores = bm25_policy.get_scores(tokenize_bm25(policy_query))
    pol_bm25 = [
        policy_chunks[i]["chunk_id"]
        for i in sorted(range(len(policy_chunks)), key=lambda i: pol_bm25_scores[i], reverse=True)[:pool_n]
    ]

    tr_bm25_scores = bm25_train.get_scores(tokenize_bm25(train_query))
    tr_bm25 = [
        train_chunks[i]["chunk_id"]
        for i in sorted(range(len(train_chunks)), key=lambda i: tr_bm25_scores[i], reverse=True)[:pool_n]
    ]

    pol_fused = rrf_fuse(pol_dense, pol_bm25)[:pool_n]
    tr_fused = rrf_fuse(tr_dense, tr_bm25)[:pool_n]
    retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0

    t_rer0 = time.perf_counter()
    if reranker is not None:
        pol_pairs = [(policy_query, by_id[cid]["text_for_embedding"]) for cid in pol_fused]
        pol_ce = [float(s) for s in reranker.predict(pol_pairs)]
        pol_ranked_pairs = sorted(zip(pol_fused, pol_ce), key=lambda x: x[1], reverse=True)

        tr_pairs = [(train_query, by_id[cid]["text_for_embedding"]) for cid in tr_fused]
        tr_ce = [float(s) for s in reranker.predict(tr_pairs)]
        tr_ranked_pairs = sorted(zip(tr_fused, tr_ce), key=lambda x: x[1], reverse=True)
    else:
        pol_ranked_pairs = [(cid, 1.0 / (rank + 1)) for rank, cid in enumerate(pol_fused)]
        tr_ranked_pairs = [(cid, 1.0 / (rank + 1)) for rank, cid in enumerate(tr_fused)]
    rerank_ms = (time.perf_counter() - t_rer0) * 1000.0

    pol_ids = [cid for cid, _ in pol_ranked_pairs[:k_policy]]
    pol_scores = [sc for _, sc in pol_ranked_pairs[:k_policy]]
    tr_ids = [cid for cid, _ in tr_ranked_pairs[:k_train]]
    tr_scores = [sc for _, sc in tr_ranked_pairs[:k_train]]

    return pol_ids, tr_ids, pol_scores, tr_scores, round(retrieval_ms, 2), round(rerank_ms, 2)


def compute_sufficiency_score(
    pol_ids: list[str],
    tr_ids: list[str],
    pol_scores: list[float],
    tr_scores: list[float],
    by_id: dict[str, dict],
    slice_name: str,
    using_reranker: bool,
) -> float:
    """Hitung skor kecukupan bukti [0..1] dari skor retrieval, cakupan policy, dan konsensus train."""
    if not pol_ids or not tr_ids:
        return 0.0

    if using_reranker:
        pol_sig = sigmoid(pol_scores[0])
        tr_sig = sigmoid(tr_scores[0])
    else:
        pol_sig = min(1.0, pol_scores[0] * 1.2)
        tr_sig = min(1.0, tr_scores[0] * 1.2)

    # Konsensus label sentimen di contoh train yang ter-retrieve
    tr_sents = [
        str(by_id[cid]["metadata"].get("sentiment") or by_id[cid]["metadata"].get("sentimen") or "").lower()
        for cid in tr_ids
    ]
    tr_sents = [s for s in tr_sents if s]
    if tr_sents:
        top_cnt = Counter(tr_sents).most_common(1)[0][1]
        agreement = top_cnt / len(tr_sents)
    else:
        agreement = 0.5

    # Cek cakupan policy untuk slice sulit
    pol_coverage = 1.0
    if slice_name == "no_evidence":
        pol_coverage = 1.0 if any("G." in cid or "B.3" in cid for cid in pol_ids) else 0.55
    elif slice_name in {"conflict", "multi_hop"}:
        pol_coverage = 1.0 if len(pol_ids) >= 2 else 0.7

    score = 0.35 * pol_sig + 0.35 * tr_sig + 0.15 * agreement + 0.15 * pol_coverage
    return round(max(0.0, min(1.0, score)), 4)


def build_b4_prompt(
    review_text: str,
    pol_ids: list[str],
    tr_ids: list[str],
    by_id: dict[str, dict],
    slice_name: str,
    sufficiency_score: float,
    repair_issues: list[str] | None = None,
    previous_raw: str | None = None,
) -> str:
    """Bangun prompt B4 dengan parent_context deduplikasi dan umpan balik repair opsional."""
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

    repair_section = ""
    if repair_issues:
        issue_bullets = "\n".join(f"- {iss}" for iss in repair_issues)
        prev_snip = (previous_raw or "")[:400]
        repair_section = f"""

=== PERBAIKAN WAJIB (VERIFIER FEEDBACK) ===
Output sebelumnya ditolak oleh verifier karena masalah berikut:
{issue_bullets}
Cuplikan output sebelumnya:
{prev_snip}
Instruksi perbaikan:
- Jika label `sentimen` dan `emosi` sebelumnya sudah sesuai dengan isi ulasan dan pedoman, PERTAHANKAN label tersebut.
- JANGAN mengubah label menjadi `"abstain"` atau `[]` hanya karena salah ketik atau beda spasi pada kutipan evidence.
- Cukup salin ulang kutipan evidence secara persis dari teks ulasan tanpa tanda kutip tambahan di dalam string."""

    return f"""Anda adalah analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Info planner: slice=`{slice_name}`, evidence_sufficiency={sufficiency_score:.2f}.
Gunakan pedoman dan contoh referensi terverifikasi berikut untuk menentukan sentimen, emosi dominan (single-label), dan bukti kutipan teks:

=== PEDOMAN LABEL POLICY (HIERARCHICAL) ===
{policy_str}

=== CONTOH REFERENSI (TRAIN SPLIT) ===
{train_str}
=== AKHIR KONTEKS ==={repair_section}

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


def verify_prediction(
    parsed: dict | None,
    review_text: str,
    sufficiency_score: float,
    suff_threshold: float,
) -> tuple[bool, list[str]]:
    """Independent deterministic claim verifier untuk output B4."""
    issues: list[str] = []
    if parsed is None:
        return False, ["schema_parse_failed"]

    sent = str(parsed.get("sentimen", "")).strip().lower()
    emos = [str(e).strip().lower() for e in (parsed.get("emosi") or [])]

    if sent == "abstain":
        if emos:
            issues.append("abstain_violation_non_empty_emotion")
        if not parsed.get("abstain_reason"):
            issues.append("missing_abstain_reason")
    else:
        sent_ev = parsed.get("sentiment_evidence")
        if not sent_ev or not check_verbatim_span(sent_ev, review_text):
            issues.append("invalid_sentiment_evidence_span")

    if emos:
        emo_evs = parsed.get("emotion_evidence") or []
        if not emo_evs or not all(check_verbatim_span(ev, review_text) for ev in emo_evs):
            issues.append("invalid_emotion_evidence_span")

    # Peringatan konflik kasar: sentimen positif tetapi teks memuat keluhan keras tanpa sinyal positif
    tokens = set(tokenize_bm25(review_text))
    if (
        sent == "positive"
        and len(tokens & NEG_HINT_WORDS) >= 2
        and not (tokens & POS_HINT_WORDS)
        and not (tokens & CONTRAST_WORDS)
    ):
        issues.append("potential_polarity_conflict")

    if sufficiency_score < suff_threshold and sent != "abstain":
        issues.append(f"low_evidence_sufficiency({sufficiency_score:.2f}<{suff_threshold:.2f})")

    return (len(issues) == 0), issues


def parse_llm_output(raw_text: str) -> tuple[dict | None, bool, bool, str | None]:
    """Return (parsed_dict, parse_ok, used_fallback, parse_error)."""
    try:
        raw_dict, used_fallback = parse_json_with_fallback(raw_text)
        clean_dict = normalize_parsed_dict(raw_dict)
        validated = SentimentEmotionOutput.model_validate(clean_dict)
        return validated.model_dump(), True, used_fallback, None
    except (ValidationError, ValueError, TypeError) as e:
        return None, False, False, str(e)


def make_abstain_fallback(reason: str, base_parsed: dict | None = None) -> dict:
    return {
        "sentimen": "abstain",
        "emosi": [],
        "sentiment_evidence": None,
        "emotion_evidence": [],
        "rationale": (base_parsed or {}).get("rationale") or f"Abstain oleh verifier karena {reason}.",
        "confidence": (base_parsed or {}).get("confidence"),
        "guideline_version": "v1.0",
        "abstain_reason": reason,
    }


def load_b4_components(reranker_name: str = RERANKER_MODEL):
    """Muat model, tokenizer, embedding, ChromaDB, BM25, dan reranker sekali saja."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    embed_model = TextEmbedding(model_name=manifest["embedding_model"])
    collection = chromadb.PersistentClient(path=manifest["db_dir"]).get_collection(manifest["collection"])

    policy_chunks, train_chunks, by_id = load_corpus_by_type(CORPUS_PATH)
    bm25_policy = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in policy_chunks])
    bm25_train = SimpleBM25([tokenize_bm25(c["text_for_embedding"]) for c in train_chunks])

    reranker = None
    if reranker_name.lower() != "none":
        from sentence_transformers import CrossEncoder
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading CrossEncoder reranker: {reranker_name} ({device})...")
        reranker = CrossEncoder(reranker_name, device=device)

    print(f"Loading LLM: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    return {
        "embed_model": embed_model,
        "collection": collection,
        "policy_chunks": policy_chunks,
        "train_chunks": train_chunks,
        "by_id": by_id,
        "bm25_policy": bm25_policy,
        "bm25_train": bm25_train,
        "reranker": reranker,
        "reranker_name": reranker_name,
        "tokenizer": tokenizer,
        "model": model,
    }


def run_b4_experiment(
    components: dict,
    split: str,
    seeds: list[int],
    policy_mode: str = "adaptive",
    verifier_mode: str = "on",
    max_retries: int = 2,
    max_repairs: int = 1,
    suff_threshold: float = 0.55,
    abstain_threshold: float = 0.40,
    out_dir: Path = RESULTS_DIR,
    prefix_override: str = "",
    config_id: str = "B4",
    adapter_path: str | None = None,
) -> list[Path]:
    """Jalankan eksperimen B4 (juga dipakai langsung oleh skrip ablasi A3 dan A6)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(resolve_csv_path(split), encoding="utf-8-sig", keep_default_na=False)
    using_reranker = components["reranker"] is not None
    verifier_enabled = verifier_mode == "on"

    output_paths: list[Path] = []
    prefix = prefix_override or f"{config_id}_{split}_{policy_mode}_ver{verifier_mode}_r{max_retries}"

    for seed in seeds:
        out_path = out_dir / f"{prefix}_seed{seed}.jsonl"
        print(f"\n=== [{prefix}] seed={seed} | {len(df)} baris -> {out_path} ===")
        parse_ok_count = 0

        with out_path.open("w", encoding="utf-8") as fout:
            for idx, row in df.iterrows():
                review_text = str(row["Ulasan"])
                text_id = str(row.get("instance_id", idx))
                gold_sent = str(row.get("sentimen", "")).strip().lower()
                gold_emo = str(row.get("emosi", "")).strip().lower()

                plan = plan_retrieval(review_text, policy_mode=policy_mode, max_retries=max_retries)
                slice_name = plan["slice"]
                max_ret_allowed = plan["max_retries_allowed"]

                total_ret_ms = 0.0
                total_rer_ms = 0.0
                total_gen_ms = 0.0
                total_in_tok = 0
                total_out_tok = 0
                llm_calls = 0
                repair_count = 0
                attempt_history: list[dict] = []

                last_issues: list[str] = []
                best_record: dict | None = None
                attempt0_parsed: dict | None = None
                attempt0_ok = False

                for attempt in range(max_ret_allowed + 1):
                    if attempt == 0:
                        base_pol_q = expand_policy_query(review_text)
                        if plan["extra_terms"]:
                            pol_q = f"{base_pol_q} | plan: {plan['extra_terms']}"
                        else:
                            pol_q = base_pol_q
                        tr_q = review_text
                        k_pol, k_tr, pool_n = plan["k_policy"], plan["k_train"], plan["pool_n"]
                    else:
                        pol_q, tr_q = reformulate_query_for_retry(review_text, attempt, slice_name, last_issues)
                        k_pol = min(4, plan["k_policy"] + attempt)
                        k_tr = min(10, plan["k_train"] + 2 * attempt)
                        pool_n = min(25, plan["pool_n"] + 5 * attempt)

                    pol_ids, tr_ids, pol_scores, tr_scores, ret_ms, rer_ms = retrieve_b4(
                        pol_q, tr_q,
                        components["embed_model"], components["collection"],
                        components["bm25_policy"], components["policy_chunks"],
                        components["bm25_train"], components["train_chunks"],
                        components["by_id"], components["reranker"],
                        k_policy=k_pol, k_train=k_tr, pool_n=pool_n,
                    )
                    total_ret_ms += ret_ms
                    total_rer_ms += rer_ms

                    sufficiency = compute_sufficiency_score(
                        pol_ids, tr_ids, pol_scores, tr_scores,
                        components["by_id"], slice_name, using_reranker,
                    )

                    prompt = build_b4_prompt(
                        review_text, pol_ids, tr_ids, components["by_id"],
                        slice_name, sufficiency,
                    )
                    raw_text, in_tok, out_tok, gen_ms = generate_one(
                        components["model"], components["tokenizer"], prompt, seed + attempt
                    )
                    llm_calls += 1
                    total_in_tok += in_tok
                    total_out_tok += out_tok
                    total_gen_ms += gen_ms

                    parsed, parse_ok, used_fb, parse_err = parse_llm_output(raw_text)

                    if verifier_enabled:
                        ver_ok, issues = verify_prediction(parsed, review_text, sufficiency, suff_threshold)
                    else:
                        ver_ok, issues = parse_ok, ([] if parse_ok else ["schema_parse_failed"])

                    # Bounded repair jika verifier aktif dan ada isu yang bisa diperbaiki
                    if verifier_enabled and not ver_ok and max_repairs > 0:
                        for rep in range(max_repairs):
                            repair_prompt = build_b4_prompt(
                                review_text, pol_ids, tr_ids, components["by_id"],
                                slice_name, sufficiency,
                                repair_issues=issues, previous_raw=raw_text,
                            )
                            rep_raw, rep_in, rep_out, rep_ms = generate_one(
                                components["model"], components["tokenizer"], repair_prompt, seed + attempt * 10 + rep + 1
                            )
                            llm_calls += 1
                            repair_count += 1
                            total_in_tok += rep_in
                            total_out_tok += rep_out
                            total_gen_ms += rep_ms

                            rep_parsed, rep_ok, rep_fb, rep_err = parse_llm_output(rep_raw)
                            rep_ver_ok, rep_issues = verify_prediction(rep_parsed, review_text, sufficiency, suff_threshold)
                            # Ambil hasil repair jika lebih bersih (ver_ok atau isu berkurang)
                            if rep_ver_ok or (rep_ok and (not parse_ok or len(rep_issues) < len(issues))):
                                raw_text, parsed, parse_ok, used_fb, parse_err = rep_raw, rep_parsed, rep_ok, rep_fb, rep_err
                                ver_ok, issues = rep_ver_ok, rep_issues
                            if ver_ok:
                                break

                    if attempt == 0:
                        attempt0_parsed = parsed
                        attempt0_ok = ver_ok

                    step_info = {
                        "attempt": attempt,
                        "policy_query": pol_q,
                        "train_query": tr_q,
                        "k_policy": k_pol,
                        "k_train": k_tr,
                        "retrieved_policy_ids": pol_ids,
                        "retrieved_train_ids": tr_ids,
                        "sufficiency_score": sufficiency,
                        "parse_ok": parse_ok,
                        "used_json_fallback": used_fb,
                        "verifier_ok": ver_ok,
                        "verifier_issues": issues,
                    }
                    attempt_history.append(step_info)
                    last_issues = issues

                    # Pilih kandidat terbaik sejauh ini
                    if best_record is None or ver_ok or (parse_ok and not best_record["parse_ok"]):
                        best_record = {
                            "attempt": attempt,
                            "pol_ids": pol_ids,
                            "tr_ids": tr_ids,
                            "sufficiency": sufficiency,
                            "raw_text": raw_text,
                            "parsed": parsed,
                            "parse_ok": parse_ok,
                            "used_fb": used_fb,
                            "parse_err": parse_err,
                            "ver_ok": ver_ok,
                            "issues": issues,
                        }

                    # Berhenti lebih awal jika verifier lolos (atau jika mode non-verifier sudah parse_ok dan sufficient)
                    if verifier_enabled:
                        if ver_ok:
                            break
                    else:
                        if parse_ok and sufficiency >= suff_threshold:
                            break

                assert best_record is not None
                final_parsed = best_record["parsed"]
                final_parse_ok = best_record["parse_ok"]
                abstained_by_guard = False

                # Calibrated abstention: hanya paksa abstain jika parse gagal atau sufficiency di bawah ambang.
                # Jangan menimpa label valid dengan sufficiency cukup hanya karena typo minor di kutipan;
                # isu verifier tetap dicatat di `verifier_issues` untuk audit.
                if verifier_enabled and not best_record["ver_ok"]:
                    if (not final_parse_ok) or best_record["sufficiency"] < abstain_threshold:
                        reason = (
                            "insufficient_evidence_after_retry"
                            if best_record["sufficiency"] < abstain_threshold
                            else "schema_parse_failed_after_retry"
                        )
                        final_parsed = make_abstain_fallback(reason, final_parsed)
                        final_parse_ok = True
                        abstained_by_guard = True

                if final_parse_ok:
                    parse_ok_count += 1

                retry_count = len(attempt_history) - 1
                record = {
                    "config_id": config_id,
                    "adapter_path": adapter_path,
                    "split": split,
                    "policy_mode": policy_mode,
                    "verifier_mode": verifier_mode,
                    "max_retries": max_retries,
                    "suff_threshold": suff_threshold,
                    "abstain_threshold": abstain_threshold,
                    "query_slice": slice_name,
                    "seed": seed,
                    "model_name": MODEL_NAME,
                    "reranker_model": components["reranker_name"],
                    "prompt_version": f"{config_id.lower()}-{policy_mode}-ver{verifier_mode}-r{max_retries}",
                    "text_id": text_id,
                    "text": review_text,
                    "gold_sentimen": gold_sent,
                    "gold_emosi": gold_emo,
                    "retrieved_policy_ids": best_record["pol_ids"],
                    "retrieved_train_ids": best_record["tr_ids"],
                    "retrieved_doc_ids": best_record["pol_ids"] + best_record["tr_ids"],
                    "sufficiency_score": best_record["sufficiency"],
                    "attempt0_ok": attempt0_ok,
                    "attempt0_parsed": attempt0_parsed,
                    "retry_triggered": retry_count > 0,
                    "retry_count": retry_count,
                    "repair_count": repair_count,
                    "selected_attempt": best_record["attempt"],
                    "verifier_ok": best_record["ver_ok"],
                    "verifier_issues": best_record["issues"],
                    "abstained_by_guard": abstained_by_guard,
                    "attempt_history": attempt_history,
                    "raw_output": best_record["raw_text"],
                    "parsed": final_parsed,
                    "parse_ok": final_parse_ok,
                    "used_json_fallback": best_record["used_fb"],
                    "parse_error": best_record["parse_err"],
                    "llm_calls": llm_calls,
                    "input_tokens": total_in_tok,
                    "output_tokens": total_out_tok,
                    "retrieval_ms": round(total_ret_ms, 2),
                    "rerank_ms": round(total_rer_ms, 2),
                    "generation_ms": round(total_gen_ms, 2),
                    "latency_ms": round(total_ret_ms + total_rer_ms + total_gen_ms, 2),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (idx + 1) % 20 == 0 or (idx + 1) == len(df):
                    print(f"  Progress: {idx + 1}/{len(df)} | parse_ok={parse_ok_count}/{idx + 1}")

        output_paths.append(out_path)

    return output_paths


def main():
    parser = argparse.ArgumentParser(description="Jalankan B4 Self-Corrective / Adaptive RAG.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--policy", choices=["adaptive", "fixed"], default="adaptive")
    parser.add_argument("--verifier", choices=["on", "off"], default="on")
    parser.add_argument("--max-retries", type=int, default=2, help="Batas maksimum retrieval retry (default: 2).")
    parser.add_argument("--max-repairs", type=int, default=1, help="Batas repair LLM per attempt (default: 1).")
    parser.add_argument("--suff-threshold", type=float, default=0.55)
    parser.add_argument("--abstain-threshold", type=float, default=0.40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--reranker", default=RERANKER_MODEL, help="Nama CrossEncoder model atau 'none'.")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    components = load_b4_components(args.reranker)
    prefix = f"B4_{args.tag}" if args.tag else f"B4_{args.split}_{args.policy}_ver{args.verifier}_r{args.max_retries}"
    run_b4_experiment(
        components=components,
        split=args.split,
        seeds=args.seeds,
        policy_mode=args.policy,
        verifier_mode=args.verifier,
        max_retries=args.max_retries,
        max_repairs=args.max_repairs,
        suff_threshold=args.suff_threshold,
        abstain_threshold=args.abstain_threshold,
        out_dir=RESULTS_DIR,
        prefix_override=prefix,
    )


if __name__ == "__main__":
    main()
