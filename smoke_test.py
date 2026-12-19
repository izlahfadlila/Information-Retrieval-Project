import json
import re
import time
import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field, ValidationError
from typing import List, Literal, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# 1. Konfigurasi Smoke Test
DATA_PATH = "FIXXX_merged_emotion.csv"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42
SAMPLES_PER_EMOTION = 2  # 2 x 5 emosi = 10 sampel
MAX_NEW_TOKENS = 256

# 2. Schema sesuai label FIXXX_merged_emotion.csv
class SentimentEmotionOutput(BaseModel):
    sentimen: Literal["positif", "negatif", "abstain"]
    emosi: List[Literal["joy", "sadness", "anger", "disgust", "fear"]] = Field(default_factory=list)
    sentiment_evidence: Optional[str] = None
    emotion_evidence: List[str] = Field(default_factory=list)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    guideline_version: str = "v1.0"
    abstain_reason: Optional[str] = None

# 3. Prompt B0 (Zero-Shot) & B1 (Structured + Few-Shot + Abstain)
B0_TEMPLATE = """Analisis sentimen dan emosi ulasan e-commerce berikut.
Kembalikan JSON dengan kunci: sentimen (positif/negatif/abstain), emosi (daftar dari: joy, sadness, anger, disgust, fear), sentiment_evidence, emotion_evidence, confidence, guideline_version, abstain_reason.

Ulasan: {text}
Output JSON:"""

B1_TEMPLATE = """Anda analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Pedoman (guideline_version: v1.0):
1. `sentimen`: "positif", "negatif", atau "abstain".
2. `emosi`: pilih satu atau lebih dari ["joy", "sadness", "anger", "disgust", "fear"].
3. `sentiment_evidence` dan `emotion_evidence` WAJIB berupa kutipan persis dari teks ulasan.
4. Jika teks sangat ambigu atau tidak punya bukti sentimen/emosi, isi `sentimen` = "abstain", kosongkan `emosi`, dan isi `abstain_reason`.
5. Keluarkan HANYA JSON valid.

Contoh:
Ulasan: "Barang sampai cepat banget, packing rapi, mantap!"
Output:
{{"sentimen": "positif", "emosi": ["joy"], "sentiment_evidence": "Barang sampai cepat banget, packing rapi, mantap", "emotion_evidence": ["mantap"], "confidence": 0.95, "guideline_version": "v1.0", "abstain_reason": null}}

Ulasan: "packing tidak rapih, isi berantakan, semoga kualitasnya ok"
Output:
{{"sentimen": "negatif", "emosi": ["fear"], "sentiment_evidence": "packing tidak rapih, isi berantakan", "emotion_evidence": ["semoga kualitasnya ok"], "confidence": 0.78, "guideline_version": "v1.0", "abstain_reason": null}}

Sekarang analisis:
Ulasan: {text}
Output JSON:"""

def extract_json_block(text: str) -> str:
    text = re.sub(r"```json\s*|```", "", text).strip()
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]

def load_sample_df(path: str, n_per_emotion: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    parts = [
        g.sample(n=min(len(g), n_per_emotion), random_state=seed)
        for _, g in df.groupby("emosi")
    ]
    return pd.concat(parts, ignore_index=True)

def run_smoke_test(mode: str, template: str, df_sample: pd.DataFrame, tokenizer, model):
    latencies = []
    parse_ok_count = 0
    in_tokens_list = []
    out_tokens_list = []

    print(f"\n--- Running Smoke Test: {mode} ({len(df_sample)} sampel) ---")
    for i, row in df_sample.iterrows():
        set_seed(SEED)
        messages = [
            {
                "role": "system",
                "content": "Kamu adalah analis NLP yang selalu menjawab HANYA dengan JSON valid sesuai skema.",
            },
            {"role": "user", "content": template.format(text=row["Ulasan"])},
        ]
        chat_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)
        in_tok = inputs.input_ids.shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        dt = time.perf_counter() - t0
        gen_ids = outputs[0][in_tok:]
        out_tok = gen_ids.shape[0]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        ok = False
        try:
            candidate = extract_json_block(raw_text)
            SentimentEmotionOutput.model_validate_json(candidate)
            ok = True
        except (ValidationError, ValueError):
            ok = False

        latencies.append(dt)
        in_tokens_list.append(in_tok)
        out_tokens_list.append(out_tok)
        if ok:
            parse_ok_count += 1

        print(f"[{i+1:02d}] {dt:.2f}s | tok(in/out): {in_tok}/{out_tok} | parse_ok={ok} | gold=({row['sentimen']}, {row['emosi']})")

    avg_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    est_300_min = (avg_lat * 300) / 60

    print(f"\nRingkasan {mode}:")
    print(f"  Parse rate    : {parse_ok_count}/{len(df_sample)} ({parse_ok_count/len(df_sample)*100:.0f}%)")
    print(f"  Avg latency   : {avg_lat:.2f} detik/item")
    print(f"  P95 latency   : {p95_lat:.2f} detik/item")
    print(f"  Avg tokens    : in={np.mean(in_tokens_list):.0f}, out={np.mean(out_tokens_list):.0f}")
    print(f"  Est. 100x3 run: ~{est_300_min:.1f} menit")

def main():
    device_info = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device_info} | Model: {MODEL_NAME}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    print(f"Load model selesai dalam {time.perf_counter() - t_load:.2f} detik.")

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"VRAM setelah load: {peak_gb:.2f} GB")

    df_sample = load_sample_df(DATA_PATH, SAMPLES_PER_EMOTION, SEED)
    run_smoke_test("B0", B0_TEMPLATE, df_sample, tokenizer, model)
    run_smoke_test("B1", B1_TEMPLATE, df_sample, tokenizer, model)

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"\nPeak VRAM total: {peak_gb:.2f} GB")

if __name__ == "__main__":
    main()