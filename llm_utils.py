import ast
import json
import re
import time
from pathlib import Path
from typing import List, Literal, Optional

import pandas as pd
import torch
from pydantic import BaseModel, Field, ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_SEEDS = [42, 100, 207]
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.2
TOP_P = 0.9


class SentimentEmotionOutput(BaseModel):
    sentimen: Literal["positive", "negative", "abstain"]
    emosi: List[Literal["joy", "sadness", "anger", "disgust", "fear"]] = Field(
        default_factory=list,
        max_length=1,
    )
    sentiment_evidence: Optional[str] = None
    emotion_evidence: List[str] = Field(default_factory=list)
    rationale: Optional[str] = None
    confidence: Optional[float] = None
    guideline_version: str = "v1.0"
    abstain_reason: Optional[str] = None

ALLOWED_EMOTIONS = {"joy", "sadness", "anger", "disgust", "fear"}


def strip_outer_quotes(value: str) -> str:
    """Hapus tanda kutip pembungkus berlebih dari evidence span tanpa mengubah isi teks."""
    s = str(value).strip()
    while len(s) >= 2 and (
        (s[0] == '"' and s[-1] == '"')
        or (s[0] == "'" and s[-1] == "'")
        or (s[0] == "\u201c" and s[-1] == "\u201d")
        or (s[0] == "\u2018" and s[-1] == "\u2019")
    ):
        s = s[1:-1].strip()
    return s


def parse_json_with_fallback(raw_text: str) -> tuple[dict, bool]:
    """Parse objek JSON dari output LLM dengan fallback ast.literal_eval untuk kutip tunggal.

    Mengembalikan (parsed_dict, used_fallback).
    """
    candidate = extract_json_block(raw_text)
    try:
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            raise ValueError("Output JSON bukan objek dictionary.")
        return parsed, False
    except ValueError:
        py_candidate = re.sub(
            r'([:\[,]\s*)(null|true|false)\b',
            lambda m: m.group(1) + {"null": "None", "true": "True", "false": "False"}[m.group(2)],
            candidate,
        )
        try:
            parsed = ast.literal_eval(py_candidate)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"JSON & fallback literal_eval gagal: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Output fallback bukan objek dictionary.")
        return parsed, True


def normalize_parsed_dict(data: dict) -> dict:
    # 1. Pemetaan alias nama kunci (Inggris -> Indonesia sesuai skema)
    key_aliases = {
        "sentiment": "sentimen",
        "emotions": "emosi",
        "emotion": "emosi",
    }
    for old_key, new_key in key_aliases.items():
        if old_key in data and new_key not in data:
            data[new_key] = data.pop(old_key)

    # 2. Normalisasi nilai sentimen (lowercase + alias Indonesia -> Inggris)
    sent_aliases = {
        "positif": "positive",
        "negatif": "negative",
        "netral": "abstain",
        "neutral": "abstain",
    }
    sent = data.get("sentimen")
    if isinstance(sent, list) and len(sent) > 0:
        sent = sent[0]
    if isinstance(sent, str):
        sent_clean = sent.strip().lower()
        data["sentimen"] = sent_aliases.get(sent_clean, sent_clean)

    # 3. Normalisasi emosi: pastikan list, lowercase, dan hanya ambil yang valid
    emo = data.get("emosi")
    if isinstance(emo, str):
        emo_list = [e.strip().lower() for e in emo.split(",") if e.strip()]
    elif isinstance(emo, list):
        emo_list = [str(e).strip().lower() for e in emo if str(e).strip()]
    else:
        emo_list = []
    # Filter hanya ke 5 kelas baku, hapus duplikat, dan batasi single-label (maksimal 1 emosi)
    unique_emos = list(dict.fromkeys(e for e in emo_list if e in ALLOWED_EMOTIONS))
    data["emosi"] = unique_emos[:1]

    # Aturan abstain asimetris: jika sentimen abstain, emosi wajib abstain ([])
    if data.get("sentimen") == "abstain":
        data["emosi"] = []
        data["emotion_evidence"] = []

    # 4. Pastikan sentiment_evidence berupa string bersih tanpa kutip pembungkus berlebih (atau None)
    se = data.get("sentiment_evidence")
    if isinstance(se, list):
        data["sentiment_evidence"] = strip_outer_quotes(" ".join(str(x) for x in se if x)) or None
    elif isinstance(se, str):
        data["sentiment_evidence"] = strip_outer_quotes(se) or None

    # 5. Pastikan emotion_evidence berupa list of string bersih tanpa kutip pembungkus berlebih
    ee = data.get("emotion_evidence")
    if data.get("sentimen") == "abstain" or not data.get("emosi"):
        data["emotion_evidence"] = []
    elif isinstance(ee, str):
        cleaned = strip_outer_quotes(ee)
        data["emotion_evidence"] = [cleaned] if cleaned else []
    elif isinstance(ee, list):
        cleaned_list = [strip_outer_quotes(x) for x in ee if str(x).strip()]
        data["emotion_evidence"] = [x for x in cleaned_list if x]
    else:
        data["emotion_evidence"] = []

    if data.get("rationale") is not None:
        data["rationale"] = str(data["rationale"]).strip() or None

    return data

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


def resolve_column(df: pd.DataFrame, candidates: List[str], required: bool = True) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    if required:
        raise ValueError(f"Kolom tidak ditemukan. Cari salah satu dari {candidates}, ada: {list(df.columns)}")
    return None


def load_model(model_name: str = BASE_MODEL):
    print(f"Loading model: {model_name}")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    print(f"Model siap dalam {time.perf_counter() - t0:.2f} detik.")
    return tokenizer, model


def run_experiment(
    config_id: str,
    prompt_version: str,
    prompt_template: str,
    test_csv_path: str,
    output_dir: str = "results/runs",
    seeds: List[int] = DEFAULT_SEEDS,
):
    df = pd.read_csv(test_csv_path)
    text_col = resolve_column(df, ["text", "Ulasan", "ulasan"])
    id_col = resolve_column(df, ["instance_id", "text_id", "id", "Id Produk"], required=False)
    sent_col = resolve_column(df, ["sentiment", "sentimen"], required=False)
    emo_col = resolve_column(df, ["emotion_labels", "emosi"], required=False)

    tokenizer, model = load_model(BASE_MODEL)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        out_path = Path(output_dir) / f"{config_id}_seed{seed}.jsonl"
        parse_ok_count = 0
        total_lat = 0.0

        print(f"\n=== [{config_id}] seed={seed} | {len(df)} baris -> {out_path} ===")
        with out_path.open("w", encoding="utf-8") as f:
            for idx, row in df.iterrows():
                set_seed(seed)
                text_val = str(row[text_col])
                messages = [
                    {
                        "role": "system",
                        "content": "Kamu adalah analis NLP yang selalu menjawab HANYA dengan JSON valid sesuai skema.",
                    },
                    {"role": "user", "content": prompt_template.format(text=text_val)},
                ]
                chat_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)
                in_tok = int(inputs.input_ids.shape[1])

                t0 = time.perf_counter()
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=True,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                total_lat += latency_ms

                gen_ids = outputs[0][in_tok:]
                out_tok = int(gen_ids.shape[0])
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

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
                except (ValidationError, ValueError) as e:
                    parse_error = str(e)

                record = {
                    "config_id": config_id,
                    "seed": seed,
                    "model_name": BASE_MODEL,
                    "prompt_version": prompt_version,
                    "text_id": str(row[id_col]) if id_col else str(idx),
                    "text": text_val,
                    "gold_sentimen": str(row[sent_col]) if sent_col else None,
                    "gold_emosi": str(row[emo_col]) if emo_col else None,
                    "raw_output": raw_text,
                    "parsed": parsed_json,
                    "parse_ok": parse_ok,
                    "parse_error": parse_error,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency_ms": latency_ms,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (idx + 1) % 20 == 0 or (idx + 1) == len(df):
                    print(f"  Progress: {idx+1}/{len(df)} | parse_ok={parse_ok_count}/{idx+1}")

        avg_ms = total_lat / max(len(df), 1)
        print(
            f"Selesai {out_path} | Parse rate: {parse_ok_count}/{len(df)} "
            f"({parse_ok_count/len(df)*100:.1f}%) | Avg latency: {avg_ms/1000:.2f}s/item"
        )