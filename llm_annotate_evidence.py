"""Ekstrak evidence_sentiment dan evidence_emotion (verbatim substring dari Ulasan)
menggunakan LLM API sesuai konfigurasi di api_tokens.json.

Default membaca:
- Input  : FIXXX_merged_emotion.csv
- Output : FIXXX_merged_emotion_evidence_llm.csv (resumable per batch)
- Config : api_tokens.json (active_member -> provider, model, api_keys)
"""

import argparse
import html
import json
import re
import time
from pathlib import Path

import pandas as pd

BATCH_SIZE = 10
SLEEP_SEC = 4.0

SYSTEM_PROMPT = (
    "Anda adalah annotator NLP untuk ulasan produk e-commerce berbahasa Indonesia.\n"
    "Setiap item input memiliki: idx, sentimen (positif/negatif), emosi "
    "(joy/sadness/anger/disgust/fear), dan ulasan (teks mentah).\n"
    "Tugas Anda: ekstrak DUA potongan teks (evidence span) LANGSUNG dari 'ulasan':\n"
    "1. evidence_sentiment: potongan teks paling langsung yang mendukung label 'sentimen'.\n"
    "2. evidence_emotion: potongan teks paling langsung yang mendukung label 'emosi'.\n"
    "ATURAN WAJIB:\n"
    "- Kedua evidence HARUS berupa substring PERSIS (verbatim, huruf/ejaan/simbol sama persis) "
    "dari field 'ulasan'. JANGAN memparafrase, JANGAN mengubah ejaan, JANGAN menambah kata.\n"
    "- Pilih span singkat namun cukup (idealnya 1-8 kata), sertakan kata negasi (tidak/gak/kurang/belum) "
    "jika membalik makna.\n"
    "- evidence_sentiment dan evidence_emotion boleh sama jika satu frasa mendukung keduanya.\n"
    "Balas HANYA dengan JSON array valid tanpa teks tambahan:\n"
    "[{\"idx\": 0, \"evidence_sentiment\": \"...\", \"evidence_emotion\": \"...\"}, ...]"
)


def align_verbatim(span: str, source_text: str) -> str | None:
    """Pastikan span merupakan substring persis dari source_text."""
    if not span:
        return None
    candidate = str(span).strip()
    if not candidate:
        return None
    if candidate in source_text:
        return candidate
    # 1. Cocokkan case-insensitive.
    idx = source_text.lower().find(candidate.lower())
    if idx != -1:
        return source_text[idx:idx + len(candidate)]
    # 2. Cocokkan jika LLM menormalisasi spasi / newline.
    tokens = candidate.split()
    if len(tokens) >= 2:
        ws_pattern = r"\s+".join(re.escape(t) for t in tokens)
        m = re.search(ws_pattern, source_text, flags=re.IGNORECASE)
        if m:
            return source_text[m.start():m.end()]
    # 3. Cocokkan jika source_text memiliki entitas HTML (&amp;, &#34;, dll) yang di-unescape LLM.
    unescaped = html.unescape(source_text)
    if unescaped != source_text:
        idx_u = unescaped.lower().find(candidate.lower())
        if idx_u != -1:
            u_words = re.findall(r"\w+", candidate)
            if u_words:
                first_tok = re.escape(u_words[0])
                last_tok = re.escape(u_words[-1])
                m = re.search(rf"{first_tok}.*?{last_tok}", source_text, flags=re.IGNORECASE | re.DOTALL)
                if m and len(m.group(0)) <= len(candidate) + 25:
                    return source_text[m.start():m.end()]
    return None


def parse_evidences(
    raw_text: str,
    expected_indices: set[int],
    row_texts: dict[int, str],
) -> dict[int, tuple[str, str]]:
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", text):
        try:
            items, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue

        if not isinstance(items, list):
            continue

        parsed = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item["idx"])
            except (KeyError, TypeError, ValueError):
                continue

            if index not in expected_indices:
                continue

            ulasan = row_texts[index]
            ev_s = align_verbatim(item.get("evidence_sentiment", ""), ulasan)
            ev_e = align_verbatim(item.get("evidence_emotion", ""), ulasan)
            if ev_s and ev_e:
                parsed[index] = (ev_s, ev_e)

        if parsed:
            return parsed

    raise ValueError(
        f"Respons tidak memuat JSON array evidence yang valid/verbatim: {text[:300]}"
    )


def read_source_csv(input_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        input_path,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string"},
    )
    required = {"Id Produk", "Nama Produk", "Ulasan", "sentimen", "emosi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{input_path.name} tidak memiliki kolom: {sorted(missing)}")
    return df


def load_existing_output(input_path: Path, output_path: Path) -> pd.DataFrame:
    source = read_source_csv(input_path)

    if output_path.exists():
        output = pd.read_csv(
            output_path,
            encoding="utf-8-sig",
            keep_default_na=False,
            dtype={"Id Produk": "string"},
        )
        for col in ("Id Produk", "Ulasan", "sentimen", "emosi"):
            if col not in output.columns or output[col].astype(str).tolist() != source[col].astype(str).tolist():
                raise ValueError(
                    f"Kolom '{col}' pada {output_path.name} tidak cocok dengan {input_path.name}."
                )
        if "evidence_sentiment" not in output.columns:
            output["evidence_sentiment"] = ""
        if "evidence_emotion" not in output.columns:
            output["evidence_emotion"] = ""
        return output

    output = source.copy()
    output["evidence_sentiment"] = ""
    output["evidence_emotion"] = ""
    return output


def make_gemini_caller(api_key: str, model_name: str, _base_url: str | None):
    try:
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise ImportError(
            "Paket Gemini belum terpasang. Jalankan: pip install google-genai"
        ) from error

    client = genai.Client(api_key=api_key)

    def call(prompt: str) -> str:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""

    return call


def make_openai_compatible_caller(
    api_key: str,
    model_name: str,
    base_url: str | None,
):
    try:
        from openai import OpenAI
    except ImportError as error:
        raise ImportError(
            "Paket OpenAI belum terpasang. Jalankan: pip install openai"
        ) from error

    client = OpenAI(api_key=api_key, base_url=base_url)

    def call(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""

    return call


def annotate_evidence(
    input_path: Path,
    output_path: Path,
    provider: str,
    model_name: str,
    caller_factory,
    key_pool: list[str],
    base_url: str | None,
    limit: int | None = None,
):
    output = load_existing_output(input_path, output_path)

    # Reset baris yang evidence-nya kosong atau bukan substring verbatim dari Ulasan.
    for idx, row in output.iterrows():
        ulasan = str(row["Ulasan"])
        if align_verbatim(row["evidence_sentiment"], ulasan) is None:
            output.at[idx, "evidence_sentiment"] = ""
        if align_verbatim(row["evidence_emotion"], ulasan) is None:
            output.at[idx, "evidence_emotion"] = ""

    todo = output.index[
        output["evidence_sentiment"].astype(str).str.strip().eq("")
        | output["evidence_emotion"].astype(str).str.strip().eq("")
    ].tolist()

    if limit is not None:
        todo = todo[:limit]

    print(f"[{provider} / {model_name}] {input_path.name}: {len(todo)} baris perlu evidence pada proses ini")
    if not todo:
        print("  Semua evidence sudah tersedia dan valid verbatim; dilewati.")
        return

    key_index = 0
    caller = caller_factory(key_pool[key_index], model_name, base_url)

    for batch_start in range(0, len(todo), BATCH_SIZE):
        batch_indices = todo[batch_start:batch_start + BATCH_SIZE]
        batch_rows = output.loc[batch_indices]

        prompt_items = []
        row_texts = {}
        for index, row in batch_rows.iterrows():
            ulasan = str(row["Ulasan"])
            row_texts[int(index)] = ulasan
            prompt_items.append({
                "idx": int(index),
                "sentimen": str(row["sentimen"]).strip(),
                "emosi": str(row["emosi"]).strip(),
                "ulasan": ulasan,
            })

        prompt = json.dumps(prompt_items, ensure_ascii=False)
        expected = {int(i) for i in batch_indices}
        completed = False
        max_attempts = max(4, len(key_pool) * 2)

        for attempt in range(max_attempts):
            try:
                remaining = [i for i in batch_indices if int(i) in expected]
                if not remaining:
                    completed = True
                    break

                # Jika sisa baris tinggal sedikit setelah gagal parsial, kirim hanya yang tersisa.
                sub_items = [item for item in prompt_items if item["idx"] in expected]
                raw = caller(json.dumps(sub_items, ensure_ascii=False))
                evidences = parse_evidences(raw, expected, row_texts)

                # Simpan langsung baris yang sudah valid agar tidak terbuang bila ada 1 baris gagal.
                for index, (ev_s, ev_e) in evidences.items():
                    output.at[index, "evidence_sentiment"] = ev_s
                    output.at[index, "evidence_emotion"] = ev_e
                    expected.discard(index)

                if evidences:
                    output.to_csv(output_path, index=False, encoding="utf-8-sig")

                if expected:
                    raise ValueError(
                        f"Evidence belum lengkap/verbatim untuk {len(expected)} baris"
                    )

                done = batch_start + len(batch_indices)
                print(f"  selesai {done}/{len(todo)}")
                completed = True
                break

            except Exception as error:
                message = str(error).lower()
                print(f"  percobaan {attempt + 1}/{max_attempts} gagal: {error}")

                key_or_quota_error = any(
                    token in message
                    for token in (
                        "429", "resource_exhausted", "rate_limit", "rate limit",
                        "quota", "insufficient_quota", "401", "403",
                    )
                )
                if key_or_quota_error and key_index + 1 < len(key_pool):
                    key_index += 1
                    caller = caller_factory(key_pool[key_index], model_name, base_url)
                    print(f"  beralih ke API key #{key_index + 1}/{len(key_pool)}")
                    time.sleep(1)
                    continue

                time.sleep(min(30, 2 ** min(attempt, 4)))

        if not completed:
            output.to_csv(output_path, index=False, encoding="utf-8-sig")
            raise RuntimeError(
                f"Proses berhenti pada {input_path.name}. Progres tersimpan di "
                f"{output_path.name}; jalankan ulang untuk melanjutkan."
            )

        time.sleep(SLEEP_SEC)


def is_placeholder(value) -> bool:
    text = str(value or "").strip()
    return not text or text.upper().startswith("ISI_") or text.upper() == "API KEY NYA"


def valid_keys(values) -> list[str]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise ValueError("api_keys harus berupa string atau list string.")
    return [str(v).strip() for v in values if not is_placeholder(v)]


def main():
    parser = argparse.ArgumentParser(
        description="Ekstrak evidence_sentiment & evidence_emotion menggunakan LLM API."
    )
    parser.add_argument(
        "--input",
        default="FIXXX_merged_emotion.csv",
        help="File CSV input (default: FIXXX_merged_emotion.csv).",
    )
    parser.add_argument(
        "--output",
        default="FIXXX_merged_emotion_evidence_llm.csv",
        help="File CSV output (default: FIXXX_merged_emotion_evidence_llm.csv).",
    )
    parser.add_argument("--tokens", default="api_tokens.json", help="Path file konfigurasi API JSON.")
    parser.add_argument(
        "--member-id",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Opsional: override active_member di api_tokens.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah baris untuk uji coba (mis. --limit 10).",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus minimal 1.")

    token_path = Path(args.tokens)
    with token_path.open(encoding="utf-8") as source:
        config = json.load(source)

    member_id = args.member_id if args.member_id is not None else int(config.get("active_member", 1))
    member_cfg = config.get("members", {}).get(str(member_id))
    if not member_cfg:
        raise ValueError(f"Konfigurasi anggota {member_id} tidak ditemukan di {token_path}.")

    provider = str(member_cfg["provider"]).strip().lower()
    model_name = str(member_cfg["model"]).strip()
    base_url = member_cfg.get("base_url")
    key_pool = valid_keys(member_cfg.get("api_keys", []))

    if not key_pool:
        raise ValueError(
            f"{token_path.name} belum berisi API key valid untuk anggota {member_id} ({provider})."
        )

    if provider == "gemini":
        caller_factory = make_gemini_caller
    elif provider in {"groq", "openrouter", "openai"}:
        caller_factory = make_openai_compatible_caller
    else:
        raise ValueError(f"Provider tidak didukung: {provider!r}")

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {input_path}")
    output_path = Path(args.output)

    print("=" * 72)
    print(f"Provider : {provider}")
    print(f"Model    : {model_name}")
    print(f"Input    : {input_path}")
    print(f"Output   : {output_path}")
    print("=" * 72)

    annotate_evidence(
        input_path=input_path,
        output_path=output_path,
        provider=provider,
        model_name=model_name,
        caller_factory=caller_factory,
        key_pool=key_pool,
        base_url=base_url,
        limit=args.limit,
    )
    print("\nEkstraksi evidence dengan LLM selesai.")


if __name__ == "__main__":
    main()
