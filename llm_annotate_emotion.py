"""Anotasi emosi (joy, anger, sadness, disgust, fear) pada data ulasan produk e-commerce.

Pembagian default per anggota (diatur di api_tokens.json):
- Anggota 1: Gemini (gemini-3.5-flash-lite)
- Anggota 2: Qwen via Groq (qwen/qwen3.8-27b)
- Anggota 3: Muse via OpenRouter (meta/muse-ember-1.1:free)

Output disimpan per anggota dan dapat dilanjutkan (resumable) antar eksekusi.
"""

import argparse
import html
import json
import re
import time
from pathlib import Path

import pandas as pd

LABELS = {"joy", "anger", "sadness", "disgust", "fear"}
SENTIMENT_MAP = {"1": "positif", "0": "negatif"}
BATCH_SIZE = 10
DEFAULT_MAX_TEXT_CHARS = 300
SLEEP_SEC = 4.0

SYSTEM_PROMPT = (
    "Klasifikasikan emosi dominan pada ulasan produk e-commerce berbahasa Indonesia "
    "ke TEPAT SATU dari lima label berikut: joy, anger, sadness, disgust, atau fear.\n"
    "- joy: puas, senang, bangga, berterima kasih, memuji produk/pengiriman.\n"
    "- sadness: kecewa, menyesal, sedih karena produk/pengalaman tidak sesuai harapan.\n"
    "- anger: marah, kesal, menyalahkan penjual/kurir dengan nada keras atau protes.\n"
    "- disgust: muak, jijik, menolak keras kualitas produk yang dinilai buruk/tidak layak.\n"
    "- fear: cemas, khawatir, takut produk rusak/berbahaya/tidak berfungsi atau penipuan.\n"
    "JANGAN pernah menggunakan label 'surprise' atau label lain di luar 5 label di atas.\n"
    "Balas HANYA dengan JSON array: [{\"idx\":0,\"emosi\":\"joy\"}, ...]."
)


def parse_emotions(raw_text: str, expected_indices: set[int]) -> dict[int, str]:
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
                emotion = str(item.get("emosi", item.get("label", ""))).strip().lower()
            except (KeyError, TypeError, ValueError):
                continue

            if index in expected_indices and emotion in LABELS:
                parsed[index] = emotion

        if parsed:
            return parsed

    # Fallback jika respons JSON terpotong sebagian.
    parsed = {}
    for block in re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL):
        index_match = re.search(r"""["']idx["']\s*:\s*(\d+)""", block)
        label_match = re.search(
            r"""["'](?:emosi|label)["']\s*:\s*["'](joy|anger|sadness|disgust|fear)["']""",
            block,
            flags=re.IGNORECASE,
        )
        if index_match and label_match:
            index = int(index_match.group(1))
            emotion = label_match.group(1).lower()
            if index in expected_indices:
                parsed[index] = emotion

    if parsed:
        return parsed

    raise ValueError(
        f"Respons tidak memuat pasangan idx/emosi yang valid: {text[:300]}"
    )


def read_source_csv(input_path: Path) -> pd.DataFrame:
    source = pd.read_csv(
        input_path,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string", "label": "string"},
    )
    required = {"Id Produk", "Nama Produk", "Ulasan", "label"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"{input_path.name} tidak memiliki kolom: {sorted(missing)}")

    invalid_labels = set(source["label"].astype(str).str.strip()) - set(SENTIMENT_MAP)
    if invalid_labels:
        raise ValueError(
            f"Kolom 'label' pada {input_path.name} harus berisi 0 atau 1, "
            f"ditemukan: {sorted(invalid_labels)}"
        )
    return source


def load_existing_output(
    input_path: Path,
    output_path: Path,
    provider: str,
    model_name: str,
    member_id: int,
) -> pd.DataFrame:
    source = read_source_csv(input_path)

    if output_path.exists():
        output = pd.read_csv(
            output_path,
            encoding="utf-8-sig",
            keep_default_na=False,
            dtype={"Id Produk": "string", "label": "string"},
        )
        required_output = {"Id Produk", "Nama Produk", "Ulasan", "label", "emosi"}
        missing = required_output - set(output.columns)
        if missing:
            raise ValueError(
                f"{output_path.name} tidak memiliki kolom: {sorted(missing)}"
            )

        for check_column in ("Id Produk", "Ulasan", "label"):
            if output[check_column].astype(str).tolist() != source[check_column].astype(str).tolist():
                raise ValueError(
                    f"Kolom '{check_column}' pada {output_path.name} berbeda "
                    f"dari {input_path.name}"
                )

        if "sentimen" not in output.columns:
            output["sentimen"] = output["label"].astype(str).str.strip().map(SENTIMENT_MAP)
        if "llm_provider" not in output.columns:
            output["llm_provider"] = provider
        if "llm_model" not in output.columns:
            output["llm_model"] = model_name
        if "member_id" not in output.columns:
            output["member_id"] = member_id

        old_models = {
            str(value).strip()
            for value in output["llm_model"].tolist()
            if str(value).strip()
        }
        if old_models and old_models != {model_name}:
            raise ValueError(
                f"{output_path.name} berisi hasil model {sorted(old_models)}, "
                f"bukan {model_name}. Pindahkan/hapus file lama jika ingin anotasi ulang."
            )
        return output

    output = source.copy()
    output["sentimen"] = output["label"].astype(str).str.strip().map(SENTIMENT_MAP)
    output["emosi"] = ""
    output["llm_provider"] = provider
    output["llm_model"] = model_name
    output["member_id"] = member_id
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


def annotate_file(
    input_path: Path,
    output_path: Path,
    provider: str,
    model_name: str,
    member_id: int,
    caller_factory,
    key_pool: list[str],
    base_url: str | None,
    max_text_chars: int,
    limit: int | None = None,
):
    output = load_existing_output(
        input_path, output_path, provider, model_name, member_id
    )
    output["emosi"] = output["emosi"].astype(str).str.strip().str.lower()
    output.loc[~output["emosi"].isin(LABELS), "emosi"] = ""

    todo = output.index[output["emosi"].eq("")].tolist()
    if limit is not None:
        todo = todo[:limit]
    print(f"[Anggota {member_id} | {provider} / {model_name}] {input_path.name}: {len(todo)} ulasan pada proses ini")
    if not todo:
        print("  Semua label emosi sudah tersedia; dilewati.")
        return

    key_index = 0
    caller = caller_factory(key_pool[key_index], model_name, base_url)

    for batch_start in range(0, len(todo), BATCH_SIZE):
        batch_indices = todo[batch_start:batch_start + BATCH_SIZE]
        batch_rows = output.loc[batch_indices]

        prompt_items = []
        for index, row in batch_rows.iterrows():
            product_name = html.unescape(str(row["Nama Produk"])).strip()
            review_text = html.unescape(str(row["Ulasan"])).strip()
            if max_text_chars > 0:
                review_text = review_text[:max_text_chars]
            prompt_items.append({
                "idx": int(index),
                "produk": product_name[:120],
                "sentimen": str(row["sentimen"]),
                "ulasan": review_text,
            })

        prompt = json.dumps(prompt_items, ensure_ascii=False)
        expected = set(batch_indices)
        completed = False
        max_attempts = max(4, len(key_pool) * 2)

        for attempt in range(max_attempts):
            try:
                raw = caller(prompt)
                emotions = parse_emotions(raw, expected)
                missing_indices = expected - set(emotions)
                if missing_indices:
                    raise ValueError(
                        f"Respons tidak memberi emosi untuk {len(missing_indices)} ulasan"
                    )

                for index, emotion in emotions.items():
                    output.at[index, "emosi"] = emotion
                    output.at[index, "llm_provider"] = provider
                    output.at[index, "llm_model"] = model_name
                    output.at[index, "member_id"] = member_id

                output.to_csv(output_path, index=False, encoding="utf-8-sig")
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
                f"Anotasi berhenti pada {input_path.name}. Progres tersimpan di "
                f"{output_path.name}; jalankan ulang untuk melanjutkan."
            )

        time.sleep(SLEEP_SEC)


def is_placeholder(value) -> bool:
    text = str(value or "").strip()
    return not text or text.upper().startswith("ISI_")


def valid_keys(values) -> list[str]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise ValueError("api_keys harus berupa string atau list string.")
    return [str(v).strip() for v in values if not is_placeholder(v)]


def model_slug(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


DEFAULT_INPUT_CANDIDATES = (
    "data_real_blm ada emosi - data_real.csv",
    "data_real_blm_ada_emosi.csv",
)


def resolve_input_path(data_dir: Path, cli_input: str | None, config: dict) -> Path:
    if cli_input:
        path = Path(cli_input)
        if not path.exists():
            path = data_dir / cli_input
        if not path.exists():
            raise FileNotFoundError(f"File input tidak ditemukan: {cli_input}")
        return path

    candidates = []
    cfg_input = str(config.get("input_file", "")).strip()
    if cfg_input:
        candidates.append(cfg_input)
    candidates.extend(DEFAULT_INPUT_CANDIDATES)

    for name in candidates:
        p = Path(name)
        if p.exists():
            return p
        p_in_dir = data_dir / name
        if p_in_dir.exists():
            return p_in_dir

    raise FileNotFoundError(
        f"File dataset tidak ditemukan. Dicari: {candidates} di {data_dir}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Anotasi emosi (5 kelas) ulasan e-commerce. Tinggal atur active_member & API key di api_tokens.json."
    )
    parser.add_argument("--data-dir", default=".", help="Folder input dan output CSV.")
    parser.add_argument("--tokens", default="api_tokens.json", help="Path konfigurasi API JSON.")
    parser.add_argument(
        "--member-id",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Opsional: override active_member di api_tokens.json (1=Gemini, 2=Qwen, 3=Muse).",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path CSV input (opsional; default sesuai input_file di api_tokens.json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path CSV output (opsional; default otomatis sesuai anggota & model).",
    )
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=DEFAULT_MAX_TEXT_CHARS,
        help="Batas karakter ulasan; 0 untuk mengirim teks utuh.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah ulasan yang diproses (untuk uji coba).",
    )
    args = parser.parse_args()

    if args.max_text_chars < 0:
        raise ValueError("--max-text-chars tidak boleh negatif.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus minimal 1.")

    token_path = Path(args.tokens)
    with token_path.open(encoding="utf-8") as source:
        config = json.load(source)

    member_id = args.member_id if args.member_id is not None else int(config.get("active_member", 1))
    members = config.get("members", {})
    member_cfg = members.get(str(member_id))
    if not member_cfg:
        raise ValueError(f"Konfigurasi untuk anggota {member_id} tidak ditemukan di {token_path}.")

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

    data_dir = Path(args.data_dir)
    input_path = resolve_input_path(data_dir, args.input, config)

    default_out = f"emotion_annotation_{provider}_{model_slug(model_name)}_member_{member_id}.csv"
    output_path = Path(args.output) if args.output else data_dir / default_out

    print("=" * 72)
    print(f"Anggota  : {member_id} ({member_cfg.get('name', '')})")
    print(f"Provider : {provider}")
    print(f"Model    : {model_name}")
    print(f"Input    : {input_path}")
    print(f"Output   : {output_path}")
    print("=" * 72)

    annotate_file(
        input_path=input_path,
        output_path=output_path,
        provider=provider,
        model_name=model_name,
        member_id=member_id,
        caller_factory=caller_factory,
        key_pool=key_pool,
        base_url=base_url,
        max_text_chars=args.max_text_chars,
        limit=args.limit,
    )
    print("\nTahap anotasi emosi selesai.")


if __name__ == "__main__":
    main()
