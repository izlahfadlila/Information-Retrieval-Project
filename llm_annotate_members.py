import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from openai import OpenAI

LABELS = {"negatif", "netral", "positif"}
BATCH_SIZE = 10
DEFAULT_MAX_TEXT_CHARS = 200
SLEEP_SEC = 4.0

SYSTEM_PROMPT = (
    "Klasifikasikan sentimen komentar YouTube Indonesia tentang RUU Perampasan Aset "
    "ke salah satu label: negatif, netral, atau positif.\n"
    "- positif: mendukung/setuju RUU atau optimis.\n"
    "- negatif: menolak, mengkritik, marah, kecewa, atau menyindir DPR/koruptor.\n"
    "- netral: informatif, bertanya, atau tidak condong ke positif/negatif.\n"
    "Balas HANYA JSON array: [{\"idx\":0,\"label\":\"negatif\"}, ...]."
)


def parse_labels(raw_text: str, expected_indices: set[int]) -> dict[int, str]:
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
                label = str(item["label"]).strip().lower()
            except (KeyError, TypeError, ValueError):
                continue

            if index in expected_indices and label in LABELS:
                parsed[index] = label

        if parsed:
            return parsed

    parsed = {}
    for block in re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL):
        index_match = re.search(r"""["']idx["']\s*:\s*(\d+)""", block)
        label_match = re.search(
            r"""["']label["']\s*:\s*["'](negatif|netral|positif)["']""",
            block,
            flags=re.IGNORECASE,
        )
        if index_match and label_match:
            index = int(index_match.group(1))
            label = label_match.group(1).lower()
            if index in expected_indices:
                parsed[index] = label

    if parsed:
        return parsed

    raise ValueError(
        f"Respons tidak memuat pasangan idx/label yang dapat dibaca: {text[:300]}"
    )


def read_source_csv(input_path: Path) -> pd.DataFrame:
    source = pd.read_csv(
        input_path,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"id": "string"},
    )
    required = {"id", "text_clean", "sentiment_inset", "member_id"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"{input_path.name} tidak memiliki kolom: {sorted(missing)}")
    if source["id"].duplicated().any():
        raise ValueError(f"ID duplikat pada {input_path.name}")
    if source["id"].astype(str).str.strip().eq("").any():
        raise ValueError(f"Ada ID kosong pada {input_path.name}")
    return source


def load_existing_output(
    input_path: Path,
    output_path: Path,
    provider: str,
    model_name: str,
) -> pd.DataFrame:
    source = read_source_csv(input_path)

    if output_path.exists():
        output = pd.read_csv(
            output_path,
            encoding="utf-8-sig",
            keep_default_na=False,
            dtype={"id": "string"},
        )
        required_output = {"id", "text_clean", "label_llm"}
        missing = required_output - set(output.columns)
        if missing:
            raise ValueError(
                f"{output_path.name} tidak memiliki kolom: {sorted(missing)}"
            )

        if output["id"].tolist() != source["id"].tolist():
            raise ValueError(
                f"Urutan ID pada {output_path.name} tidak cocok dengan {input_path.name}"
            )
        for check_column in ("text_clean", "sentiment_inset", "member_id"):
            if check_column in source.columns and check_column in output.columns:
                if output[check_column].astype(str).tolist() != source[check_column].astype(str).tolist():
                    raise ValueError(
                        f"Kolom {check_column} pada {output_path.name} berbeda "
                        f"dari {input_path.name}"
                    )

        if "llm_provider" not in output.columns:
            output["llm_provider"] = provider
        if "llm_model" not in output.columns:
            output["llm_model"] = model_name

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
    output["label_llm"] = ""
    output["llm_provider"] = provider
    output["llm_model"] = model_name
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
    caller_factory,
    key_pool: list[str],
    base_url: str | None,
    max_text_chars: int,
    limit: int | None = None,
):
    output = load_existing_output(input_path, output_path, provider, model_name)
    output["label_llm"] = output["label_llm"].astype(str).str.strip().str.lower()
    output.loc[~output["label_llm"].isin(LABELS), "label_llm"] = ""

    todo = output.index[output["label_llm"].eq("")].tolist()
    if limit is not None:
        todo = todo[:limit]
    print(f"[{provider} / {model_name}] {input_path.name}: {len(todo)} teks pada proses ini")
    if not todo:
        print("  Semua label sudah tersedia; dilewati.")
        return

    key_index = 0
    caller = caller_factory(key_pool[key_index], model_name, base_url)

    for batch_start in range(0, len(todo), BATCH_SIZE):
        batch_indices = todo[batch_start:batch_start + BATCH_SIZE]
        batch_rows = output.loc[batch_indices]

        prompt_items = []
        for index, value in zip(batch_rows.index, batch_rows["text_clean"]):
            comment = str(value)
            if max_text_chars > 0:
                comment = comment[:max_text_chars]
            prompt_items.append({"idx": int(index), "text": comment})

        prompt = json.dumps(prompt_items, ensure_ascii=False)
        expected = set(batch_indices)
        completed = False
        max_attempts = max(4, len(key_pool) * 2)

        for attempt in range(max_attempts):
            try:
                raw = caller(prompt)
                labels = parse_labels(raw, expected)
                missing_indices = expected - set(labels)
                if missing_indices:
                    raise ValueError(
                        f"Respons tidak memberi label untuk {len(missing_indices)} teks"
                    )

                for index, label in labels.items():
                    output.at[index, "label_llm"] = label
                    output.at[index, "llm_provider"] = provider
                    output.at[index, "llm_model"] = model_name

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

                # Retry with a short backoff; successful batches are saved immediately.
                time.sleep(min(30, 2 ** min(attempt, 4)))

        if not completed:
            output.to_csv(output_path, index=False, encoding="utf-8-sig")
            raise RuntimeError(
                f"Anotasi berhenti pada {input_path.name}. Progres tersimpan di "
                f"{output_path.name}; jalankan ulang untuk melanjutkan."
            )

        time.sleep(SLEEP_SEC)


def model_slug(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


def output_filename(provider: str, model_name: str, member_id: int, config: dict) -> str:
    if provider == "Gemini":
        return f"llm_annotation_gemini_member_{member_id}.csv"

    qwen_model = config.get("qwen_model", "qwen/qwen3.8-27b")
    if provider == "Groq" and model_name == qwen_model:
        # Keep the legacy filename used by the earlier Qwen run.
        return f"llm_annotation_llama_member_{member_id}.csv"

    return (
        f"llm_annotation_{provider.lower()}_{model_slug(model_name)}"
        f"_member_{member_id}.csv"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Annotate member CSV splits with Gemini, Groq, and OpenRouter models."
    )
    parser.add_argument("--data-dir", default=".", help="Folder input dan output CSV.")
    parser.add_argument("--tokens", default="api_tokens.json", help="Path konfigurasi API.")
    parser.add_argument("--member-id", type=int, choices=(1, 2, 3), default=None)
    parser.add_argument(
        "--provider",
        default="all",
        help=(
            "Pilihan: all, both, gemini, groq, qwen, gpt-oss, openrouter, "
            "atau alias openrouter-<slug-model>."
        ),
    )
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=DEFAULT_MAX_TEXT_CHARS,
        help="Batas karakter komentar; default 0 mengirim teks utuh.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah komentar yang diproses per file dalam satu proses (untuk uji coba).",
    )
    args = parser.parse_args()

    if args.max_text_chars < 0:
        raise ValueError("--max-text-chars tidak boleh negatif.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus minimal 1.")

    data_dir = Path(args.data_dir)
    token_path = Path(args.tokens)
    with token_path.open(encoding="utf-8") as source:
        config = json.load(source)

    def is_placeholder(value) -> bool:
        text = str(value or "").strip()
        return not text or text.upper().startswith("ISI_")

    def valid_keys(config_key):
        values = config.get(config_key, [])
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            raise ValueError(f"{config_key} harus berupa string atau list string.")
        return [str(value).strip() for value in values if not is_placeholder(value)]

    def configured_model(config_key, default=None):
        value = config.get(config_key, default)
        return None if is_placeholder(value) else str(value).strip()

    gemini_keys = valid_keys("gemini_api_keys")
    groq_keys = valid_keys("groq_api_keys")
    openrouter_keys = valid_keys("openrouter_api_keys")

    groq_base_url = config.get("groq_base_url", "https://api.groq.com/openai/v1")
    openrouter_base_url = config.get("openrouter_base_url", "https://openrouter.ai/api/v1")

    qwen_model = configured_model("qwen_model")
    gpt_oss_model = configured_model("gpt_oss_model")
    gemini_model = configured_model("gemini_model")

    jobs = []
    if gemini_model:
        jobs.append({
            "provider": "Gemini",
            "key_name": "gemini_api_keys",
            "model": gemini_model,
            "factory": make_gemini_caller,
            "base_url": None,
        })
    if qwen_model:
        jobs.append({
            "provider": "Groq",
            "key_name": "groq_api_keys",
            "model": qwen_model,
            "factory": make_openai_compatible_caller,
            "base_url": groq_base_url,
        })
    if gpt_oss_model:
        jobs.append({
            "provider": "Groq",
            "key_name": "groq_api_keys",
            "model": gpt_oss_model,
            "factory": make_openai_compatible_caller,
            "base_url": groq_base_url,
        })

    openrouter_models = config.get("openrouter_models", [])
    if isinstance(openrouter_models, str):
        openrouter_models = [openrouter_models]
    if not isinstance(openrouter_models, list):
        raise ValueError("openrouter_models harus berupa list model ID.")

    unsupported_openrouter_models = []
    for value in openrouter_models:
        if is_placeholder(value):
            continue
        model_name = str(value).strip()
        # Model dengan endpoint decision/pplx-decider bukan endpoint chat/completions.
        if any(token in model_name.lower() for token in ("pplx-decider", "decision")):
            unsupported_openrouter_models.append(model_name)
            continue
        jobs.append({
            "provider": "OpenRouter",
            "key_name": "openrouter_api_keys",
            "model": model_name,
            "factory": make_openai_compatible_caller,
            "base_url": openrouter_base_url,
        })

    if unsupported_openrouter_models:
        print("Model OpenRouter dilewati karena tidak didukung endpoint chat/completions:")
        for model_name in unsupported_openrouter_models:
            print(f"  - {model_name}")

    selector = args.provider.strip().lower()
    if selector == "llama":
        selector = "groq"

    if selector == "all":
        selected_jobs = jobs
    elif selector == "both":
        selected_jobs = [job for job in jobs if job["provider"] in {"Gemini", "Groq"}]
    elif selector == "gemini":
        selected_jobs = [job for job in jobs if job["provider"] == "Gemini"]
    elif selector == "groq":
        selected_jobs = [job for job in jobs if job["provider"] == "Groq"]
    elif selector == "qwen":
        selected_jobs = [
            job for job in jobs
            if job["provider"] == "Groq" and job["model"] == qwen_model
        ]
    elif selector == "gpt-oss":
        selected_jobs = [
            job for job in jobs
            if job["provider"] == "Groq" and job["model"] == gpt_oss_model
        ]
    elif selector == "openrouter":
        selected_jobs = [job for job in jobs if job["provider"] == "OpenRouter"]
    elif selector.startswith("openrouter-"):
        wanted = selector.removeprefix("openrouter-").replace("_", "-")
        selected_jobs = [
            job for job in jobs
            if job["provider"] == "OpenRouter"
            and (
                model_slug(job["model"]).replace("_", "-") == wanted
                or job["model"].split("/", 1)[-1].lower().replace("_", "-").startswith(wanted)
            )
        ]
    else:
        selected_jobs = []

    if not selected_jobs:
        raise ValueError(f"Tidak ada model yang cocok dengan --provider {args.provider!r}.")

    key_pools = {
        "gemini_api_keys": gemini_keys,
        "groq_api_keys": groq_keys,
        "openrouter_api_keys": openrouter_keys,
    }
    for job in selected_jobs:
        if not key_pools[job["key_name"]]:
            raise ValueError(
                f"api_tokens.json belum berisi API key valid untuk {job['key_name']}."
            )

    member_ids = (args.member_id,) if args.member_id is not None else (1, 2, 3)

    for member_id in member_ids:
        input_path = data_dir / f"llm_annotation_member_{member_id}.csv"
        if not input_path.exists():
            raise FileNotFoundError(f"File split anggota tidak ditemukan: {input_path}")

        for job in selected_jobs:
            provider = job["provider"]
            model_name = job["model"]
            output_path = data_dir / output_filename(provider, model_name, member_id, config)

            print("\n" + "=" * 72)
            print(f"Provider : {provider}")
            print(f"Model    : {model_name}")
            print(f"Input    : {input_path.name}")
            print(f"Output   : {output_path.name}")
            print("=" * 72)

            annotate_file(
                input_path=input_path,
                output_path=output_path,
                provider=provider,
                model_name=model_name,
                caller_factory=job["factory"],
                key_pool=key_pools[job["key_name"]],
                base_url=job["base_url"],
                max_text_chars=args.max_text_chars,
                limit=args.limit,
            )

    print("\nTahap anotasi selesai.")


if __name__ == "__main__":
    main()
