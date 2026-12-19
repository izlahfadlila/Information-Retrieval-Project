import json
from pathlib import Path
from llm_utils import run_experiment

TEST_CSV = next(
    (str(p) for p in [Path("data/splits/test.csv"), Path("/home/nadia/ProjectIR/data/test.csv")] if p.exists()),
    "data/splits/test.csv",
)
GUIDELINE_PATH = next(
    (str(p) for p in [Path("guideline/label_policy_guideline.md"), Path("label_policy_guideline.md"), Path("/home/nadia/ProjectIR/label_policy_guideline.md")] if p.exists()),
    "guideline/label_policy_guideline.md",
)

FEW_SHOT_EXAMPLES = [
    {
        "instance_id": "ecom_0054",
        "ulasan": "Produk diterima utuh tersegel.. semoga awet",
        "output": {
            "sentimen": "positive",
            "emosi": ["joy"],
            "sentiment_evidence": "Produk diterima utuh",
            "emotion_evidence": ["semoga awet"],
            "guideline_version": "v1.0",
            "abstain_reason": None,
        },
    },
    {
        "instance_id": "ecom_0832",
        "ulasan": "Barang palsu nih.. saya coba hubungkan ternyata tidak terdetect sebagai USB 3.0. Sangat mengecewakan.",
        "output": {
            "sentimen": "negative",
            "emosi": ["sadness"],
            "sentiment_evidence": "Barang palsu nih",
            "emotion_evidence": ["Sangat mengecewakan"],
            "guideline_version": "v1.0",
            "abstain_reason": None,
        },
    },
    {
        "instance_id": "ecom_0857",
        "ulasan": "sumpahh kecewa parahhh, sia - sia gw bayar mahal buat go send instant courier 3 jam, barang dateng 6 jam kemudian gilaa gilaa gilaaa sumpahh nyesel gw beli disini, respon lama pulaa gw sampe dimarahin cust sama atasan, gw mesen instant karna urgent tapi apa yang gw dapet???",
        "output": {
            "sentimen": "negative",
            "emosi": ["anger"],
            "sentiment_evidence": "sumpahh kecewa parahhh",
            "emotion_evidence": ["gilaa gilaa gilaaa"],
            "guideline_version": "v1.0",
            "abstain_reason": None,
        },
    },
    {
        "instance_id": "ecom_0474",
        "ulasan": "Sebaiknya kalau mau ngirim barang...diperiksa dulu gan, kondisi barangnya layak apa gak gitu loh. (Isinya karatan semua)",
        "output": {
            "sentimen": "negative",
            "emosi": ["disgust"],
            "sentiment_evidence": "kondisi barangnya layak apa gak",
            "emotion_evidence": ["Isinya karatan semua"],
            "guideline_version": "v1.0",
            "abstain_reason": None,
        },
    },
    {
        "instance_id": "ecom_0016",
        "ulasan": "Paking ga pake babelwraap,barang ga sesuai pesanan,ada 1 dus genius isi logitec ,wrna juga ga sesuai...parah,jadi ragu ori bukan barangnya,ga sesuai deskripsi",
        "output": {
            "sentimen": "negative",
            "emosi": ["fear"],
            "sentiment_evidence": "barang ga sesuai pesanan",
            "emotion_evidence": ["jadi ragu ori bukan barangnya"],
            "guideline_version": "v1.0",
            "abstain_reason": None,
        },
    },
]


def build_few_shot_block() -> str:
    blocks = []
    for ex in FEW_SHOT_EXAMPLES:
        json_str = json.dumps(ex["output"], ensure_ascii=False).replace("{", "{{").replace("}", "}}")
        blocks.append(f'Ulasan: "{ex["ulasan"]}"\nOutput:\n{json_str}')
    return "\n\n".join(blocks)


if __name__ == "__main__":
    guideline_text = Path(GUIDELINE_PATH).read_text(encoding="utf-8").strip()
    guideline_escaped = guideline_text.replace("{", "{{").replace("}", "}}")
    few_shot_block = build_few_shot_block()

    B1_TEMPLATE = f"""Anda analis NLP untuk ulasan e-commerce bahasa Indonesia (informal/campur bahasa).
Ikuti pedoman berikut secara ketat:
{guideline_escaped}

Aturan format output:
1. `sentimen`: "positive", "negative", atau "abstain".
2. `emosi`: JSON array berisi TEPAT 1 emosi dominan dari ["joy", "sadness", "anger", "disgust", "fear"] (single-label, bukan lebih dari 1), atau `[]` jika emosi abstain. Jika `sentimen` = "abstain", `emosi` WAJIB `[]`.
3. `sentiment_evidence` dan `emotion_evidence` WAJIB berupa kutipan persis dari teks ulasan (BUKAN nama label).
4. `emosi` dan `emotion_evidence` WAJIB berupa JSON array `[...]`.
5. `emosi` HANYA boleh berisi nilai persis dari: "joy", "sadness", "anger", "disgust", "fear". Jangan gunakan label lain seperti "neutral" atau "disappointment".
6. `rationale`: penjelasan singkat (1 kalimat) yang merujuk bukti teks.
7. Keluarkan HANYA JSON valid sesuai skema.

Contoh:
{few_shot_block}

Sekarang analisis ulasan berikut:
Ulasan: {{text}}
Output JSON:"""

    run_experiment(
        config_id="B1",
        prompt_version="b1-v1.0",
        prompt_template=B1_TEMPLATE,
        test_csv_path=TEST_CSV,
    )