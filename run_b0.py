from llm_utils import run_experiment

from pathlib import Path
from llm_utils import run_experiment

TEST_CSV = next(
    (str(p) for p in [Path("data/splits/test.csv"), Path("/home/nadia/ProjectIR/data/test.csv")] if p.exists()),
    "data/splits/test.csv",
)

B0_TEMPLATE = """Analisis sentimen dan emosi ulasan e-commerce berikut.
Kembalikan JSON dengan kunci:
- sentimen: "positive", "negative", atau "abstain"
- emosi: JSON array berisi TEPAT 1 emosi dominan dari ["joy", "sadness", "anger", "disgust", "fear"] (atau [] jika abstain; jika sentimen="abstain", emosi WAJIB [])
- sentiment_evidence: kutipan persis dari ulasan
- emotion_evidence: JSON array berisi kutipan persis dari ulasan
- rationale: alasan singkat (1 kalimat)
- guideline_version: "v1.0"
- abstain_reason: null jika tidak abstain

Ulasan: {text}
Output JSON:"""

if __name__ == "__main__":
    run_experiment(
        config_id="B0",
        prompt_version="b0-v1.0",
        prompt_template=B0_TEMPLATE,
        test_csv_path=TEST_CSV,
    )