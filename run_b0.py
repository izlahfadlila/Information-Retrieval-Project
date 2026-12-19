from llm_utils import run_experiment

TEST_CSV = "/home/nadia/ProjectIR/data/test.csv"

B0_TEMPLATE = """Analisis sentimen dan emosi ulasan e-commerce berikut.
Kembalikan JSON dengan kunci: sentimen (positive/negative/abstain), emosi (daftar dari: joy, sadness, anger, disgust, fear), sentiment_evidence, emotion_evidence, guideline_version, abstain_reason.

Ulasan: {text}
Output JSON:"""

if __name__ == "__main__":
    run_experiment(
        config_id="B0",
        prompt_version="b0-v1.0",
        prompt_template=B0_TEMPLATE,
        test_csv_path=TEST_CSV,
    )