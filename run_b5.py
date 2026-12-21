"""B5: Self-Corrective / Adaptive RAG + LoRA/QLoRA Adapter pada base model yang sama.

Memakai pipeline retrieval, ChromaDB, BM25, reranker, planner, sufficiency score,
verifier, bounded repair, dan bounded retry (`max_retries=2`) yang IDENTIK dengan B4.
Satu-satunya perbedaan: `PeftModel.from_pretrained(base_model, adapter_path)`.

Contoh pemakaian:
  # Evaluasi di validation (cek overfit vs training):
  python run_b5.py --split val --seeds 42 --adapter-dir adapters/b5_qwen25_3b_lora

  # Run final B5 di test (3 seed):
  python run_b5.py --split test --seeds 42 100 207 --adapter-dir adapters/b5_qwen25_3b_lora
"""

import argparse
from pathlib import Path

from peft import PeftModel

from run_b3 import RERANKER_MODEL
from run_b4 import RESULTS_DIR, load_b4_components, run_b4_experiment


def main():
    parser = argparse.ArgumentParser(description="Jalankan B5 (B4 + LoRA/QLoRA adapter).")
    parser.add_argument("--adapter-dir", default="adapters/b5_qwen25_3b_lora")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--policy", choices=["adaptive", "fixed"], default="adaptive")
    parser.add_argument("--verifier", choices=["on", "off"], default="on")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--suff-threshold", type=float, default=0.55)
    parser.add_argument("--abstain-threshold", type=float, default=0.40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--reranker", default=RERANKER_MODEL)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    adapter_path = Path(args.adapter_dir)
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Adapter tidak ditemukan di {adapter_path} (tidak ada adapter_config.json). "
            "Jalankan train_b5_lora.py terlebih dahulu."
        )

    components = load_b4_components(args.reranker)
    print(f"Loading LoRA adapter from: {adapter_path} ...")
    components["model"] = PeftModel.from_pretrained(components["model"], str(adapter_path))
    components["model"].eval()

    prefix = f"B5_{args.tag}" if args.tag else f"B5_{args.split}_{args.policy}_ver{args.verifier}_r{args.max_retries}"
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
        config_id="B5",
        adapter_path=str(adapter_path),
    )


if __name__ == "__main__":
    main()
