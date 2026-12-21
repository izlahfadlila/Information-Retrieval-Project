"""Training B5: LoRA (atau opsional QLoRA) pada Qwen/Qwen2.5-3B-Instruct
dengan Completion-Only Loss & Per-Sample Class-Weighted Loss (sqrt inverse-frequency).

Menyimpan bukti wajib untuk B5 & A4:
- Adapter: `<output-dir>/` (`adapter_config.json`, `adapter_model.safetensors`, tokenizer)
- Log training: `<output-dir>/training_logs.json` (config, class_weights, VRAM puncak,
  ukuran adapter, parameter trainable, train_loss vs eval_loss per epoch, overfit_gap)
- Kurva loss: `<output-dir>/training_curves.csv`

Contoh pemakaian (GPU 16 GB):
  python train_b5_lora.py --epochs 3 --lr 2e-4 --batch-size 4 --grad-accum 4 --max-seq-len 1024

Opsional jika VRAM terbatas (<10 GB):
  python train_b5_lora.py --use-qlora --epochs 3 --lr 2e-4 --batch-size 2 --grad-accum 8
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


class WeightedSFTDataset(Dataset):
    """Tokenisasi prompt + completion dengan masking prompt (-100) dan sample_weight."""

    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int):
        self.samples: list[dict] = []
        eos_id = tokenizer.eos_token_id
        truncated = 0

        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                prompt_msg = [{"role": "user", "content": rec["prompt"]}]
                prompt_text = tokenizer.apply_chat_template(
                    prompt_msg, tokenize=False, add_generation_prompt=True
                )
                completion_text = rec["completion"]

                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
                if eos_id is not None:
                    comp_ids = comp_ids + [eos_id]

                input_ids = prompt_ids + comp_ids
                labels = [-100] * len(prompt_ids) + comp_ids

                if len(input_ids) > max_seq_len:
                    truncated += 1
                    # Pastikan bagian completion sebisa mungkin utuh dengan memangkas dari awal prompt
                    keep_prompt = max(16, max_seq_len - len(comp_ids))
                    if len(comp_ids) >= max_seq_len:
                        input_ids = comp_ids[:max_seq_len]
                        labels = comp_ids[:max_seq_len]
                    else:
                        prompt_ids = prompt_ids[-keep_prompt:]
                        input_ids = prompt_ids + comp_ids
                        labels = [-100] * len(prompt_ids) + comp_ids

                self.samples.append(
                    {
                        "input_ids": input_ids,
                        "attention_mask": [1] * len(input_ids),
                        "labels": labels,
                        "sample_weight": float(rec.get("sample_weight", 1.0)),
                    }
                )

        print(f"Loaded {len(self.samples)} samples from {jsonl_path} (truncated={truncated})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class WeightedDataCollator:
    """Padding dinamis per batch untuk input_ids, attention_mask, labels, dan sample_weight."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels, weights = [], [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
            weights.append(f["sample_weight"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_weight": torch.tensor(weights, dtype=torch.float32),
        }


class WeightedLossTrainer(Trainer):
    """Trainer dengan per-sample weighted CrossEntropyLoss pada token completion saja."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        sample_weights = inputs.pop("sample_weight", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Shifted causal LM loss
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        bsz, seq_len, vocab = shift_logits.shape
        tok_loss = F.cross_entropy(
            shift_logits.view(-1, vocab),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, seq_len)

        valid_mask = (shift_labels != -100).float()
        per_sample_den = valid_mask.sum(dim=1).clamp(min=1.0)
        per_sample_loss = (tok_loss * valid_mask).sum(dim=1) / per_sample_den

        if sample_weights is not None and self.model.training:
            sw = sample_weights.to(per_sample_loss.device, dtype=per_sample_loss.dtype)
            # Normalisasi di level batch tidak dilakukan agar bobot absolut kelas minoritas tetap terjaga
            loss = (per_sample_loss * sw).mean()
        else:
            loss = per_sample_loss.mean()

        return (loss, outputs) if return_outputs else loss


def dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def main():
    parser = argparse.ArgumentParser(description="Train B5 LoRA / QLoRA dengan class-weighted SFT loss.")
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--train-jsonl", default="data/sft/train_sft.jsonl")
    parser.add_argument("--val-jsonl", default="data/sft/val_sft.jsonl")
    parser.add_argument("--weights-json", default="data/sft/class_weights.json")
    parser.add_argument("--output-dir", default="adapters/b5_qwen25_3b_lora")
    parser.add_argument("--use-qlora", action="store_true", help="Aktifkan QLoRA 4-bit NF4 (opsional bila VRAM terbatas).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = has_cuda and not use_bf16
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    print(f"Device: {'cuda' if has_cuda else 'cpu'} | mode={'QLoRA-4bit' if args.use_qlora else 'LoRA'} | dtype={compute_dtype}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs = {"device_map": "auto"}
    model_sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in model_sig:
        load_kwargs["dtype"] = compute_dtype
    else:
        load_kwargs["torch_dtype"] = compute_dtype

    if args.use_qlora:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
    model.config.use_cache = False
    if args.use_qlora:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    train_ds = WeightedSFTDataset(Path(args.train_jsonl), tokenizer, args.max_seq_len)
    val_ds = WeightedSFTDataset(Path(args.val_jsonl), tokenizer, args.max_seq_len)
    collator = WeightedDataCollator(pad_token_id=tokenizer.pad_token_id)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    ta_kwargs = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": "cosine",
        "logging_steps": 10,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit" if args.use_qlora else "adamw_torch",
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
    }
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        steps_per_epoch = max(1, len(train_ds) // max(1, args.batch_size * args.grad_accum))
        ta_kwargs["warmup_steps"] = max(1, int(round(steps_per_epoch * args.epochs * args.warmup_ratio)))
    if "gradient_checkpointing_kwargs" in ta_params:
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    training_args = TrainingArguments(**ta_kwargs)
    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    if has_cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train()
    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if has_cuda else 0.0

    # Simpan adapter terbaik + tokenizer
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Ekstrak ringkasan log per epoch untuk audit overfitting
    history = trainer.state.log_history
    epoch_eval = {round(h["epoch"]): h["eval_loss"] for h in history if "eval_loss" in h and "epoch" in h}
    epoch_train: dict[int, list[float]] = {}
    for h in history:
        if "loss" in h and "epoch" in h:
            ep = max(1, int(round(h["epoch"] + 0.499)))
            epoch_train.setdefault(ep, []).append(float(h["loss"]))

    curve_rows = []
    for ep in sorted(set(epoch_eval) | set(epoch_train)):
        tr_l = sum(epoch_train[ep]) / len(epoch_train[ep]) if ep in epoch_train else None
        ev_l = epoch_eval.get(ep)
        gap = (ev_l - tr_l) if (ev_l is not None and tr_l is not None) else None
        curve_rows.append(
            {
                "epoch": ep,
                "train_loss": round(tr_l, 4) if tr_l is not None else None,
                "eval_loss": round(ev_l, 4) if ev_l is not None else None,
                "overfit_gap": round(gap, 4) if gap is not None else None,
            }
        )
    curves_csv = out_dir / "training_curves.csv"
    pd.DataFrame(curve_rows).to_csv(curves_csv, index=False)

    weights_info = {}
    wp = Path(args.weights_json)
    if wp.exists():
        weights_info = json.loads(wp.read_text(encoding="utf-8"))

    adapter_size_mb = dir_size_mb(out_dir) - (dir_size_mb(ckpt_dir) if ckpt_dir.exists() else 0.0)
    logs_payload = {
        "base_model": args.model_name,
        "method": "qlora_4bit" if args.use_qlora else "lora",
        "dtype": str(compute_dtype),
        "hyperparams": {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "max_seq_len": args.max_seq_len,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "class_weights_info": weights_info,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(100.0 * trainable_params / max(1, total_params), 4),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "final_train_loss": train_result.training_loss,
        "elapsed_seconds": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
        "adapter_size_mb": round(max(0.0, adapter_size_mb), 2),
        "epoch_curves": curve_rows,
        "raw_log_history": history,
    }
    logs_path = out_dir / "training_logs.json"
    logs_path.write_text(json.dumps(logs_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Training B5 Selesai ===")
    print(f"  Adapter saved   : {out_dir} ({logs_payload['adapter_size_mb']:.2f} MB)")
    print(f"  Elapsed time    : {elapsed_sec:.1f} s")
    print(f"  Peak VRAM       : {peak_vram_mb:.1f} MB")
    print(f"  Best eval_loss  : {trainer.state.best_metric}")
    print(f"  Curves CSV      : {curves_csv}")
    print(f"  Training logs   : {logs_path}")


if __name__ == "__main__":
    main()
