# Ablation A4 Summary (`test`, parent=B4 adaptive/ver=on/r=2)

| Metrik | no_adapter (B4) mean±std | LoRA (B5) mean±std | Delta (B5 - B4) |
| --- | --- | --- | --- |
| `parse_rate` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.0000 |
| `sent_macro_f1` | 0.9609 ± 0.0022 | 0.9597 ± 0.0000 | -0.0012 |
| `emo_macro_f1` | 0.4673 ± 0.0074 | 0.6050 ± 0.0102 | +0.1377 |
| `emo_micro_f1` | 0.7046 ± 0.0056 | 0.8314 ± 0.0020 | +0.1268 |
| `f1_joy` | 0.8871 ± 0.0064 | 0.9890 ± 0.0000 | +0.1020 |
| `f1_sadness` | 0.6456 ± 0.0170 | 0.8351 ± 0.0025 | +0.1895 |
| `f1_anger` | 0.2222 ± 0.0000 | 0.5746 ± 0.0086 | +0.3524 |
| `f1_disgust` | 0.5818 ± 0.0257 | 0.6263 ± 0.0571 | +0.0444 |
| `f1_fear` | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | +0.0000 |
| `sent_ev_support` | 0.9727 ± 0.0049 | 1.0000 ± 0.0000 | +0.0273 |
| `emo_ev_support` | 0.9868 ± 0.0002 | 1.0000 ± 0.0000 | +0.0132 |
| `abstain_rate_emo` | 0.2400 ± 0.0141 | 0.0033 ± 0.0047 | -0.2367 |
| `unsupported_claims_rate` | 0.0211 ± 0.0027 | 0.0000 ± 0.0000 | -0.0211 |
| `false_refusal_rate` | 0.0233 ± 0.0047 | 0.0000 ± 0.0000 | -0.0233 |
| `avg_in_tok` | 4497.1900 ± 37.0920 | 2745.8900 ± 33.8421 | -1751.3000 |
| `avg_lat_ms` | 2715.9581 ± 11.9771 | 3083.6827 ± 20.9463 | +367.7246 |

## Resource & Overfit Audit (`training_logs.json`)

- Method: `lora` (`dtype=torch.bfloat16`)
- Trainable params: `29933568` / `3115872256` (`0.9607%`)
- Adapter size: `125.16 MB`
- Training time: `396.96 s`
- Peak VRAM: `14057.67 MB`
- Best eval_loss: `0.04064936935901642` (checkpoint: `adapters/b5_qwen25_3b_lora/checkpoints/checkpoint-147`)

| epoch | train_loss | eval_loss | overfit_gap |
| --- | --- | --- | --- |
| 1 | 1.0945 | 0.0476 | -1.0469 |
| 2 | 0.1448 | 0.0418 | -0.1029 |
| 3 | 0.0775 | 0.0406 | -0.0368 |

## Generalization Gap (`val` vs `test` B5)

- `sent_macro_f1`: val=`0.9498`, test=`0.9597`, gap=`-0.0100`
- `emo_macro_f1`: val=`0.7437`, test=`0.6050`, gap=`+0.1387`

## OOD / Hard-Subset Breakdown (mean across seeds)

| ood_subset | n | B4 sent_f1 | B5 sent_f1 | B4 emo_f1 | B5 emo_f1 | Delta emo_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| `long_review_gt25w` | 5 | 1.0000 | 1.0000 | 0.3600 | 0.6000 | +0.2400 |
| `code_mixed_en` | 23 | 0.9251 | 0.8873 | 0.3091 | 0.5600 | +0.2509 |
| `conflict_or_no_ev` | 12 | 0.9444 | 0.9111 | 0.4685 | 0.6037 | +0.1351 |
| `hard_combined_ood` | 66 | 0.9484 | 0.9469 | 0.4256 | 0.5937 | +0.1681 |
