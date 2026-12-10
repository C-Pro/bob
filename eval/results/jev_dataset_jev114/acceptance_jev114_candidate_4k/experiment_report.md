# Jev experiment report

Fixed-checkpoint held-out dev evaluation.

Temperature, class bias, balanced cutoff, and empirical deferral thresholds were fitted on cal only. Checkpoints used a fixed training budget.

| Model | Task | ROC-AUC | Bal Acc (Cal Thresh) | Bal Acc (Nat) | Macro-F1 | Brier | NLL | ECE | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_compact | compaction | 0.5000 | 0.5000 | 0.5000 | 0.4340 | 0.3604 | 0.5468 | 0.0383 | 0.0000 |
| current_policy | compaction | 0.9314 | 0.9314 | 0.9314 | 0.8711 | 0.1723 | 0.2895 | 0.1022 | 0.6617 |
| exp_b_v2_jev114_emb_onlymm | compaction | 0.9447 | 0.8991 | 0.8542 | 0.8388 | 0.1570 | 0.2549 | 0.0274 | 0.8571 |
| exp_b_v2_jev114_emb_onlymm | outcome_prefix | 0.9500 | 0.8000 | 0.9000 | 0.9000 | 0.2048 | 0.3336 | 0.1738 | 0.5278 |

## V2 Multi-Suite & Go/No-Go Summary

| Model | Generic Acc | Generic KL vs ZS | Loop Orig FPR | Loop Syn F1 | Emb 128/384 R@1 | Bi-Emb 128/384 R@1 | MM-Emb 128/384 R@1 | MM-Dec Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp_b_v2_jev114_emb_onlymm | 1.0000 | 0.0066 | 0.1250 | 1.0000 | 1.0000/1.0000 | 1.0000/1.0000 | 1.0000/1.0000 | 0.8421 |

Current-Policy reuses the teacher verdict that defines compaction labels; its score is circular, not independent policy validation.

Coverage is measured on held-out folds/dev using the cal threshold; <=5% error is not guaranteed.

Retrieval, per-class metrics, length buckets, latency, and memory details are in experiment_report.json.
