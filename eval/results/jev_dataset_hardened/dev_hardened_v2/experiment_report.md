# Jev experiment report

Fixed-checkpoint held-out dev evaluation.

Temperature, class bias, balanced cutoff, and empirical deferral thresholds were fitted on cal only. Checkpoints used a fixed training budget.

| Model | Task | ROC-AUC | Bal Acc (Cal Thresh) | Bal Acc (Nat) | Macro-F1 | Brier | NLL | ECE | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_compact | compaction | 0.5000 | 0.5000 | 0.5000 | 0.3700 | 0.5248 | 0.7243 | 0.1414 | 0.0000 |
| current_policy | compaction | 0.9439 | 0.9439 | 0.9439 | 0.9334 | 0.1176 | 0.2252 | 0.0358 | 0.5214 |
| exp_b_v2_hardened_emb_onlymm | compaction | 0.8511 | 0.7643 | 0.7849 | 0.7713 | 0.3375 | 0.5622 | 0.0627 | 0.7117 |
| exp_b_v2_hardened_emb_onlymm | outcome_prefix | 0.8984 | 0.9062 | 0.6094 | 0.6364 | 0.1564 | 0.2329 | 0.1151 | 0.7222 |

## V2 Multi-Suite & Go/No-Go Summary

| Model | Generic Acc | Generic KL vs ZS | Loop Orig FPR | Loop Syn F1 | Emb 128/384 R@1 | Bi-Emb 128/384 R@1 | MM-Emb 128/384 R@1 | MM-Dec Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp_b_v2_hardened_emb_onlymm | 0.9556 | 0.0107 | 0.0000 | 1.0000 | 1.0000/1.0000 | 1.0000/1.0000 | 1.0000/1.0000 | 0.8333 |

Current-Policy reuses the teacher verdict that defines compaction labels; its score is circular, not independent policy validation.

Coverage is measured on held-out folds/dev using the cal threshold; <=5% error is not guaranteed.

Retrieval, per-class metrics, length buckets, latency, and memory details are in experiment_report.json.
