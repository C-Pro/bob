# Jev experiment report

Fixed-checkpoint held-out dev evaluation.

Temperature, class bias, balanced cutoff, and empirical deferral thresholds were fitted on cal only. Checkpoints used a fixed training budget.

| Model | Task | ROC-AUC | Bal Acc (Cal Thresh) | Bal Acc (Nat) | Macro-F1 | Brier | NLL | ECE | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_compact | compaction | 0.5000 | 0.5000 | 0.5000 | 0.4340 | 0.3604 | 0.5468 | 0.0383 | 0.0000 |
| current_policy | compaction | 0.9314 | 0.9314 | 0.9314 | 0.8711 | 0.1723 | 0.2895 | 0.1022 | 0.6617 |
| exp_b_v2_hardened_emb_onlymm | compaction | 0.8846 | 0.7925 | 0.7736 | 0.7766 | 0.2231 | 0.3534 | 0.0282 | 0.7218 |
| exp_b_v2_hardened_emb_onlymm | outcome_prefix | 0.9444 | 0.7667 | 0.5667 | 0.5781 | 0.2232 | 0.3643 | 0.1615 | 0.4722 |

Current-Policy reuses the teacher verdict that defines compaction labels; its score is circular, not independent policy validation.

Coverage is measured on held-out folds/dev using the cal threshold; <=5% error is not guaranteed.

Retrieval, per-class metrics, length buckets, latency, and memory details are in experiment_report.json.
