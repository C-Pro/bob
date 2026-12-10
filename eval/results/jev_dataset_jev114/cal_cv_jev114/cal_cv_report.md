# Jev experiment report

Out-of-fold 5-fold grouped CV strictly on cal; dev remains untouched.

Temperature, class bias, balanced cutoff, and empirical deferral thresholds were fitted on cal only. Checkpoints used a fixed training budget.

| Model | Task | Raw ROC-AUC | Within-Fold AUC | Cal-OOF AUC (diag) | Bal Acc (Cal Thresh) | Bal Acc (Nat) | Macro-F1 | Brier | NLL | ECE | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| always_compact | compaction | 0.5000 | 0.5000 | 0.4294 | 0.5000 | 0.5000 | 0.4144 | 0.4228 | 0.6162 | 0.0421 | 0.0000 |
| current_policy | compaction | 0.9258 | 0.9086 | 0.9033 | 0.9258 | 0.9258 | 0.8838 | 0.1754 | 0.3007 | 0.0911 | 0.6027 |
| exp_b_v2_hardened_emb_onlymm | compaction | 0.9310 | 0.9099 | 0.9127 | 0.8611 | 0.8042 | 0.8300 | 0.2016 | 0.3799 | 0.0453 | 0.6301 |
| exp_b_v2_hardened_emb_onlymm | outcome_prefix | 0.8989 | 0.9053 | 0.8100 | 0.7554 | 0.7837 | 0.7913 | 0.2007 | 0.3905 | 0.0846 | 0.7761 |
| exp_b_v2_jev114/snapshots/u0020 | compaction | 0.9179 | 0.9070 | 0.8985 | 0.8431 | 0.7638 | 0.7955 | 0.2193 | 0.4005 | 0.0444 | 0.4384 |
| exp_b_v2_jev114/snapshots/u0020 | outcome_prefix | 0.9111 | 0.9298 | 0.8315 | 0.7554 | 0.8288 | 0.8377 | 0.1931 | 0.3778 | 0.1130 | 0.7761 |
| exp_b_v2_jev114/snapshots/u0040 | compaction | 0.9456 | 0.9333 | 0.9342 | 0.8738 | 0.8432 | 0.8644 | 0.1680 | 0.3240 | 0.0347 | 0.7489 |
| exp_b_v2_jev114/snapshots/u0040 | outcome_prefix | 0.9205 | 0.9418 | 0.8315 | 0.7796 | 0.8194 | 0.8194 | 0.1971 | 0.3929 | 0.0819 | 0.7910 |
| exp_b_v2_jev114/snapshots/u0060 | compaction | 0.9546 | 0.9425 | 0.9469 | 0.8996 | 0.8589 | 0.8775 | 0.1463 | 0.2869 | 0.0250 | 0.7991 |
| exp_b_v2_jev114/snapshots/u0060 | outcome_prefix | 0.9178 | 0.9378 | 0.8235 | 0.7534 | 0.8194 | 0.8194 | 0.1958 | 0.4113 | 0.0706 | 0.7910 |
| exp_b_v2_jev114/snapshots/u0080 | compaction | 0.9591 | 0.9510 | 0.9512 | 0.9015 | 0.8602 | 0.8737 | 0.1410 | 0.2724 | 0.0261 | 0.8265 |
| exp_b_v2_jev114/snapshots/u0080 | outcome_prefix | 0.9178 | 0.9378 | 0.8194 | 0.7534 | 0.7931 | 0.8091 | 0.1950 | 0.4139 | 0.0684 | 0.8060 |

## V2 Multi-Suite & Go/No-Go Summary

| Model | Generic Acc | Generic KL vs ZS | Loop Orig FPR | Loop Syn F1 | Emb 128/384 R@1 | Bi-Emb 128/384 R@1 | MM-Emb 128/384 R@1 | MM-Dec Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp_b_v2_hardened_emb_onlymm | 0.9394 | 0.0151 | 0.0000 | 1.0000 | 0.9905/0.9905 | 1.0000/1.0000 | 1.0000/1.0000 | 0.9412 |
| exp_b_v2_jev114/snapshots/u0020 | 0.9394 | 0.0124 | 0.0000 | 1.0000 | 0.9905/0.9905 | 1.0000/1.0000 | 1.0000/1.0000 | 1.0000 |
| exp_b_v2_jev114/snapshots/u0040 | 0.9394 | 0.0128 | 0.0106 | 1.0000 | 0.9905/0.9905 | 1.0000/1.0000 | 1.0000/1.0000 | 1.0000 |
| exp_b_v2_jev114/snapshots/u0060 | 0.9394 | 0.0182 | 0.0638 | 1.0000 | 0.9905/0.9905 | 1.0000/1.0000 | 1.0000/1.0000 | 1.0000 |
| exp_b_v2_jev114/snapshots/u0080 | 0.9394 | 0.0194 | 0.1011 | 1.0000 | 0.9905/0.9905 | 1.0000/1.0000 | 1.0000/1.0000 | 1.0000 |

### Real-Teacher Loop Guard (V1)

| Model | Real Loop AUC | Raw FPR | Raw Rec | Raw Prec | Rec@5%FPR | Rec@10%FPR |
|---|---:|---:|---:|---:|---:|---:|
| exp_b_v2_hardened_emb_onlymm | 0.5332 | 0.0000 | 0.0000 | 0.0000 | 0.1765 | 0.1912 |
| exp_b_v2_jev114/snapshots/u0020 | 0.6629 | 0.0000 | 0.0000 | 0.0000 | 0.1618 | 0.2647 |
| exp_b_v2_jev114/snapshots/u0040 | 0.6967 | 0.0106 | 0.0588 | 0.6667 | 0.1765 | 0.2647 |
| exp_b_v2_jev114/snapshots/u0060 | 0.7117 | 0.0638 | 0.2059 | 0.5385 | 0.1765 | 0.2941 |
| exp_b_v2_jev114/snapshots/u0080 | 0.7220 | 0.1011 | 0.3824 | 0.5778 | 0.1765 | 0.3235 |

Current-Policy reuses the teacher verdict that defines compaction labels; its score is circular, not independent policy validation.

Coverage is measured on held-out folds/dev using the cal threshold; <=5% error is not guaranteed.

Retrieval, per-class metrics, length buckets, latency, and memory details are in cal_cv_report.json.
