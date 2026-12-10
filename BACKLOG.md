# Bob Backlog

Tracked follow-ups, technical debt, and sidequest items discovered during implementation, debugging, and benchmark analysis. Keep [ROADMAP.md](ROADMAP.md) for the high-level architectural phases and use this backlog for concrete queued tasks not yet promoted to an active track in [conductor/index.md](conductor/index.md).

## Guidelines

- **Self-Contained & Mnemonic-Tagged:** Always pair numbered identifiers (phases, tracks, gaps, backlog IDs) with a short mnemonic and either define the item inline here or link directly to its canonical definition so entries remain unambiguous in fresh context.
- **Sidequests:** When you discover an out-of-scope bug, UX friction, performance opportunity, or cleanup item while working on another task, log it here with reproduction context and acceptance criteria instead of derailing the current task.
- **Data Isolation:** Any item touching `bob-s1` training, mining, calibration, or threshold selection must operate strictly on `eval/tasks/train/train_pool.json` and certified train rollouts ([`eval/harness/train_provenance.py`](eval/harness/train_provenance.py)), with zero reads from `eval/tasks/heldout/*` or `eval/results/heldout/*`.

---

## High Priority

### `[B-002]` Thresholded Semantic-Stall Loop Intervention (`semantic-loop-gating`)
- **Context:** While promoted `bob-s1-0.8b` (`exp_b_v2_jev114_emb_onlymm`) reached `0.6690` ROC-AUC (`0.6134` PR-AUC) on `train_acceptance` real-teacher windows and cleanly eliminated false positives at a `train_calibration`-fitted probability cutoff, live `shadow`-mode probes on `train_acceptance` (`208` probes across `20` tasks; see [held-out & shadow report](eval/results/bob_s1_jev114_heldout_100_report.md#L51-L62)) confirmed that raw argmax (`choice != "none"`) still over-triggers on productive SWE trajectories:
  - **Raw argmax:** flagged `6/59 (10.2%)` events across `2` passing SWE tasks (`swe_django__django-11039`, `swe_django__django-14580`) and `6/147` across `4` failing tasks.
  - **Calibrated `5%`-FPR cutoff (`p_stall >= 0.6582` fitted on `train_calibration`):** **`0/59 (0.0%)`** false flags on passing tasks while still flagging failing CTF task `ic_ctf_002` (`p_stall = 0.7145`).
- **Concrete Deliverables:**
  1. Bind a `train_calibration`-fitted `loop_guard` stall probability threshold (`p_stall >= 0.6582`) into [`services/bob_s1/contracts/calibration_profiles.json`](services/bob_s1/contracts/calibration_profiles.json).
  2. Extend [`internal/fsm/loop_guard.go`](internal/fsm/loop_guard.go) with thresholded semantic-stall advisory/intercept gating (so semantic stalls without exact repetition can intervene safely without relying on raw argmax).
  3. Validate end-to-end on certified `train_acceptance` (preserving strict zero held-out snooping per [`eval/harness/train_provenance.py`](eval/harness/train_provenance.py)) before enabling semantic-stall interception by default.

## Evaluation runtime follow-ups

- **Skill activation on short and research tasks.** Use training tasks to measure whether richer catalog descriptions and workflow triggers improve skill loading. Baseline `train_acceptance` telemetry shows low activation on short tasks (`0/7` on FRAMES in both arms; `1/18` Control and `3/18` Pressure-Only on InterCode-Bash, `0` duplicate loads) and `ic_bash_fs2_033` failed in both arms because Bob edited the file without echoing the transformed text in its final reply. Verify that any revised shell skill describes grading of Bob's final reply. Keep the held-out task and grader contracts fixed during the comparison.

## Resolved

- **`[B-001]` Re-train & Re-calibrate `bob-s1` for Compaction Selectivity and Semantic Stall Loops (`s1-retraining`):**
  - Built certified OpenRouter `typesafe/jev-1.14` loop-label dataset (`eval/results/jev_dataset_jev114`, `15,918` real windows, `0%` held-out overlap), retrained Stage 1 LoRA + Stage 2 `W_emb` refit (`exp_b_v2_jev114_emb_onlymm`, `model.pt` SHA-256 `9f0fb08f41fbd54c836f80d7baf9e861143a176387e22907a25c1eda5e957626`), selected via 5-fold CV strictly on `train_calibration`.
  - Promoted to `bob-s1-0.8b` with 4096-context `train_calibration` profiles (`bob-s1-0.8b/compaction/cal_v3_jev114_4k`, `bob-s1-0.8b/outcome_prefix/cal_v3_jev114_4k` in [`services/bob_s1/contracts/calibration_profiles.json`](services/bob_s1/contracts/calibration_profiles.json)), updated `DEFAULT_CHECKPOINT_SHA256` in [`services/bob_s1/bob_s1/config.py`](services/bob_s1/bob_s1/config.py), regenerated [`services/bob_s1/contracts/real_checkpoint_parity_fixtures.json`](services/bob_s1/contracts/real_checkpoint_parity_fixtures.json) (verified across `cpu fp32`, `cuda fp32`, `cuda bf16`), and exported GGUF/mmproj/`heads.pt` (`bob-s1-0.8b-q4_k_m.gguf`) via [`eval/jev/export_gguf.py`](eval/jev/export_gguf.py).
  - Enabled pressure-only compaction by default (`compaction_pressure_only=true`, `compaction_min_iterations=10`) across Go & [`eval/harness/runner.py`](eval/harness/runner.py) and added rootless Docker socket resolution (`resolve_docker_socket`).
  - Validated on locked `heldout_100` (**65/98, 66.3%** overall: `23/35` FRAMES, `11/18` Bash, `19/20` CTF, `12/25` SWE resolved / `25/25` patched, `101/101` calibrated compaction probes, `0` System-1 fallbacks/errors; see [held-out report](eval/results/bob_s1_jev114_heldout_100_report.md)).
- **Rootless Docker workspace ownership:** Added `isRootlessDaemon` detection (`/info` `SecurityOptions` `name=rootless` / `rootless`) in [`internal/sandbox/docker/driver.go`](internal/sandbox/docker/driver.go#L170-L202) so rootless daemons use `"0:0"` (mapped unprivileged host user UID:GID) while retaining `CapDrop: ["ALL"]` and `SecurityOpt: ["no-new-privileges"]`; verified in `TestDockerDriver_RealDocker_RootlessWritableWorkspace` against `bob-swe-django:local`.
- **ROCm frozen-checkpoint parity:** Controlled 4-way comparison (`cpu fp32` `0.00000`, `cuda fp32` `0.00001`, `cpu bf16` `0.05414`, `cuda bf16` `0.07275` logit delta / `0.005` max softmax probability delta) confirmed zero ROCm kernel or DeltaNet cache-cloning drift; [`services/bob_s1/contracts/conformance_fixtures.json`](services/bob_s1/contracts/conformance_fixtures.json) and [`services/bob_s1/tests/test_real_checkpoint_parity.py`](services/bob_s1/tests/test_real_checkpoint_parity.py) now enforce `0.001` `fp32` logit parity and `0.10` logit / `0.02` probability / argmax parity for `bf16`.
- **Existing scanner findings:** Refactored `ListIndexedKnowledgeIDs` in [`internal/knowledge/indexer.go`](internal/knowledge/indexer.go#L327-L335) to use `PrepareContext` (`0` Semgrep findings) and upgraded `filelock` (`4.2.10` → `4.3.2`) in [`services/bob_s1/uv.lock`](services/bob_s1/uv.lock) (`0` `osv-scanner` issues).
