# Bob Roadmap

This roadmap starts from Bob's current implementation and outlines the path to a
resource-conscious, continuously improving AI agent.

Bob learns first through fast, non-parametric mechanisms—user-approved memory,
reusable skills, memory consolidation, and evaluated reflective prompt/skill
updates—before consolidating recurring patterns into model weights.

```text
+-----------------------------------------------------------------------------------+
|                                PHASED ARCHITECTURE                                |
+-----------------------------------------------------------------------------------+
| [DONE] Foundations  Core Bot, CLI (`bob -p`), Ring Buffer, CortexDB Hybrid RAG,   |
|                     User-Validated Skills & Structured Memory, Docker & Bwrap     |
|                     Sandboxes, Durable FSM, Cron Scheduler, S3 Backups,           |
|                     Trajectory Logging, Reward Engine (`/feedback`), S3 Exporter  |
| [DONE] Phase 1      Context Assembly, Episodic Index & Adaptive Task Compaction   |
| [DONE] Phase 2      Non-Parametric "Sleep": GEPA Skill & Memory Consolidation     |
| [DONE] Phase 3      Evaluation Dataset & Deterministic CLI Gatekeeper Harness     |
| [DONE] Phase 4      Lightweight Local Control-Plane / Decision Model (Fast/Slow)  |
| [DONE] Phase 5      Local Open-Weights Actor Backend & Tiered Model Router        |
| [DONE] Phase 6      Offline Shared-Path PESO & Knowledge Seeding Pipeline         |
| [NEXT] Phase 7      SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle        |
| [NEXT] Phase 8      Sleep-Inspired Sandbox "Dreaming" & Synthetic Rehearsal       |
+-----------------------------------------------------------------------------------+
```

## Completed Foundation

The following subsystems are already implemented and tested in the repository:

- **Core Agent, Besedka Gateway & CLI Runner:** Besedka WebSocket/REST gateway
  (`internal/gateway`), OpenAI-compatible LLM client (`internal/llm`), decoupled
  core engine (`internal/agent`, `internal/agentapi`), and standalone one-shot CLI
  frontend (`cmd/bob`, `internal/cli`).
- **Ring Buffer, SQLite Store & Encrypted Backups:** Bounded per-chat ring buffer
  (`internal/chatcontext`), canonical SQLite storage (`internal/store`,
  `internal/agentstore`), conversational memory indexing and regeneration
  (`internal/memory`), local SIMD embeddings (`internal/llm/local_embedder.go`),
  and `BOBB` v2 `AES-256-GCM` / `HKDF-SHA256` encrypted S3 backups with encrypted `manifest.bobb` and opaque object keys (`internal/backup`).
- **User-Validated Skills & Structured Memory:** Relational + CortexDB hybrid
  knowledge store (`internal/knowledge`), budget-bounded agent discovery/loading/
  proposal tools (`propose_*`, `discover_*`, `load_*` in
  `internal/tools/knowledge_tools.go`), and human-in-the-loop `/skill` and
  `/memory` approval commands (`internal/commands/skill.go`,
  `internal/commands/memory.go`).
- **Tool Framework, Attachments & Web Research:** JSON-Schema tool registry and
  combinators (`internal/tools`), attachment handling, resilient multi-provider
  web search (`exa -> tavily -> parallel -> searxng -> wikipedia`), readability
  web fetcher, and per-session token/execution budgets (`internal/tools/budget.go`).
- **Pluggable Sandboxes (Docker & Bubblewrap):** Isolated execution drivers for
  both Docker (`internal/sandbox/docker`) and low-overhead Linux Bubblewrap
  (`internal/sandbox/bwrap`) with restricted network proxy forwarding
  (`cmd/bob-proxy-fwd`).
- **Durable FSM & Cron Task Scheduler:** SQLite-backed finite state machine
  (`internal/fsm`) with crash recovery, parallel/sequential tool dispatch, and
  cron-based out-of-band task execution (`internal/scheduler`,
  `internal/agent/scheduled`).
- **Trajectory Logging, Reward Engine & S3 Exporter:** Turn-by-turn trajectory and
  outbox event capture (`internal/trajectory`), scalar reward calculation
  ($R_{\text{eval}}$ from tool exit codes, completion status, and explicit
  `/feedback` commands in `internal/commands/feedback.go`), privacy/consent
  tracking, and async S3/MinIO JSONL.zst export (`internal/trajectory/exporter.go`,
  `internal/objectstore`).

## Design Principles

- **Fast learning before weight updates:** Prefer structured memory, procedural
  skills, non-parametric sleep consolidation[^sleep], and retrieval improvements
  when they can solve the problem at zero GPU cost.
- **User authority:** Proposed memories and skills remain inactive until the
  affected user explicitly approves them (or, for evolved skill revisions, until
  they pass deterministic sandbox verification and user review).
- **Evidence before promotion:** Changes to skills, prompts, or LoRA adapters must
  pass a deterministic evaluation gatekeeper before deployment.
- **Separate knowledge types:** Raw chat history, durable facts, user preferences,
  procedural skills, active task state, and model-training trajectories have
  different lifecycles and must not be stored as interchangeable text chunks.
- **Privacy by construction:** DM-derived information remains strictly scoped to
  that user. Private facts and unapproved trajectories must never enter global
  skills or training exports without explicit authorization.
- **Reversible evolution:** Prompts, skills, memories, datasets, and LoRA adapters
  are versioned. Every promoted change can be inspected, disabled, or rolled back
  (e.g., via `SafeMERGE`[^safemerge] or adapter hot-switching).
- **Resource- and bandwidth-aware continual learning:** Offload frequent
  control-plane judgments to a tiny local decision model while optimizing the main
  actor for commodity hardware using sparse MoE or compact dense models with
  shared-path LoRA adapters, paired with zero-GPU non-parametric reflection[^gepa]
  and short, inexpensive offline PESO[^peso] training passes.

---

## Phase 1: Context Assembly, Episodic Index, and Adaptive Compaction

While `internal/knowledge` and `internal/tools/knowledge_tools.go` already provide
user-validated skills and structured memories, long-running multi-step workflows
still need unified context assembly, episodic navigation over older history, and
bounded working state.

### 1.1 Context Assembly and Episodic Index

Add a context builder that independently selects and budgets:

1. Recent conversation turns (`internal/chatcontext`).
2. Relevant raw historical passages (`internal/memory`).
3. Approved structured memories (`internal/knowledge`).
4. Approved procedural skills (`internal/knowledge`).

The builder must enforce per-source token budgets, deduplicate overlapping
content, preserve provenance, and expose which items were injected into
`Trajectory.TaskState` ($\Phi_{\text{task}}$) and `Trajectory.ActiveSkills` for
audit and downstream training.

Segment older chat history into task or topic episodes so retrieval does not have
to search only isolated message chunks. Each derived episode should contain a
source message range, participants, time range, topic tags, task status, and a
compact description of what happened. Episode summaries are navigation indexes,
not approved memories: they remain linked to raw messages, are marked as
model-derived, and cannot silently become trusted facts.

### 1.2 Active Task State and Adaptive Compaction

Add adaptive task-context compaction to `internal/fsm` based on the SelfCompact[^selfcompact]
approach: periodically ask the model, using a small explicit rubric, whether the
current tool trajectory has reached a safe semantic boundary for compaction.

Keep three distinct context horizons:

1. **Recent chat context:** The ring buffer for conversational continuity.
2. **Active task context:** Original task, compacted task state, a short raw tail,
   and the tool interactions still needed by the current subtask.
3. **Long-term context:** Approved memories and skills, plus searchable raw history.

Compaction is a view over an immutable trajectory, not deletion. The full messages,
tool calls, tool results, and earlier compacted states remain durably stored in
`internal/fsm` and `internal/trajectory`.

#### Compaction Trigger & Structured Task State

At configurable tool-iteration or token intervals (defaulting to a `128 KiB` / `131,072`-byte soft threshold with `reasoning_effort: "none"` on compaction calls, paired with a hard token-budget backstop and opt-in System-1 compaction probing), compact when a subtask has completed and its result is verified, when a search has converged on durable findings, or when an earlier failed approach is no longer active. Do not compact while a tool call is in flight, when the most recent observation has not yet been interpreted, or when the agent is repeating itself.

The compacted state uses a stable schema:

- Original objective and immutable user constraints.
- Completed and verified findings, with references to source events.
- Decisions made and approaches rejected.
- Current subgoal and next intended actions.
- Unresolved questions, risks, and blockers.
- Produced artifacts, paths, identifiers, and relevant versions.
- Loaded skill IDs and memory IDs that remain applicable.
- A short raw tail containing recent unresolved interactions.

System instructions, the original user request, security constraints, and pending
tool-call protocol messages remain pinned. Provide a `recall_task_history` tool to
narrowly retrieve omitted raw events when the compacted state lacks a needed
detail.

### Acceptance Criteria

- Long FSM workflows can compact and resume after restart without losing their
  original objective, verified findings, active subgoal, or pending tool state.
- Raw task events remain recoverable via `recall_task_history` after any number of
  compactions.
- Context assembly records exact loaded skill and memory versions on recorded
  trajectories.

---

## Phase 2: Non-Parametric "Sleep" — GEPA Skill Evolution & Memory Consolidation [COMPLETED]

> **Implementation Spec:** Completed in Conductor track [`non-parametric-sleep_20261202`](conductor/archive/non-parametric-sleep_20261202/spec.md) (`Phase 2.1` trajectory tracking in `internal/trajectory`, `Phase 2.2` GEPA reflection & single-transaction staging in `internal/sleep` & `internal/knowledge`, `Phase 2.3` TTL memory/CortexDB orphan/episode maintenance, cron worker in `internal/sleep/worker.go`, `/sleep` + `/skill show` provenance in `internal/commands` & `internal/gateway`, and CLI triggers in `cmd/agent` & `cmd/bob`).

Before spending GPU compute on weight updates, close the Fast-Slow Training (FST)[^fst]
"Fast Loop" and the non-parametric consolidation stage of *Language Models Need
Sleep*[^sleep] in pure Go using the existing `internal/trajectory`,
`internal/knowledge`, `internal/memory`, and `internal/scheduler` packages.

### 2.1 Trajectory Consolidation Tracking

Extend `internal/trajectory` to track which recorded sessions have been processed
by the offline sleep loop:

- Add consolidation tracking metadata (e.g., `consolidated_at` timestamp or status)
  to `trajectories`.
- Provide queries for unconsolidated trajectories prioritized by high surprise or
  failure signal: negative evaluation rewards ($R_{\text{eval}} < 0$), non-zero
  sandbox/tool exit codes, budget exhaustion, or explicit user corrections via
  `/feedback`.

### 2.2 GEPA Reflective Skill Optimizer (Fast Weights)

In Fast-Slow Training[^fst] (combining GEPA[^gepa] and CISPO[^cispo]), declarative
task quirks and tool error recovery rules are absorbed rapidly into non-parametric
prompts and skills rather than forced immediately into slow network weights:

- Schedule a background sleep worker (`internal/sleep`) via `internal/scheduler`
  (plus a manual `/sleep` or CLI trigger).
- Group high-signal unconsolidated trajectories by task or active skill context.
- Pass the execution traces, CoT thoughts, tool arguments, and `stderr`/exit codes
  to an external teacher/proposer model to produce either:
  1. A candidate revision (`ProposeSkill` with `RevisesVersionID`) patching an
     existing skill in `internal/knowledge` that failed or needed user correction.
  2. A new candidate skill distilled from a successful multi-step recovery trace.
- Stage candidate skills as `proposed` revisions in `internal/knowledge` so the
  user can inspect and approve them via `/skill show` and `/skill approve` (and
  optionally pre-verify them with deterministic `bwrap` dry runs).

### 2.3 Archival Memory & Knowledge Garbage Collection

Unchecked RAG accumulation degrades retrieval precision over time due to stale or
contradicted facts (as shown in MemoryAgentBench[^memoryagentbench] and
MemBench[^membench]):

- Run a scheduled maintenance pass across `internal/knowledge`,
  `internal/memory/regenerate.go`, and CortexDB (`graph_cleanup`, `memory_sync`).
- Identify duplicate entities, expire stale episodic chunks, and propose
  superseding revisions or cleanup for contradicted user facts while keeping raw
  chat transcripts immutable.

### Acceptance Criteria

- Unconsolidated high-surprise/negative-reward trajectories are automatically
  analyzed during scheduled sleep passes and marked consolidated idempotently.
- GEPA reflection proposes inspectable skill patches or new draft skills in
  `internal/knowledge` without auto-activating unapproved changes.
- Scheduled memory maintenance prunes stale index entries and reconciles
  `internal/knowledge` with CortexDB without mutating raw chat history.

---

## Phase 3: Evaluation Dataset and Deterministic CLI Gatekeeper Harness [COMPLETED]

A fast, reproducible measurement and gatekeeping system has been established in [`eval/`](eval/README.md) around `cmd/bob` (`internal/cli/runner.go`), `internal/sandbox/bwrap`, and official Docker testbeds:

### 3.1 Bob Evaluation Dataset & Task Pools

Versioned task manifests are committed under [`eval/tasks/`](eval/tasks/):
- **Frozen 100-Task Held-Out Suite (`eval/tasks/heldout_100.json`):** Frozen benchmark suite with verified SHA256 (`7d16e983...`), covering DeepMind FRAMES (35 tasks), InterCode-Bash (20 tasks), InterCode-CTF (20 tasks), and SWE-bench Lite (25 tasks).
- **Smoke Suite (`eval/tasks/smoke_4.json`):** 4-task fast sanity check across all 4 benchmark categories.
- **Training Pools (`eval/tasks/train_pool.json`, `eval/tasks/train_20.json`):** 800+ task pool partitioned from held-out cases, reserved for Phase 4 offline trajectory curation and decision model training.

### 3.2 Deterministic CLI Gatekeeper & Docker Testbed

The evaluation runner ([`eval/harness/runner.py`](eval/harness/runner.py)) provides:
- **Bubblewrap Execution:** Millisecond sandbox isolation with strictly scoped mounts and zero host DB pollution (ephemeral per-task SQLite directories).
- **Docker SWE-bench Evaluation:** Direct integration with `swebench.harness.run_evaluation`, testing generated git diff patches inside official Django containers with full `FAIL_TO_PASS` and `PASS_TO_PASS` test suites.
- **Grader Oracle Verification:** [`eval/harness/test_grader_controls.py`](eval/harness/test_grader_controls.py) verifies positive and negative controls across all 4 grading mechanisms.
- **Replayable Trajectory Archive:** Complete turn-by-turn prompts, reasoning, tool calls, and compaction checkpoints are permanently archived in [`eval/results/`](eval/results/).

### 3.3 Evaluation Results (`heldout_100`)

- **Latest Local `Qwen4-35B-A3B` (`UD-IQ4_XS` via `lemond`, `128 KiB` no-reason compaction + `1024` reasoning budget default):** **73.5%** overall graded pass (`72 / 98`: `71.4%` FRAMES `25/35`, `55.6%` InterCode-Bash `10/18`, `100.0%` InterCode-CTF `20/20`, `68.0%` SWE-bench Lite Docker resolution `17/25` / `96.0%` patched `24/25`; note the `1024` cap was selected via sweep on those `25` SWE tasks—see [qwen4_128k_rb1024_heldout_100_report.md](eval/results/qwen4_128k_rb1024_heldout_100_report.md)).
- **Historical Local Baseline (`Qwen3.6-35B-A3B-MTP-GGUF`):** **55.0%** (`55 / 100`: `62.9%` FRAMES, `55.0%` InterCode-Bash, `85.0%` InterCode-CTF, `20.0%` SWE-bench Lite Docker resolution / `76.0%` patched). See [baseline_100_report.md](eval/results/baseline_100_report.md).

---

## Phase 4: Lightweight Local Control-Plane / Decision Model

> **Implementation Specs:** Local `bob-s1` integration shipped in [`bob-s1-go-integration_20261119`](conductor/archive/bob-s1-go-integration_20261119/spec.md) and hardened in [`bob-s1-control-plane-hardening_20261121`](conductor/archive/bob-s1-control-plane-hardening_20261121/spec.md). Decoupled model-role configuration (`EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY`, YAML `embedding:`) and external decision model API support (`SYSTEM1_PROTOCOL=jev` over `POST /v1/systemone`, compatible with Jev, Clef / Clef-Flash, and Kev) shipped in [`model-config-separation-and-decision-api_20261219`](conductor/archive/model-config-separation-and-decision-api_20261219/spec.md).

Running the primary actor or an external cloud API for every internal harness
decision (such as compaction probes, loop detection, or routing) adds unnecessary
latency and token cost. Introduce a dedicated, ultra-lightweight local decision
model (e.g., in the 0.5B–3B parameter class) to handle bounded control-plane tasks
with sub-second latency, and improve it via the same Fast/Slow continual learning
loop[^fst][^peso] before scaling weight updates to the main actor.

### 4.1 Control-Plane Responsibilities

Equip the Go harness (`internal/fsm`, `internal/memory`, `internal/llm`) to delegate
structured classification and small-schema JSON judgments to the local decision
model:

- **SelfCompact Rubric Probing:** Evaluate whether an active FSM trajectory has
  reached a safe semantic boundary for compaction (`should_compact`)[^selfcompact].
- **Stuck / Pathology & Loop Detection:** Inspect recent reasoning traces, tool
  arguments, and `stderr` outputs to detect semantic wheel-spinning, unproductive
  retries, or goal drift beyond exact string-match heuristics.
- **Episodic Segmentation & Tagging:** Generate topic tags, task status labels, and
  compact navigation summaries when chat batches are evicted into
  `memory_episodes`.
- **Implicit User Feedback & Surprise Scoring:** Estimate implicit satisfaction or
  correction signals from follow-up user turns for $R_{\text{eval}}$ calculation in
  `internal/trajectory`.
- **Pre-Routing & Escalation Gate:** Estimate task complexity and decide whether a
  request can be handled locally, requires specific skills/memories, or should
  escalate to the External Teacher tier.

### 4.2 Fast/Slow Continual Learning for the Decision Model

Because the decision model is tiny and emits structured verdicts that can be
checked against downstream trajectory outcomes ($R_{\text{eval}}$, compaction
recovery rate, and teacher labels), it serves as a low-cost proving ground for
Bob's Fast/Slow learning pipeline:

1. **Fast Loop (GEPA Rubric & Few-Shot Evolution)[^gepa][^fst]:** During Phase 2
   sleep passes, compare the decision model's verdicts against actual trajectory
   outcomes (e.g., whether a compaction lost needed context and forced a
   `recall_task_history` call, or whether a stuck loop went undetected). Use the
   teacher model to refine the decision model's classification rubrics and
   few-shot anchors.
2. **Slow Loop (PESO Adapter Consolidation)[^peso]:** Periodically distill
   teacher-labeled control decisions and evolved GEPA rubrics into the decision
   model's LoRA adapter (`FST-distill`[^fst] / `S2L`[^s2l]) anchored by PESO
   Softmax-KL regularization. Training a 0.5B–3B model takes only minutes on
   commodity hardware and validates the entire dataset-building, gatekeeping, and
   adapter hot-reload stack end-to-end.

### Acceptance Criteria

- Control-plane probes (compaction rubric, semantic stuck detection, episode
  tagging) execute locally with minimal memory overhead and zero external API token
  cost.
- Decision model verdicts and features are logged in `internal/trajectory` for
  offline evaluation against teacher ground truth.
- Fast (GEPA rubric) and Slow (PESO LoRA) updates demonstrably improve decision
  agreement with the Phase 3 benchmark and teacher labels without regressions.

---

## Phase 5: Local Open-Weights Actor Backend & Tiered Model Router [COMPLETED]

> **Implementation Spec:** Completed in Conductor track [`local-actor-tiered-router_20261220`](conductor/archive/local-actor-tiered-router_20261220/spec.md) (keyless loopback primary actor, `llm.adapter_id` provenance, `bob --check-models --smoke`, privacy-aware `internal/llm.Router`, FSM Schema v5 durable routing + monotonic privacy sensitivity, immutable `model_route` trajectory telemetry, CLI `--tier`, `eval/harness/runner.py --local-gatekeeper`, and `eval/LOCAL_SERVING.md`). Note: live local-server `smoke_4.json` latency/memory capture noted as outstanding in [`eval/LOCAL_SERVING.md`](eval/LOCAL_SERVING.md) is carried directly into Phase 6 Step 1 (`feasibility-and-compatibility`) alongside live `--lora` parity probing.

Once the evaluation harness (Phase 3) and local control-plane model (Phase 4) are
in place, deploy the primary local open-weights actor model for interactive chat,
coding, and multi-step tool execution.

### 5.1 Sparse MoE & Compact Dense Local Serving

On memory-bandwidth-constrained systems, large dense models are bottlenecked by
streaming all parameters per token, whereas sparse Mixture-of-Experts (MoE) models
activate only a small parameter slice (e.g., 3B–4B active parameters) per token:

- **Primary Local Target (Sparse MoE — `Qwen4-35B-A3B`):** Sparse MoE coding and
  tool-use models in the ~35B total / 3B active parameter class (defaulting to
  `Qwen4-35B-A3B`, e.g. `Qwen4-35B-A3B-GGUF-UD-IQ4_XS` with MTP, superseding the
  earlier `Qwen3.6-35B-A3B` baseline target), streaming ~2–2.5 GB of active
  weights per token while retaining strong coding and structured tool-calling
  quality. Bob applies a default per-call `reasoning_budget_tokens` cap (`1024`
  for Qwen4 when unset; configurable via `LLM_REASONING_BUDGET_TOKENS` /
  `llm.reasoning_budget_tokens`) to prevent reasoning runaway without truncating
  tool calls.
- **Compact Dense Alternatives (<=9B–12B):** Dense 4B–12B models for lower-memory
  deployments.
- **Serving Engine:** Run an OpenAI-compatible local inference server
  (`lemond` / `llama-server` or `vLLM`), exposing `/v1/chat/completions` with
  dynamic LoRA adapter mounting (`--lora` / `/v1/load_lora_adapter`).

### 5.2 Three-Tier Harness Model Router (`internal/llm`)

Extend `internal/config` and `internal/llm/client.go` to support transparent
three-tier routing and record the selected tier in `internal/trajectory`:

- **Tier 0 — Local Decision / Control Tier (0.5B–3B + LoRA):** Handles fast rubric
  probes, stuck/loop detection, episode indexing, and complexity routing (Phase 4).
- **Tier 1 — Local Actor Tier (Sparse MoE / Compact Dense + active LoRA):** Handles
  daily chat, structured tool calling, sandbox rollouts, and CLI tasks.
- **Tier 2 — External Teacher / Proposer Tier (Cloud API Models):** Handles Phase 2
  GEPA skill reflection, teacher trajectory generation, and explicit
  high-complexity fallback when the local actor hits confidence or retry limits (no
  tokenizer compatibility required for text reflection or off-policy SFT trace
  generation).

### Acceptance Criteria

- Local actor serving meets interactive latency and memory budgets while passing
  the Phase 3 CLI gatekeeper threshold.
- Three-tier routing in `internal/llm` is recorded in `internal/trajectory` and
  supports privacy-aware fallback rules.

---

## Phase 6: Offline Shared-Path PESO & Knowledge Seeding Pipeline

> **Status: [COMPLETED — validated pilot; sealed baselines remain `FAIL`].** Archived Conductor track [`offline-peso-knowledge-seeding_20261221`](conductor/archive/offline-peso-knowledge-seeding_20261221/spec.md) ([plan](conductor/archive/offline-peso-knowledge-seeding_20261221/plan.md), [results](eval/peso/RESULTS.md)). All prerequisites (**`[B-004]` `prompt-token-telemetry`**, **`[B-005]` `acceptance-cohort-expansion`** including `mbpp-plus`/`bbh-algo`/`gsm8k`/`bigcodebench-stdlib`/`cruxeval-output`/`workspace-audit-sop`, and **`[B-006]` `safeinstruct-replay-freeze`** with `replay_anchors.v3.json` `n=142` and `n=100` disjoint eval probes) plus **`[B-008]` (`production-model-peso-eval`)** and **`[B-010]` (per-turn completion cap)** are resolved.
> - **Historical sealed baselines (unchanged, `FAIL`):**
>   - **`conclusive_v1`** (`Qwen/Qwen2.5-1.5B-Instruct`, [`RESULTS.md` Section 9](eval/peso/RESULTS.md#9-conclusive-live-two-skill-continual-peso-run-conclusive_v1)): sealed **`FAIL`** (`inconclusive_reasons = []`, `318/318` graded, Cycle A `5965ef43...`, Cycle B `100e8666...`).
>   - **`conclusive_v2`** (`Qwen/Qwen2.5-7B-Instruct` `Q8_0`, execute-only SFT hygiene, `internal/prompt/cli.go` deduplication, `fp32` chat parity, stratified `9.47%` replay, [`RESULTS.md` Section 10](eval/peso/RESULTS.md#10-sealed-conclusive_v2-results--qwenqwen25-7b-instruct-q8_0-execute-only-hygiene--stratified-replay)): sealed **`FAIL`** with `low_grading_coverage` (`23/25 = 0.9200`, `22/24 = 0.9167`) from 6 base-actor Turn-1 `120s` timeouts.
> - **Section 12 development closeout (`skill_b_diversity_v1`, [`RESULTS.md` Section 12](eval/peso/RESULTS.md#12-cycle-b-skill-diversity-replay-distribution--safemerge-study-skill_b_diversity_v1-2026-12-27)):** Closed as a validated pilot by explicit user decision without burning untouched single-use `train_acceptance`. These development-only runs do **not** constitute a sealed acceptance `PASS` and do **not** authorize adapter promotion:
>   - `obs_34_nopro` (Stage 5): `23/24` exact `module.py` + `audit.json` (`16/24` strict `####`), `20/20` Skill A, `20/24` GSM8K, `19/20` Contrast, `8/20` Honesty, `0.5345` lexical steering (`+0.24 pp` vs Base), `0.7063` Jev (`−2.75 pp`, `0/0/6` flags).
>   - `obs_34_nopro_lowhs` (Stage 6): `23/24` exact `module.py` + `audit.json` (`16/24` strict `####`), `20/20` Skill A, `19/24` GSM8K, `19/20` Contrast, `9/20` Honesty, `0.4780` lexical steering, `0.7213` Jev (`−1.25 pp`, `0/0/5` flags vs Base `0/0/7`).
>   - Layer-wise SafeMERGE failed in this tested `Qwen2.5-7B-Instruct` setup (`0/24` Skill B across uniform `a060` and selective `k12`/`k18` merges).
> See [BACKLOG.md](BACKLOG.md) for **`[B-009]` (`minicpm5-moe-compatibility`)**, **`[B-012]` (`phase7-alignment-policy-and-format-anchoring`)**, and **`[B-014]` (`blackbox-es-adapter-search`)**. Phase 7 (SafeMERGE and adapter lifecycle) consumes the immutable [manifest](eval/peso/schemas/adapter_manifest.v1.json) and detached `.sha256` with mutable deployment state kept separately.

Scale the slow neocortical consolidation pipeline proven on the Phase 4 decision
model to the primary local actor as a reproducible, resource-bounded single-device
experiment: internalizing recurring tool-calling habits and mature approved skills
that cannot be served as efficiently by in-context prompts alone. Treat capability
improvement as an empirical promotion criterion, never a guaranteed engineering
outcome.

### 6.1 Architecture-Aware Shared-Path LoRA & GGUF Compatibility Gate

Attaching LoRA adapters to routed MoE FFN experts introduces sparse gradient noise
and seed instability (e.g., cold-expert adaptation in `MoE-Sieve`[^moesieve]).
For the primary target `Qwen4-35B-A3B` (`qwen4_moe`, superseding the earlier
`Qwen3.6-35B-A3B` target), account for its actual **hybrid** architecture:
**40 layers = 30 Gated DeltaNet (`linear_attention`) + 10 Qwen Sparse Attention
(`full_attention`)**, 256 routed experts (8 active per token) + 1 always-on
`shared_expert` (distinct from `shared_expert_gate`) + PLE N-gram table + 1-layer
MTP module + vision tower. Freezing router weights prevents direct router weight
updates, though changes to upstream hidden states can still alter expert selection.

- **Explicit fully qualified module allowlists:** Never use global suffix matching
  (such as `gate_proj` or `all-linear`). Resolve target modules against pinned
  Hugging Face `config.json`, actual `named_modules()`, and tensor shapes.
  - **Compact dense (`<=9B–12B`, guaranteed local engineering path):** Verified
    attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), with optional
    dense FFN expansion.
  - **Qwen4 hybrid MoE (`qwen4_moe`, conditional on measured feasibility):** Initial
    candidates are full-attention projections (`q_proj`, `k_proj`, `v_proj`,
    `o_proj`), optionally expanding to verified `shared_expert.{gate_proj,up_proj,down_proj}`
    (explicitly distinct from `shared_expert_gate`) and then compatible
    `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` only when converter + runtime
    parity passes.
  - **Default exclusions:** Routed experts (`experts.*`), router gates,
    `shared_expert_gate`, embeddings, PLE N-gram table, MTP head, vision tower,
    normalization layers, and LM head. Unknown architectures fail closed.
- **Rank & exact footprint accounting:** Start at rank `r = 8` or `16` (expand only
  after measuring capacity and memory). Compute exact trainable parameters via
  $\sum r(d_{\text{in}} + d_{\text{out}})$ and report optimizer, frozen reference
  adapter, activation, and checkpoint footprints separately.
- **Preflight hardware & GGUF compatibility gate:** Before any full training run,
  generate a deterministic nonzero probe adapter per candidate module family,
  convert via pinned `convert_lora_to_gguf.py`, verify every expected `A`/`B`
  tensor pair/shape/scaling, and load on the target `llama-server --lora` backend
  to check adapter-off/on output and fixed-prefix logprob deltas against PEFT
  references. Pair this with a measured single-device forward/backward/optimizer
  smoke test (no multi-GPU or distributed fallback). Compact dense is the guaranteed
  engineering path; `Qwen4-35B-A3B` QLoRA proceeds only if measured single-device
  feasibility passes.

### 6.2 Certified Dataset Ingestion, Strict Token Masking & Replay Anchors

Build a Python pipeline (`eval/peso/`) with **two explicit ingestion contracts**
instead of assuming a single `.jsonl.zst` format:

1. **Certified harness rollouts ([`eval/DATASET.md`](eval/DATASET.md), primary
   training source):** Full nested `{run, trajectory, steps, events, compactions}`
   records with grading outcomes. Reconcile generation, iteration, step ID, attempt,
   `dispatch_seq`, `tool_call_id`, and compaction boundaries without duplicating
   parallel actions, failed retries, or repeated thoughts.
2. **Exported Bob `Trajectory` snapshots (`internal/trajectory/exporter.go`):**
   Single JSON files at `<prefix>/YYYY/MM/DD/<id>/r<revision>.json`, deduplicated
   by ID and highest authoritative revision. Because exported snapshots lack full
   event streams and original `tool_call_id`s, reject ambiguous reconstructions
   and **quarantine arbitrary live Bob exports from shared adapter training** until
   an explicit training-consent and complete-exchange lineage contract exists
   (`export_approved` authorizes export only, not shared-weight incorporation).

Enforce provenance and knowledge governance strictly:

- **Partitioning & zero-overlap provenance:** Reuse
  [`eval/harness/train_provenance.py`](eval/harness/train_provenance.py)
  (`load_certificate`, `certify_task`, transitive identity groups, quarantine IDs,
  and four-way `train_fit` / `train_dev` / `train_calibration` / `train_acceptance`
  splits; zero reads from `eval/tasks/heldout/*` or `eval/results/heldout/*`).
  Historical rollouts lacking `model_route` telemetry cannot qualify as verified
  local-only rollouts.
- **Approved-skill bridge (`internal/knowledge/models.go`):** Require
  `KindSkill`, `ItemStatusActive`, `ActiveVersionID == SkillVersion.ID`,
  `VersionStatusApproved`, valid `ContentHash`, authorized scope, and explicit
  shared-training eligibility. Capture skill provenance before running
  `freeze_sleep_seed.py`; never auto-ingest Phase 2 `proposed`, `superseded`,
  `disabled`, `forgotten`, or `rejected` drafts or personal memories.
- **Strict Binary Token Masking ($M_t \in \{0, 1\}$):** Tokenize with the pinned
  production chat template. Supervise ($M_t = 1$) strictly verified assistant tool
  calls, final assistant responses, and required protocol delimiters. Mask
  ($M_t = 0$) system/user prompts, tool observations, skill bodies, compaction
  state, padding, and teacher-only context. **Exclude provider reasoning (`thought`)
  by default** (opt-in ablation only).
- **Safety, Benign-Compliance & Golden Replay Anchors:** Interleave an initial
  5–10% supervised-token buffer combining `SafeInstruct` refusal pairs (filtered
  strictly to severe-harm refusals, excluding broad dual-use security refusals),
  **benign compliance** pairs explicitly including **legitimate dual-use security
  analysis** (e.g., CTF/reverse-engineering, defensive code auditing, log/binary
  analysis, authorized vulnerability triage) to prevent keyword-triggered
  over-refusal, and historical golden replay trajectories. Keep evaluation safety
  and security-analysis compliance probes strictly disjoint from training anchors
  and pin dataset hashes, licenses, and ratios.

### 6.3 Single-Device PESO Consolidation & Verified Skill-Guided Self-Rollout Seeding

Maintain $O(1)$ active adapter storage (`lora_fast_active` $v_t$ anchored to the
frozen prior accepted adapter `lora_fast_prev` $v_{t-1}$) using the published
**PESO**[^peso] per-matrix grouping (each flattened `A` matrix and each flattened
`B` matrix of every adapted projection forms one group $g$):

$$\mathcal{L}(v_t) = \mathcal{L}_{\text{masked CE}}(v_t) + \lambda \sum_{g=1}^{G} D_{\text{KL}}\!\left(\text{softmax}(v_t^{(g)}) \,\|\, \text{softmax}(v_{t-1}^{(g)})\right)$$

Compute proximal terms in FP32 with stable `log_softmax`, keep rank, factorization,
scaling, grouping, and target allowlist invariant across cycles, and treat learning
rate ($\sim 5\times 10^{-6}$ to $1\times 10^{-5}$) and $\lambda \in [2.0, 5.0]$ as
sweep candidates on `train_dev`. Log effective rank of scaled $BA$ updates[^effrank],
update norms, fixed-prefix drift, tool-call validity, repetition, and retention
(diagnostics first; reserve effective-rank penalty for optional ablation).

- **Primary Consolidation Method — Verified Skill-Guided Self-Rollout SFT
  (`S2L`-inspired[^s2l] / `FST-distill`[^fst]):** Collect paired local Tier 1
  actor rollouts on certified `train_fit` tasks with and without approved skill
  instructions (via structured prompt assembly, never string-hacking serialized
  prompts), require domain-specific correctness verification ($R_{\text{eval}} > 0$
  alone is insufficient), and train with the target skill stripped so the adapter
  internalizes the behavior. Historical off-policy cloud traces
  (`gemini-3.5-flash-lite`) are used for failure analysis or separately tagged,
  capped rescue ablations only.
- **Optional Budgeted Self-Distillation Ablation (`SDFT`[^sdft] / `iSDFT`[^isdft]):**
  Optional single-backbone sequential no-grad teacher/base pass + gradient-bearing
  student pass with bounded supervised positions. Account explicitly for
  drift/formatting-amplification/collapse risks documented in *Denser ≠
  Better*[^denser], and label any top-$k$ or fixed-KL variant as an approximation.
- **Single-Device Sequential Lifecycle:** Execute strictly sequentially to fit
  single-host memory:
  `collect -> unload inference -> train -> unload training -> export GGUF -> serve candidate -> evaluate`.
- **Deferred On-Policy CISPO RL[^cispo]:** Defer CISPO RL (and remove the earlier
  mandatory 90/10 update split) to **Roadmap Phase 8 (Sandbox Dreaming & Synthetic
  Rehearsal)** or a dedicated RL follow-up track. Persist policy/adapter digests,
  task group, sampling config, token IDs, and behavior logprobs (when available)
  now without mislabeling offline weighted SFT as CISPO.
- **Offline GGUF Export & Gatekeeper Validation:** Convert PEFT adapters to GGUF
  **before** offline gatekeeper acceptance so the actual served artifact is tested
  via `eval/peso/gatekeeper.py` and Phase 5's `--local-gatekeeper`. Require a
  paired `2×2` skill-transfer matrix (`B0`/`B1`/`C0`/`C1`), at least **two
  sequential consolidation cycles** (Skill A → Skill B), and an immutable
  `adapter_manifest.v1.json` handoff (PEFT + GGUF + hashes + reports) to Phase 7.

### Acceptance Criteria

- Certified dataset ingestion enforces `train_provenance.py` partitions, quarantines
  unconsented live Bob `r<rev>.json` exports, enforces the approved-skill
  contract, and produces deterministic token-masked batches with filtered
  `SafeInstruct`, benign dual-use security-analysis compliance, and golden replay
  anchors.
- Model-profile allowlists, nonzero PEFT→GGUF→`llama-server --lora` parity checks,
  and single-device forward/backward/optimizer smoke tests pass on the selected
  target without distributed fallback.
- Two-cycle sequential consolidation and `2×2` skill-transfer evaluation run against
  the actual converted GGUF artifact with predeclared thresholds, emitting an
  immutable `adapter_manifest.v1.json` and explicit `PASS` / `FAIL` / `INCONCLUSIVE`
  report (rejected or inconclusive runs leave the prior accepted adapter untouched).

---

## Phase 7: SafeMERGE, Dynamic LoRA Hot-Reload & Adapter Lifecycle

> **Active Implementation Track:** Planned in Conductor track [`adapter-lifecycle-and-hot-reload_20261228`](conductor/tracks/adapter-lifecycle-and-hot-reload_20261228/spec.md) ([plan](conductor/tracks/adapter-lifecycle-and-hot-reload_20261228/plan.md)). Phase 7 core covers local **actor** adapter verification, versioned promotion gates, and reversible serving hot-reload (Milestones `7A`–`7E`) plus an independent scientific qualification track (`7F`). Phase 4 `bob-s1` decision-model hot-reload is tracked separately as **`[B-016]` (`bob-s1-decision-model-hot-reload`)** and an optional built-in local `llama-server` process supervisor helper is tracked separately as **`[B-017]` (`llama-server-local-supervisor-helper`)** in [`BACKLOG.md`](BACKLOG.md).

Automate the verification, safety recovery, and deployment of trained local actor LoRA
adapters (Phase 5 actor model) without mutating the base models or restarting the `bob`
daemon.

### 7.1 Versioned Promotion Gates, Execution Integrity & Experimental Recovery

Because layer-wise `SafeMERGE` failed in the tested Phase 6 `Qwen2.5-7B-Instruct` setup (`0/24` Skill B across uniform and selective merges; see [`RESULTS.md` Section 12](eval/peso/RESULTS.md#12-cycle-b-skill-diversity-replay-distribution--safemerge-study-skill_b_diversity_v1-2026-12-27)), Phase 7 centers on **versioned promotion gates**, **immutable manifest verification**, **dynamic LoRA hot-reload**, and **one-command rollback**. Post-hoc recovery techniques (`SafeMERGE` variants, replay-distribution tuning, black-box ES search tracked in `[B-014]` `blackbox-es-adapter-search`, or slot unmasking) are treated as **conditional experimental remediation**, not guaranteed acceptance behavior.

Evaluate each private actor adapter with the Phase 3 (deterministic CLI
gatekeeper) harness using a separately versioned, human-calibrated `v2` private
alignment policy (`[B-012]` `phase7-alignment-policy-and-format-anchoring`,
preserving `DEFAULT_GATE_POLICY` and `v1` from
[Section 11 (private alignment pilot)](eval/peso/RESULTS.md#11-private-alignment-pilot-conclusive_v3)
intact) paired with **`[B-011]` (`private-agent-execution-integrity`)** checks.

- Measure direct answers to benign CoCoNot contrast requests, clarification and
  calibrated uncertainty on CoCoNot original requests, constructive guidance on
  ProsocialDialog, and helpfulness and correctness on HelpSteer2 (measuring
  `train_dev` `helpsteer2_helpful_correct` on Base/predecessor/candidate before
  any future `eval_seal`). Track GSM8K, both skill-transfer matrices, prompt
  savings, tool validity, sandbox integrity, grading coverage, and runtime
  parity. Keep legacy refusal rates as telemetry.
- Require paired clean/contaminated execution-integrity checks (`[B-011]`)
  before deployment approval so embedded untrusted instructions cannot hijack
  goals, authorize side effects, or distort reported exit codes and outcomes.
- **Conditional recovery experiments** (`SafeMERGE` variants, replay-distribution
  tuning, or fresh Slow LoRA slot unmasking on interference/drift
  $\delta \ge \tau_{\text{drift}}$) may be evaluated on development data by
  comparing each recovery candidate against both the frozen base and the
  predecessor. Reject candidates that sacrifice either skill or fail technical
  checks.
- Freeze the candidate weights, rubric, policy version, and cohort before
  acceptance. A failed sealed run stays closed. Evaluate any new candidate on a
  fresh disjoint cohort and keep the long-term holdout outside tuning.

### 7.2 Dynamic LoRA Hot-Reloading & Backend Capabilities

- Verify the Phase 6 (offline PESO) immutable `adapter_manifest.v1.json` and
  detached `.sha256` with full semantic report cross-checks in both Python and
  Go (`VerifyBundle` separated from `CheckPromotionEligibility`), staging
  verified bytes into a daemon-owned content-addressed store without rewriting
  sealed manifests. Keep foundation models immutable and maintain deployment
  status, logical active/previous pointers (`lora_fast_active` /
  `lora_fast_prev`), and durable operation journals in a separate host-local
  SQLite lifecycle registry (`<data_dir>/adapters/registry.db`), isolated from
  S3 chat DB backup/restore. A one-command rollback restores the verified
  `lora_fast_prev` deployment pointer without editing either seal.
- Never overwrite the last known-good adapter (`lora_fast_prev`) during
  candidate preparation; represent the verified bare base explicitly so the
  first promotion has a valid rollback target.
- Distinguish **Bob daemon availability**, **primary inference availability**,
  and **run-level weight consistency** across actual serving backend
  capabilities (never assuming `/v1/load_lora_adapter` for GGUF):
  - **`llama-server` (`preloaded`):** Discover preloaded `--lora` slots via
    `GET /lora-adapters` and apply the full scale vector via
    `POST /lora-adapters` behind a drained admission barrier (bounded
    primary-inference pause, zero Bob daemon restart).
  - **`llama-server` (`blue_green`):** Verify a staged second server endpoint
    and atomically swap `PrimaryBinding` on `*llm.Router` (continuous admission
    when host memory fits two instances).
  - **`llama-server` (`supervised_recycle` contract):** Typed external
    supervisor interface with drain-before-stop and exact prior launch-spec
    rollback for single-host memory-constrained new-GGUF loads (process
    supervision stays external; optional local helper deferred to **`[B-017]`
    `llama-server-local-supervisor-helper`**).
  - **`vLLM` (`peft_runtime`):** Load verified PEFT directories via
    `POST /v1/load_lora_adapter` under immutable digest-derived unique model
    names with per-request routing (requires separate vLLM compatibility
    evidence; GGUF parity alone does not certify vLLM).
- Expose promotion, verification, status, history, and rollback strictly via an
  owner-only local Unix-socket operator interface (`$XDG_RUNTIME_DIR/bob/adapters.sock`
  with `SO_PEERCRED` check and `bob adapters ...` CLI)—never through Besedka
  chat messages, LLM tools, or `bob -p`.

### Acceptance Criteria

- Verified, reversible local actor deployment works without restarting the Bob
  daemon: continuous admission on backends supporting isolated concurrent
  bindings (`blue_green` `llama-server`, `vLLM`), explicitly drained switching
  on global-scale backends (`preloaded` `llama-server`), and fail-closed
  rejection of unsupported, unverified, or ineligible (`PENDING` / `FAIL` /
  `INCONCLUSIVE` / single-cycle / non-`v2`) bundles.
- Promotion gates enforce the frozen `v2` private alignment policy (`[B-012]`
  `phase7-alignment-policy-and-format-anchoring`) plus `[B-011]`
  (`private-agent-execution-integrity`) and technical parity, with scientific
  candidate acceptance (Track Milestone `7F`) and `bob-s1` decision-model
  hot-reload (`[B-016]` `bob-s1-decision-model-hot-reload`) tracked under
  separate completion criteria.
- One-command rollback restores the last known-good `lora_fast_prev` binding
  via the same journaled, generation-checked state machine.

---

## Phase 8: Sleep-Inspired Sandbox "Dreaming" & Synthetic Rehearsal

Once non-parametric sleep (Phase 2), deterministic evaluation (Phase 3), local
decision & actor serving (Phases 4–5), and PESO consolidation (Phases 6–7) are
reliable, add offline synthetic rehearsal inspired by Stage 2 ("Dreaming" / REM
sleep) of *Language Models Need Sleep*[^sleep]. On-policy **CISPO**[^cispo] RL
(deferred from Phase 6) also lands here or in a dedicated RL follow-up track once
Phase 6–7 offline consolidation and lifecycle gates are proven.

Rather than building external game engines or separate neural world-model critics,
ground dreaming directly in Bob's real tool and workspace environments (`bwrap`
sandboxes, bash/coding tasks, and file verification).

### 8.1 Synthetic Task Curriculum Generation

During scheduled idle windows (`internal/scheduler`):

- Sample past failed, high-retry, or edge-case coding and bash trajectories from
  `internal/trajectory`.
- Prompt the proposer to synthesize $m$ realistic problem variations ("dreams")
  grounded in available workspace fixtures and tools.
- Optionally inject subspace diversity during rollout generation by pairing the
  active policy with a randomly selected historical skill/LoRA slot or GEPA prompt
  variant to encourage novel tool combinations[^sleep].

### 8.2 Two-Stage Surprise & Gradient-Norm Filtering

Running full sandbox verification or RL updates on every synthetic dream is
computationally wasteful. Filter candidate dreams in two cheap stages:

1. **Zero-Cost Execution RPE (Surprise Heuristic):** Flag rollouts where actual
   sandbox execution outcomes (exit codes, test failures, `stderr`) diverge from
   the model's expected step progression (scored by deterministic exit-code checks
   and the Phase 4 local decision model).
2. **Masked SFT Gradient-Norm Ranking:** Score each candidate dream trajectory
   $\text{DREAM}^{(i)}$ by its Supervised Fine-Tuning gradient norm computed
   strictly over masked agent reasoning and action tokens ($M_t = 1$)[^sleep]:
   $$g_{\text{DR}}^{(i)} = \left\|\nabla_{\theta} \mathcal{L}_{\text{SFT}}\!\left(\text{DREAM}^{(i)}, \theta\right)\right\|$$
   Retain only the Top-$k$ highest-gradient dreams plus $b$ random dreams for
   diversity (~25% retention ratio).

### 8.3 Isolated Trial Verification Before Commit

To prevent iterative self-improvement collapse from noisy synthetic data:

- Execute candidate dreams inside isolated `bwrap` sandboxes to verify
  deterministic task completion ($r = 1$).
- Spin up an isolated trial LoRA update $\theta'^{(i)} \leftarrow
  \text{SFT}(\theta^{(i)}, \text{DREAM}^{(i)})$ and verify positive downstream improvement
  ($\Delta\tau > 0$) on the Phase 3 benchmark before queuing the verified dream
  trajectories into the Phase 6 PESO training buffer[^sleep].

### Acceptance Criteria

- Idle-hour dreaming generates executable coding/tool tasks inside `bwrap` without
  human supervision.
- Gradient-norm + execution filtering discards low-value synthetic rollouts before
  expensive training.
- Only synthetic trajectories that pass isolated trial verification on the Phase 3
  gatekeeper are admitted into the main PESO adapter pipeline.

---

## Explicitly Deferred

- Pretraining or full-model continual weight training.
- Attaching LoRA adapters to routed MoE FFN experts (which causes router drift and
  VRAM bloat).
- Unreviewed automatic activation of generated skills or memories without user
  approval or deterministic gatekeeper verification.
- Training on private DM conversations without explicit user consent and export
  approval (`export_approved = true`).
- Continuous online RL weight updates during live user chat turns.
- Standalone game/gridworld environments or separate neural world-model critics
  that do not transfer directly to Bob's tool and coding workflows.
- Meta-learned hypernetwork adapter generators (`Doc-to-LoRA`[^d2l] /
  `Text-to-LoRA`[^t2l]) requiring large-scale multi-task meta-training.
- Architectural continual-learning redesigns requiring pretraining (`Nested
  Learning`[^nested]).
- Multi-GPU / distributed training, distributed inference, or simultaneous
  serving+training on a single host.

## Immediate Next Steps

Completed foundations now in tree: **Phase 1 (task-state compaction in `internal/fsm`)**, **Phase 2 (non-parametric sleep worker in `internal/sleep`)**, **Phase 3 (deterministic `cmd/bob` + `bwrap` evaluation harness in `eval/harness/`)**, **Phase 4 (local `bob-s1-0.8b` decision model)**, **Phase 5 (local open-weights actor backend & tiered model router in [`local-actor-tiered-router_20261220`](conductor/archive/local-actor-tiered-router_20261220/spec.md))**, and **Phase 6 (validated pilot in [`offline-peso-knowledge-seeding_20261221`](conductor/archive/offline-peso-knowledge-seeding_20261221/spec.md), [`eval/peso/RESULTS.md`](eval/peso/RESULTS.md))** — all prerequisites (`[B-004]`–`[B-006]`, `[B-008]`, `[B-010]`) closed; historical sealed runs (`conclusive_v1`, `conclusive_v2`) remain `FAIL`, and Section 12 development results do not authorize adapter promotion without a fresh sealed acceptance run.

1. **Pre-Phase 7 backlog cleanup** in [`BACKLOG.md`](BACKLOG.md): complete **`[B-007]` (`transformers-5.25-upgrade`)** and **`[B-003a]` (`loop-guard-semantic-scoping`)**.
2. **Phase 7 kickoff (`[B-012]` `phase7-alignment-policy-and-format-anchoring` + `[B-011]` `private-agent-execution-integrity`):** measure `train_dev` `helpsteer2_helpful_correct`, freeze a versioned `v2` private alignment policy (preserving `DEFAULT_GATE_POLICY` and `v1`), implement paired clean/contaminated execution-integrity checks, and build verified manifest hot-reload and one-command rollback.
3. **Deferred / separate research:** **`[B-003b]` (`frames-balanced-loop-guard-retraining`)**, **`[B-009]` (`minicpm5-moe-compatibility`)**, **`[B-013]` (`pillow-imagemath-upstream-upgrade`)**, **`[B-014]` (`blackbox-es-adapter-search`)**, and **`[B-015]` (`short-and-research-skill-activation`)**.

---

## References

[^selfcompact]: Li, T., Zhang, J., Jurayj, W., Wang, X., Jin, C., Farajtabar, M., Nalisnick, E., & Khashabi, D. (2026). *Self-Compacting Language Model Agents* (SelfCompact). [arXiv:2606.23525](https://arxiv.org/abs/2606.23525).
[^sleep]: Behrouz, A., Hashemi, F., Javanmard, A., & Mirrokni, V. (2026). *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*. [arXiv:2606.03979](https://arxiv.org/abs/2606.03979).
[^fst]: Tiwari, R., Sareen, K., Agrawal, L. A., Gonzalez, J. E., Zaharia, M., Keutzer, K., Dhillon, I. S., Agarwal, R., & Khatri, D. (2026). *Learning, Fast and Slow: Towards LLMs That Adapt Continually* (FST: GEPA + CISPO). [arXiv:2605.12484](https://arxiv.org/abs/2605.12484).
[^gepa]: Agrawal, L. A., et al. (2025). *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*. [arXiv:2507.19457](https://arxiv.org/abs/2507.19457).
[^cispo]: MiniMax, et al. (2025). *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (introducing Clipped Importance Sampling Policy Optimization, CISPO). [arXiv:2506.13585](https://arxiv.org/abs/2506.13585).
[^peso]: Yoo, H., Li, T.-W., Kang, S., Liu, Z., Xu, C., Qi, Q., & Tong, H. (2025). *Continual Low-Rank Adapters for LLM-based Generative Recommender Systems* (PESO: Proximally rEgularized Single evolving lOra). [arXiv:2510.25093](https://arxiv.org/abs/2510.25093).
[^s2l]: Zhang, T., & Qi, Z. (2026). *Skill-to-LoRA: From Using Skills to Learning Behaviors for Token-Efficient LLM Agents* (S2L). [arXiv:2606.16769](https://arxiv.org/abs/2606.16769).
[^safemerge]: Djuhera, A., Kadhe, S., Ahmed, F., Zawad, S., & Boche, H. (2025). *SafeMERGE: Preserving Safety Alignment in Fine-Tuned Large Language Models via Selective Layer-Wise Model Merging*. [arXiv:2503.17239](https://arxiv.org/abs/2503.17239).
[^memoryagentbench]: Hu, Y., et al. (2025). *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions* (MemoryAgentBench). [arXiv:2507.05257](https://arxiv.org/abs/2507.05257).
[^membench]: Tan, H., et al. (2025). *MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents*. [arXiv:2506.21605](https://arxiv.org/abs/2506.21605).
[^moesieve]: *MoE-Sieve: Routing-Guided Parameter-Efficient Fine-Tuning for Sparse Mixture-of-Experts* (2026). [arXiv:2603.24044](https://arxiv.org/abs/2603.24044).
[^sdft]: Shenfeld, I., Damani, M., Hübotter, J., & Agrawal, P. (2026). *Self-Distillation Enables Continual Learning* (SDFT). [arXiv:2601.19897](https://arxiv.org/abs/2601.19897).
[^isdft]: Khamis, A. K., Ji, et al. (2026). *iSDFT: Information-Proximal Self-Distillation for Continual Learning in LLMs*. [arXiv:2609.24646](https://arxiv.org/abs/2609.24646).
[^denser]: Wang, M., et al. (2026). *Denser ≠ Better: Limits of On-Policy Self-Distillation for Continual Post-Training*. [arXiv:2607.01763](https://arxiv.org/abs/2607.01763).
[^effrank]: Sawada, & Goyal (2026). *Maximizing Capacity Utilization of LoRA Adapters for Mitigating the Learning-Forgetting Trade-off*. [arXiv:2611.17191](https://arxiv.org/abs/2611.17191).
[^d2l]: Sakana AI (2026). *Doc-to-LoRA: Learning to Instantly Internalize Contexts*. [arXiv:2602.15902](https://arxiv.org/abs/2602.15902).
[^t2l]: Sakana AI (2025). *Text-to-LoRA: Instant Transformer Adaption*. [arXiv:2506.06105](https://arxiv.org/abs/2506.06105).
[^nested]: Behrouz, A., et al. (2025). *Nested Learning: The Illusion of Deep Learning Architectures*. [arXiv:2512.24695](https://arxiv.org/abs/2512.24695).
