# Conductor Project Index

## Overview
- **Project Name:** Self-Improving General Use AI Agent (Besedka Integration)
- **Phase 1 Goal:** Request/Response Bot for Besedka chat using Google Gemini API via OpenAI-compatible endpoints.
- **Long-Term Plan:** 13-phase continuous-learning harness (`Agent plan.md`).

## Core Artifacts
- **Product Guide:** [product.md](product.md)
- **Product Guidelines:** [product-guidelines.md](product-guidelines.md)
- **Tech Stack:** [tech-stack.md](tech-stack.md)
- **Code Style Guides:** [code_styleguides/go.md](code_styleguides/go.md)
- **Workflow:** [workflow.md](workflow.md)

## Completed Tracks
- **Phase 1: Simple Request/Response Agent & Besedka Gateway** (`phase-1-request-response-bot`) - [Plan](archive/phase-1-request-response-bot_20260818/plan.md) | [Spec](archive/phase-1-request-response-bot_20260818/spec.md)
- **Track: Simple Context Management** (`simple-context-management_20260818`) - [Plan](archive/simple-context-management_20260818/plan.md) | [Spec](archive/simple-context-management_20260818/spec.md)
- **Track: OpenAI API Refactor** (`openai-api-refactor_20260819`) - [Plan](archive/openai-api-refactor_20260819/plan.md) | [Spec](archive/openai-api-refactor_20260819/spec.md)
- **Track: Search tool (Tavily API support)** (`search-tool_20260823`) - [Plan](archive/search-tool_20260823/plan.md) | [Spec](archive/search-tool_20260823/spec.md)
- **Track: Web Page Fetch Tool Support (`web_fetch`)** (`web-fetch-tool_20260825`) - [Plan](archive/web-fetch-tool_20260825/plan.md) | [Spec](archive/web-fetch-tool_20260825/spec.md)
- **Track: Images & Attachments in Context** (`images-in-context_20260825`) - [Plan](archive/images-in-context_20260825/plan.md) | [Spec](archive/images-in-context_20260825/spec.md)
- **Track: SQLite Database Scaffolding & Single-Step Migration** (`sqlite-db_20260828`) - [Plan](archive/sqlite-db_20260828/plan.md) | [Spec](archive/sqlite-db_20260828/spec.md)
- **Track: Isolated Sandbox Execution Subsystem** (`sandbox-execution_20260906`) - [Plan](archive/sandbox-execution_20260906/plan.md) | [Spec](archive/sandbox-execution_20260906/spec.md)
- **Track: Restricted Docker Network Isolation** (`docker-restricted-net_20260911`) - [Plan](archive/docker-restricted-net_20260911/plan.md) | [Spec](archive/docker-restricted-net_20260911/spec.md)
- **Track: Attachment Tools for Isolated Sandbox Execution** (`attachment-tools_20260921`) - [Plan](archive/attachment-tools_20260921/plan.md) | [Spec](archive/attachment-tools_20260921/spec.md)
- **Track: CLI One-Shot Frontend (`bob -p`) with shared YAML config and opt-in sandbox** (`cli-oneshot-frontend_20261008`) - [Plan](archive/cli-oneshot-frontend_20261008/plan.md) | [Spec](archive/cli-oneshot-frontend_20261008/spec.md)
- **Track: Trajectory Logger (Phase 5)** (`trajectory-logger_20261014`) - [Plan](archive/trajectory-logger_20261014/plan.md) | [Spec](archive/trajectory-logger_20261014/spec.md)

---

- [x] **Track: sqvect Long-Term Memory & Isolated RAG**
*Link: [./tracks/sqvect_20260828/](./tracks/sqvect_20260828/)*

---

- [x] **Track: Local Embeddings & Vector Regeneration CLI**
*Link: [./tracks/local-embeddings_20260830/](./tracks/local-embeddings_20260830/)*

---

- [x] **Track: S3 Encrypted Database Backup & Restore**
*Link: [./tracks/db-backup_20260831/](./tracks/db-backup_20260831/)*

---

- [x] **Track: Durable FSM for Simple Tool Loops & Agentic Workflows**
*Link: [./tracks/durable-fsm_20260913/](./tracks/durable-fsm_20260913/)*

---

- [x] **Track: Task Scheduler & Permission-Guarded Execution**
*Link: [./tracks/task-scheduler_20260919/](./tracks/task-scheduler_20260919/)*

---

- [x] **Track: User-Validated Skills and Structured Memory**
*Link: [./tracks/user-validated-skills_20260925/](./tracks/user-validated-skills_20260925/)*

---

- [x] **Track: Besedka progress report: support user timezone/language context injection and rich progress report cards**
*Link: [./tracks/progress-report_20261001/](./tracks/progress-report_20261001/)*

---

- [x] **Track: Core Agent Engine Decoupling**
*Link: [./tracks/core-engine-decoupling_20261006/](./tracks/core-engine-decoupling_20261006/)*

---

- [x] **Track: Phase 1 — Context Assembly, Episodic Index, and Adaptive Task Compaction**
*Link: [./tracks/context-assembly-compaction_20261105/](./tracks/context-assembly-compaction_20261105/)*

---

- [~] **Track: Phase 4 — Unified 0.8B Multimodal Decision & Embedding Model (`bob-s1`, dev codename `Jev`)**
*Link: [./tracks/jev-multimodal-decision-embedder_20261114/](./tracks/jev-multimodal-decision-embedder_20261114/) (Steps 1–2 complete; Steps 3–5 shipped in `bob-s1-go-integration_20261119`; Step 6 `llama.cpp` fork deferred per `bob-s1-go-integration_20261119/spec.md`)*

---

- [x] **Track: Phase 4b — Comprehensive Multimodal Dataset, Zero-Shot Retention & Iterative Tuning Loop (`bob-s1-0.8b`, dev codename `Jev`)**
*Link: [./tracks/jev-multimodal-dataset-and-tuning_20261116/](./tracks/jev-multimodal-dataset-and-tuning_20261116/) | [Model Card & Paper](../eval/BOB_S1.md)*

---

- [x] **Track: Temporary `bob-s1` Python Inference Sidecar (OpenAI-Compatible)**
*Link: [./tracks/bob-s1-inference-sidecar_20261118/](./tracks/bob-s1-inference-sidecar_20261118/) (Multimodal `/v1/embeddings`, `bob-s1.decision.v1` over `/v1/chat/completions`, single-pass joint output, elastic `max_seq_len`)*

---

- [x] **Track: Bob Go Integration for `bob-s1` System-1 Inference Sidecar**
*Link: [./tracks/bob-s1-go-integration_20261119/](./tracks/bob-s1-go-integration_20261119/) (Go config, `SystemOneClient`, multimodal embeddings, 3-way compaction gate, hybrid loop guard, bilingual episodes, and held-out eval)*

---

- [x] **Track: Phase 4c — System-1 Control-Plane Hardening, Train-Only Calibration & Runtime Optimization (`bob-s1`)**
*Link: [./tracks/bob-s1-control-plane-hardening_20261121/](./tracks/bob-s1-control-plane-hardening_20261121/) (Train-only provenance & 4-fold partitioning, FSM/Stage-2 hardening, section-aware rendering, train-calibration policy, and sidecar prefix cache)*

---

- [x] **Track: Resilient `web_search` Fallback Chain (Tavily -> SearXNG -> Wikipedia)**
*Link: [./tracks/web-search-fallback_20261130/](./tracks/web-search-fallback_20261130/) (Quota/rate-limit cooldowns for Tavily 432/433/429, configurable SearXNG JSON, Wikipedia Action API fallback, and train-only FRAMES qualification)*

---

- [x] **Track: Roadmap Phase 2 (Non-Parametric "Sleep" — GEPA Skill Evolution & Memory Consolidation)**
*Link: [./tracks/non-parametric-sleep_20261202/](./tracks/non-parametric-sleep_20261202/) (Phase 2.1 trajectory consolidation tracking, Phase 2.2 GEPA reflective skill proposer, Phase 2.3 archival memory & CortexDB garbage collection, scheduled sleep worker, `/sleep` command & CLI triggers)*

---

- [x] **Track: Hardened S3 Backup Encryption at Rest (`BOBB` v2, Encrypted Manifest & Opaque Keys)**
*Link: [./tracks/s3-backup-encryption_20261217/](./tracks/s3-backup-encryption_20261217/) (Fixed 108-byte `BOBB` v2 envelope with `HKDF-SHA256` & full header/chunk/logical-name AAD, encrypted `manifest.bobb`, opaque `v2/<gen>/<obj>.bk` keys, `BACKUP_ENCRYPTION_KEY` + rotation keyring, conditional publication, and crash-safe staged recovery)*

---

- [~] **Track: Model Config Separation & External Decision Model API (`EMBEDDING_*`, `SYSTEM1_PROTOCOL=jev`)**
*Link: [./tracks/model-config-separation-and-decision-api_20261219/](./tracks/model-config-separation-and-decision-api_20261219/) (Independent `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` and YAML `embedding:` with cross-origin key isolation, zero-migration vector compatibility, and `SYSTEM1_PROTOCOL=jev` `POST /v1/systemone` adapter for Jev, Clef/Clef-Flash, and Kev)*
