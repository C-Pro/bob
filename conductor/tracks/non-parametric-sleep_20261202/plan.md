# Implementation Plan: Roadmap Phase 2 (Non-Parametric "Sleep" — GEPA Skill Evolution & Memory Consolidation)

Each step below is scoped to remain independently verifiable with green `go test -race` checks before moving to the next step. All numbered phase/step references carry inline mnemonics per repository rules.

---

## Step 1 (Trajectory consolidation schema, owner-scoped priority queries & stale-revision-safe marking)
**Targets:** `internal/trajectory/schema.go`, `internal/trajectory/models.go`, `internal/trajectory/store.go`, `internal/trajectory/store_test.go`

- [x] **Task: Implement concurrency-safe ordered SQLite migration in `internal/trajectory/schema.go`**
    - [x] Keep `SchemaSQL` free of the new consolidation index so legacy databases never fail before `ALTER TABLE` runs.
    - [x] In `EnsureSchema`: create base tables, inspect `PRAGMA table_info(agent_trajectories)` and **close rows before DDL**, add missing columns (`consolidated_revision`, `consolidation_status`, `consolidated_at`, `consolidation_attempts`, `consolidation_last_error`) with busy/duplicate-column safety, and create `idx_trajectories_consolidation` **after** all columns exist.
- [x] **Task: Add owner-scoped consolidation queries & stale-revision-safe CAS methods**
    - [x] Add `ConsolidationStatusPending` / `Consolidated` / `Skipped` / `Failed` constants, `ListUnconsolidatedOptions` (`FrontendID`, `ScopeID`, `ActorID`, `Limit`, `MaxAttempts`, `OnlyHighSignal`, `ExcludeIDs`), and `CountUnconsolidatedOptions`.
    - [x] Update `insertStagedTx` (preserving stale-generation vs unchanged-replay vs substantive-update distinction) and `UpdateFeedback` so `consolidation_status = 'pending'`, `consolidation_attempts = 0`, and `consolidation_last_error = ''` reset ONLY when `revision` actually advances.
    - [x] Implement `ListUnconsolidated(ctx, opts)` filtering by `(frontend_id, scope_id, actor_id)` in SQL **before** `ORDER BY`/`LIMIT`, using `consolidated_revision < revision AND consolidation_attempts < ? AND consolidation_status != 'failed'`, ranked across 5 disjoint tiers (Tier 1 negative feedback > Tier 2 failure / non-positive failed-tool outcome > Tier 3 positive recovery or >=4-tool workflow > Tier 4 clean 1–3-tool turns > Tier 5 trivial 0-tool turns).
    - [x] Implement `MarkConsolidated(ctx, id, processedRevision, status, consolidatedAt)` (advancing `consolidated_revision` monotonically while updating current-revision status/attempts/error only when `revision = processedRevision`), `RecordConsolidationFailure(ctx, id, attemptedRevision, errMsg, maxAttempts)` (guarded by `WHERE id = ? AND revision = ? AND consolidated_revision < ?`), and `CountUnconsolidated(ctx, opts)`.
- [x] **Task: Step 1 Verification**
    - [x] Add unit tests in `internal/trajectory/store_test.go` covering: legacy DB migration ordering, owner-scoped pre-LIMIT filtering (ensuring actor A cannot starve actor B), disjoint surprise priority tiers, idempotent `MarkConsolidated`, late completion/failure callbacks arriving after `/bad` bumped `revision`, and dead-letter capping via `RecordConsolidationFailure`.
    - [x] Run `go test -race ./internal/trajectory/...` and verify all tests pass.

---

## Step 2 (Knowledge TTL expiration, transactional skill staging helpers & cursor-based orphan cleanup)
**Targets:** `internal/knowledge/store.go`, `internal/knowledge/indexer.go`, `internal/agentstore/provider.go`, `internal/knowledge/store_test.go`, `internal/knowledge/indexer_test.go`

- [x] **Task: Implement atomic TTL expiration and transaction-aware staging helpers in `internal/knowledge/store.go`**
    - [x] Define `ExpiredMemory` (`ItemID`, `VersionID`, `ExpiresAt`) and implement `Store.ExpireMemories(ctx, nowUnix, limit)` (requiring `limit > 0`, default 100): mark expired approved `memory_versions` as `VersionStatusExpired`, update parent `knowledge_items` (`active_version_id = NULL`, `status = 'pending'` if proposed revisions remain else `'archived'`), and enqueue `version_id` into `pending_index_deletions`.
    - [x] Expose transaction-aware helpers for atomic sleep staging: `ProposeSkillTx(ctx, tx, item, version)`, `CountPendingVersionsTx(ctx, tx, chatID, userID, kind)`, and `ListActiveOrProposedSkillVersionsTx` (for exact composite deduplication inside the same transaction).
- [x] **Task: Implement cursor-paginated CortexDB `memory:global:dm_*` orphan sweep via deletion queue**
    - [x] Add a narrow SQL keyset-paginated enumerator in `internal/knowledge/indexer.go` querying `messages WHERE session_id IN ('memory:global:dm_memories', 'memory:global:dm_skills') AND id > ? ORDER BY id ASC LIMIT ?` (including expired records) and returning `(versionIDs, nextCursor, eof, err)`.
    - [x] Add `Indexer.EnqueueOrphanedIndexDeletions(ctx, afterID, limit)` checking `store.IsVersionActiveAndApproved` and calling `store.EnqueueIndexDeletion` (never bypassing `PurgePendingDeletion` / `DiscardStaleDeletionJob`).
    - [x] Expose serialized per-chat maintenance on `MemoryStoreProvider` (`MaintainKnowledgeChat`) running `EnqueueOrphanedIndexDeletions` + `ReconcilePending` inside a single `entry.reconcileGate` acquisition without recursive locking.
- [x] **Task: Step 2 Verification**
    - [x] Add unit tests in `internal/knowledge/store_test.go` and `internal/knowledge/indexer_test.go` verifying: TTL expiration archiving items without pending revisions, transitioning items with pending revisions to `'pending'` so `/memory approve` still succeeds, `ProposeSkillTx` + `CountPendingVersionsTx` rollback/commit atomicity, keyset cursor pagination + EOF wraparound on `memory:global:dm_*` buckets, and concurrent re-enable/approval protection via `DiscardStaleDeletionJob`.
    - [x] Run `go test -race ./internal/knowledge/... ./internal/agentstore/...` and verify all tests pass.

---

## Step 3 (Atomic cross-process episodic index pruning with immutable raw-chunk & watermark guarantee)
**Targets:** `internal/memory/episode.go`, `internal/memory/episode_test.go`

- [x] **Task: Implement atomic `Manager.PruneStaleEpisodes` in `internal/memory/episode.go`**
    - [x] Synchronize `PruneStaleEpisodes` with `IndexMessages` by acquiring `m.acquireChatLock(ctx, chatID, isDM)` once at `PruneStaleEpisodes` entry (preserving single lock acquisition in `IndexMessages`; `saveEpisode` does NOT re-acquire).
    - [x] Deduplicate `model_derived = 1` rows sharing identical `(chat_id, chat_type, thread_id, start_seq, end_seq)` (keeping the newest row) and prune `model_derived = 1` rows older than `RetentionDays` when `task_status != EpisodeStatusOngoing`.
    - [x] Inside one `BEGIN IMMEDIATE` SQLite transaction on `db.SQL()`, conditionally delete from `memory_episodes` (`WHERE id = ? AND model_derived = 1 AND task_status != 'ongoing' AND end_time = ?`) and, only when `RowsAffected() == 1`, delete the corresponding `episode:<id>` row from `messages` (`session_id = 'memory:global:episode'`) and clean up empty `sessions`—eliminating cross-process and crash races while preserving 100% of raw `chunk_*` records and `watermark`.
- [x] **Task: Step 3 Verification**
    - [x] Add unit tests in `internal/memory/episode_test.go` verifying duplicate episode deduplication across `thread_id`/`chat_type`, retention pruning (skipping `ongoing` and `model_derived = 0`), two-manager/two-connection cross-process race safety with `saveEpisode`, and strict immutability of `chunk_*` and `watermark`.
    - [x] Run `go test -race ./internal/memory/...` and verify all tests pass.

---

## Step 4 (Sleep configuration, origin-safe credential checks & validation)
**Targets:** `internal/config/config.go`, `internal/config/file.go`, `internal/config/config_test.go`, `internal/config/file_test.go`

- [ ] **Task: Add Sleep settings to `Config`, env loader, YAML schema, and template**
    - [ ] Add `SleepEnabled`, `SleepCron`, `SleepProposerModel`, `SleepProposerBaseURL`, `SleepProposerAPIKey`, `SleepProposerAllowUnauthenticated`, `SleepProposerAllowCrossOriginPrivate`, `SleepMaxTrajectoriesPerChat`, `SleepMaxProposerCallsPerPass`, `SleepMaxPendingProposalsPerChat`, `SleepEpisodeRetentionDays`, `SleepNotifyDM`, and `SleepChatTimeout` to `internal/config/config.go`.
    - [ ] Add pointer YAML fields (`*bool`, `*int`, `*string`, `*time.Duration`) under `sleep:` in `internal/config/file.go` (`fileConfig` and `WriteTemplate`) so explicit `false`/`0` overrides work cleanly.
    - [ ] Implement a shared `validateSleepConfig()` helper invoked by `Validate`, `ValidateBesedka`, and `ValidateCLI` (in `internal/config/file.go`): validate `SleepCron` via `scheduler.ParseCronSchedule`, require limits `>= 1` (and `SleepEpisodeRetentionDays >= 0`), positive `SleepChatTimeout`, valid URL for `SleepProposerBaseURL`, and cross-origin credential rules (never inheriting `OpenAIAPIKey` across distinct URL origins).
- [ ] **Task: Step 4 Verification**
    - [ ] Add unit tests in `internal/config/config_test.go` and `internal/config/file_test.go` covering defaults, explicit `false`/`0` YAML overrides, invalid cron/limits rejection, and cross-origin key isolation validation.
    - [ ] Run `go test -race ./internal/config/...` and verify all tests pass.

---

## Step 5 (Core `internal/sleep` engine — ledger, ownership-enforced leases, redaction, atomic staging & memory GC)
**Targets:** `internal/knowledge/store.go`, `internal/sleep/schema.go`, `internal/sleep/models.go`, `internal/sleep/redact.go`, `internal/sleep/proposer.go`, `internal/sleep/gepa.go`, `internal/sleep/maintenance.go`, `internal/sleep/engine.go`, `internal/sleep/*_test.go`

- [ ] **Task: Implement per-chat audit ledger, cursor state & inline lease-enforced mutations (`schema.go`, `models.go`)**
    - [ ] Create `EnsureSleepSchema` for `sleep_runs`, `sleep_proposals` (`UNIQUE(op_key)`, empty `item_id`/`version_id` for `'none'`), `sleep_proposal_sources` (`PRIMARY KEY (trajectory_id, revision)`), `sleep_claims`, and `sleep_state`, keeping `internal/sleep` independent of `agentstore` via narrow interfaces.
    - [ ] Implement lease acquisition, periodic renewal, inline `VerifyClaimTx` / conditional `WHERE EXISTS` ownership checks inside every mutation statement, and conditional release (`owner_id` check).
    - [ ] Implement read-only inspection helpers (`mode=ro`, checking `sqlite_master` / `PRAGMA table_info`) so `--dry-run` works safely on unmigrated legacy DBs with zero writes.
- [ ] **Task: Implement pre-truncation redaction, partial-batch recovery & single-transaction staging (`redact.go`, `proposer.go`, `gepa.go`)**
    - [ ] Implement best-effort secret redaction across ALL prompt inputs (`Thought`, `ActionArgs`, `Observation`, `FeedbackNote`, skill bodies) **before** head+tail 24 KiB truncation, plus sanitization/bounding of proposer errors and rationales.
    - [ ] Implement `Proposer` interface and `LLMProposer` enforcing origin-safe credentials and complete-prompt cross-origin privacy denial for `private`/`internal`/unknown privacy levels unless opted in.
    - [ ] Before grouping, recover any committed `sleep_proposal_sources` rows whose `(trajectory_id, revision)` is still unconsolidated and call `MarkConsolidated`.
    - [ ] Group remaining unconsolidated trajectories strictly per `(frontend_id, chat_id, actor_id)`; check deterministic input-work `op_key` in `sleep_proposals` before calling the proposer; load exact historical `SkillVersion` (`GetSkillVersion`) alongside current active version; mark Tiers 4–5 `'skipped'`; validate proposer JSON; and commit lease check + version-level cap + composite dedup + `ProposeSkillTx` (when actionable) + `sleep_proposals` + `sleep_proposal_sources` (for `'create_skill'`, `'revise_skill'`, and `'none'`) in **one SQLite transaction** (leaving cap-suppressed trajectories `'pending'`).
- [ ] **Task: Implement Phase 2.3 maintenance & strict Dry-Run / Townhall isolation (`maintenance.go`, `engine.go`)**
    - [ ] Wire `ExpireMemories`, cursor-persisted `MaintainKnowledgeChat` (orphan enqueue + `ReconcilePending`), `PruneStaleEpisodes`, and per-owner exact/near-duplicate active memory flagging.
    - [ ] Enforce Townhall vs DM isolation in `Engine.RunChat`: Townhall runs maintenance-only (`episodes`) and marks Townhall trajectories `'skipped'`; DM runs full Phase 2.1 + 2.2 + 2.3 strictly per owner; `--dry-run` opens read-only (`mode=ro`) with zero mutations.
- [ ] **Task: Step 5 Verification**
    - [ ] Write unit & SQLite/CortexDB integration tests covering: single-transaction staging + cap atomicity, `op_key` skip even after user approved/rejected prior proposal, partial-batch crash after marking 1 of 2 group trajectories (recovering via `sleep_proposal_sources`), `action == "none"` ledger recording & recovery, lease takeover + stale-owner callback rejection (`ErrLeaseLost`), historical vs current skill version context, pre-truncation redaction, cross-actor isolation, Townhall maintenance-only + trajectory skipping, cross-origin credential/privacy rejection (including `internal` and loaded skill bodies), cursor wraparound, and strict read-only `--dry-run` on unmigrated legacy DBs.
    - [ ] Run `go test -race ./internal/sleep/...` and verify all tests pass.

---

## Step 6 (Scheduled sleep worker, canonical discovery & lifecycle wiring)
**Targets:** `internal/sleep/worker.go`, `internal/sleep/worker_test.go`, `internal/agentstore/provider.go`, `internal/bootstrap/runtime.go`, `cmd/agent/main.go`

- [ ] **Task: Implement canonical chat discovery on `MemoryStoreProvider` (`internal/agentstore/provider.go`)**
    - [ ] Enumerate `townhall.db` and `dm_*.db` in `DATA_DIR` and resolve canonical `(frontend_id, chat_id, is_dm)` from DB metadata (never trusting lossy `SanitizeChatID` stems as authoritative IDs).
- [ ] **Task: Implement `sleep.Worker` with cron scheduling, lease claims & clean shutdown**
    - [ ] Parse `cfg.SleepCron` via `scheduler.ParseCronSchedule`, schedule next future tick without overdue catch-up bursts, use `sleep_claims` per chat, and use optional non-blocking `SessionLocker.TryAcquire(ctx, agent.NormalizeSessionKey(agentapi.SessionRef{FrontendID: frontendID, SessionID: chatID}), 0)` (releasing immediately) only as a courtesy skip when an interactive turn is active.
    - [ ] Wire `SleepWorker` in `bootstrap.Runtime` / `cmd/agent/main.go` (respecting `SleepEnabled` and excluding `frontend_id == "cli"` from Besedka DM notifications), stopping and joining `SleepWorker` before `Runtime.Close()` and before final shutdown S3 backup.
- [ ] **Task: Step 6 Verification**
    - [ ] Write `internal/sleep/worker_test.go` covering cron scheduling, clean `Stop()`, `sleep_claims` mutual exclusion, active-turn courtesy skip using `agent.NormalizeSessionKey(agentapi.SessionRef{...})`, and multi-chat isolation.
    - [ ] Run `go test -race ./internal/sleep/... ./internal/agentstore/... ./internal/bootstrap/...`.

---

## Step 7 (Manual `/sleep` Besedka command, `/skill show` provenance & CLI triggers + review)
**Targets:** `internal/commands/sleep.go`, `internal/commands/sleep_test.go`, `internal/commands/skill.go`, `internal/gateway/sleep_commands.go`, `internal/gateway/gateway.go`, `cmd/agent/main.go`, `cmd/bob/main.go`, `cmd/bob/main_test.go`

- [ ] **Task: Implement `/sleep` Besedka command and `/skill show` sleep provenance**
    - [ ] Create `internal/commands/sleep.go` (`SleepHandler`) supporting `/sleep status` and `/sleep run [--dry-run]`, strictly DM-only, owner-authorized, and scoped to `(frontend_id, chat_id, actor_id)`.
    - [ ] Update `commands.SkillHandler.handleShow` (via narrow optional provenance lookup) to display `sleep_proposals` source trajectory IDs and rationale when viewing a sleep-staged skill version.
    - [ ] Wire `handleSleepCommand` in `internal/gateway/sleep_commands.go` and `internal/gateway/gateway.go` using `VerifyDMOwner`.
- [ ] **Task: Add one-shot CLI sleep triggers & local CLI proposal review**
    - [ ] In `cmd/agent/main.go`, branch `-sleep`, `-sleep-dry-run`, `-sleep-chat`, and opt-in `-sleep-prune-graph` *before* `ValidateBesedka`, S3 recovery, GEOIP, and gateway startup (mirroring `-backup` / `-regenerate-vectors`).
    - [ ] In `cmd/bob/main.go`, branch `--sleep [--dry-run]` and local proposal review (`--skill list|show|approve|reject <id>`, `--memory list|show|approve|reject <id>`) *before* `-p` enforcement and `ValidateCLI`, enforcing mutual exclusion with `-p`/`--mount`/`--sandbox`/`--net`/`--image` and operating on `dm_cli.db` (`chatID="cli"`, `actorID="local"`).
- [ ] **Task: Step 7 Verification**
    - [ ] Add tests in `internal/commands/sleep_test.go`, `internal/commands/skill_test.go`, `internal/gateway/`, and `cmd/bob/main_test.go` verifying DM-only enforcement, owner authorization, `/sleep status`, `/sleep run --dry-run`, `/skill show` provenance, and `bob --sleep` + `bob --skill approve`.
    - [ ] Run `go test -race ./internal/commands/... ./internal/gateway/... ./cmd/...`.

---

## Step 8 (End-to-end integration tests, docs sync & `make check` gate)
**Targets:** `internal/sleep/integration_test.go`, `ROADMAP.md`, `conductor/index.md`

- [ ] **Task: Add cross-package Phase 2 lifecycle integration test**
    - [ ] Verify end-to-end flow on real SQLite + CortexDB: record trajectory with tool failure -> `/bad` feedback bumps `revision` -> `sleep` stages skill patch -> `/skill show` shows sleep provenance -> `/skill approve` activates revision -> second `sleep` pass is a no-op -> TTL memory expires and is purged from `memory:global:dm_memories` (while pending proposals stay reviewable) -> raw `chunk_*` and `watermark` rows remain intact.
- [ ] **Task: Update roadmap and track status upon completion**
    - [ ] Mark `Roadmap Phase 2 (Non-Parametric "Sleep" — GEPA Skill Evolution & Memory Consolidation)` as `[DONE]` in `ROADMAP.md` and `[x]` in `conductor/index.md`, updating `metadata.json` status to `"completed"`.
- [ ] **Task: Full Repository Quality Gate**
    - [ ] Run `make check` (`lint-go`, `test-go` with `-race`, `semgrep`, `osv-scanner`) and confirm 0 errors across the entire repository.
