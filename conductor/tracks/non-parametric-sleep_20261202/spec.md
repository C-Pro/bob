# Specification: Roadmap Phase 2 (Non-Parametric "Sleep" — GEPA Skill Evolution & Memory Consolidation)

## 1. Objective & Scope

Close the Fast-Slow Training (FST) "Fast Loop" and the non-parametric consolidation stage of *Language Models Need Sleep* in pure Go at zero GPU cost, bridging Bob's existing [`internal/trajectory`](../../../internal/trajectory), [`internal/knowledge`](../../../internal/knowledge), [`internal/memory`](../../../internal/memory), [`internal/agentstore`](../../../internal/agentstore), and [`internal/scheduler`](../../../internal/scheduler) subsystems before any weight/LoRA updates (deferred to [Roadmap Phase 6 (Offline Shared-Path PESO & Knowledge Seeding Pipeline)](../../../ROADMAP.md#phase-6-offline-shared-path-peso--knowledge-seeding-pipeline)).

### In-Scope Deliverables
1. **Phase 2.1 (Trajectory Consolidation Tracking):** Extend [`internal/trajectory`](../../../internal/trajectory) with idempotent consolidation state (`consolidated_revision`, `consolidation_status`, `consolidated_at`, `consolidation_attempts`, `consolidation_last_error`), owner-scoped surprise/failure priority queries, monotonic-watermark CAS completion marking, and revision-scoped dead-letter tracking.
2. **Phase 2.2 (Reflective Skill Proposal Generator):** Introduce `internal/sleep` to group high-signal unconsolidated trajectories per `(frontend_id, chat_id, actor_id)`, sanitize and budget execution traces (`Thought`, `Action`, `ActionArgs`, `Observation`, `ExitCode`, `FeedbackNote`), invoke a configurable proposer LLM (`*llm.Client` with optional dedicated teacher model/endpoint under explicit privacy & credential-origin guards), and atomically stage candidate skill patches or new draft skills in [`internal/knowledge`](../../../internal/knowledge) as `proposed` revisions.
   *(Scope note: Phase 2 implements single-pass reflective proposal generation staged for human approval rather than a full automated multi-candidate GEPA Pareto evaluation/selection loop.)*
3. **Phase 2.3 (Archival Memory & Knowledge Garbage Collection):** Run bounded per-chat maintenance across [`internal/knowledge`](../../../internal/knowledge), [`internal/memory`](../../../internal/memory), and CortexDB to expire TTL memories (preserving reviewability when pending proposals exist), cursor-sweep orphaned vector/FTS index entries through the existing durable deletion queue, durably prune duplicate/expired model-derived episodes, and flag exact/near-duplicate active memories.
4. **Scheduling, Audit Ledger & Triggers:** Add a lifecycle-managed background `sleep.Worker` (driven by cron parsing via `scheduler.ParseCronSchedule`), per-chat audit, cursor, and ownership-enforced lease tables (`sleep_runs`, `sleep_proposals`, `sleep_claims`, `sleep_state`), DM-only `/sleep` slash command, enhanced `/skill show` provenance display, and one-shot CLI triggers + local proposal review in `cmd/agent` and `cmd/bob`.

### Explicit Non-Goals & Deferred Follow-Ups
- **No parametric weight updates:** LoRA/PESO updates belong to Roadmap Phase 6.
- **No auto-approval / auto-activation:** Proposed skills and memories remain `proposed` until the affected user explicitly approves them (`/skill approve` / `/memory approve` or `bob --skill ...`).
- **No raw history mutation:** Raw chat chunks (`chunk_*` in CortexDB `messages`), `watermark` checkpoints, and immutable `agent_trajectory_events` are never deleted or mutated.
- **No cross-chat or cross-user leakage:** DM chats, `dm_cli.db`, and Townhall remain strictly isolated.
- **Explicitly Deferred from Core Phase 2 (Follow-Up Candidates):**
  - Arbitrary proposer-supplied `bwrap` command verification (narrow sandbox fixture design and non-colliding verifier ownership needed first).
  - LLM-assisted contradiction inference across active memories (add after core reflective staging and durability invariants are verified).
  - Scheduled CortexDB graph maintenance (`PruneJunkEntities` scans all untyped entity rows before applying `Limit` and deletes nodes/edges in separate statements; `ReindexMemoryGraph` repeats the newest-first prefix without cursor pagination; `DeleteMemory` leaves `memory:<id>` nodes in `graph_nodes`). Keep graph maintenance opt-in/explicit (`cmd/agent -sleep-prune-graph`) rather than running unbounded scans on every nightly tick.

---

## 2. Architectural Boundaries, Identity & Privacy Isolation

Bob isolates state into per-chat SQLite databases managed by [`internal/agentstore/provider.go`](../../../internal/agentstore/provider.go):
- **Townhall (`townhall.db`):** Public group chat (`chatID == "townhall"`, `isDM == false`). [`internal/knowledge`](../../../internal/knowledge) rejects `townhall` (`GetKnowledgeStore` / `GetKnowledgeIndexer` are DM-only).
- **Direct Messages (`dm_<sanitized>.db`):** Private 1-on-1 user chats (`isDM == true`).
- **Standalone CLI (`dm_cli.db`):** Local one-shot CLI sessions (`bob -p`, `frontendID == "cli"`, `chatID == "cli"`, `isDM == true`, `actorID == "local"`).

### Canonical Identity & Lossy Filename Protection
`memory.SanitizeChatID` is lossy (e.g., `a/b` and `a_b` both map to `dm_a_b.db`). Target discovery MUST NOT treat a filename stem as authoritative `chat_id` for knowledge scoping or notifications:
- Resolve canonical `(frontend_id, chat_id, is_dm)` from persisted metadata inside the DB (`agent_trajectories`, `knowledge_items`, `memory_episodes`) or known open store entries; if a DB is empty or ambiguous, treat it strictly as maintenance-only without sending DM notifications.
- Explicitly distinguish `dm_cli.db` (`frontend_id == "cli"` or `chat_id == "cli"`) from Besedka gateway chats so scheduled daemon passes never attempt to send Besedka DM notifications to `"cli"`.

### Per-Chat Sleep Scope Rules
- **DM Chats (including `dm_cli.db`):** Execute Phase 2.1 (Trajectory Consolidation Tracking) + Phase 2.2 (Reflective Skill Proposal Generation) + Phase 2.3 (Archival Memory & Knowledge GC).
  - All trajectory queries, grouping, memory duplicate scans, `sleep_runs`/`sleep_proposals` queries, and `ProposeSkill` calls MUST partition strictly by `(frontend_id, chat_id, actor_id)` (`user_id` in `knowledge`).
  - `knowledge.Store.ListItems` filters by `(chat_id, kind, status)` only; sleep MUST additionally filter returned items by `item.UserID == actorID` before forming proposer inputs or deduplicating.
- **Townhall (`townhall.db`):** Has no `knowledge.Store`. Townhall sleep passes MUST skip Phase 2.2 (skill proposals) and structured memory GC, run only Phase 2.3 archival episodic index pruning, and mark Townhall unconsolidated trajectories `consolidation_status = 'skipped'` at their current `revision` so they are not re-scanned on every pass.

### External Proposer Endpoint & Privacy Boundary
- **Credential Origin Isolation:** If `SleepProposerBaseURL` is configured with a different origin (`scheme + host + port`) than `OpenAIBaseURL`, the proposer client MUST NOT inherit `OpenAIAPIKey` (preventing primary API key exfiltration to another endpoint). Require an explicit `SleepProposerAPIKey` or explicit `SleepProposerAllowUnauthenticated: true` for unauthenticated local endpoints (e.g. `127.0.0.1` `llama-server`).
- **Complete-Prompt External-Disclosure Policy:** `trajectory.Trajectory.PrivacyLevel` supports `"private"`, `"internal"`, and `"public"`. Sending ANY prompt payload whose trajectories OR loaded skill/memory context include `"private"`, `"internal"`, or unknown/empty privacy levels (including all DM knowledge/trajectories) to a *different* external proposer origin than the primary actor endpoint is **denied by default**, unless `SleepProposerAllowCrossOriginPrivate` is explicitly enabled. Same-origin proposer models (on the already-authorized primary endpoint) remain permitted.

---

## 3. Phase 2.1 (Trajectory Consolidation Tracking in `internal/trajectory`)

*(Terminology note: `ROADMAP.md` §2.1–2.2 refers to `trajectories`, `/feedback`, and `RevisesVersionID`; actual codebase symbols are `agent_trajectories`, `/good`/`/bad`/`/rate` in [`internal/commands/feedback.go`](../../../internal/commands/feedback.go), and `SkillVersion.ItemID` in [`internal/knowledge/models.go`](../../../internal/knowledge/models.go).)*

### 3.1 Idempotent & Concurrency-Safe SQLite Migration (`internal/trajectory/schema.go`)
`EnsureSchema` currently executes `SchemaSQL` directly. Adding an index on new columns inside `SchemaSQL` would fail on legacy DBs before `ALTER TABLE` runs. Therefore `EnsureSchema` MUST execute in strict order:
1. Create base tables (keeping `SchemaSQL` free of the new consolidation index).
2. Inspect `PRAGMA table_info(agent_trajectories)`, collect existing column names, and **close `rows` before running any DDL**.
3. Run `ALTER TABLE agent_trajectories ADD COLUMN ...` for missing columns inside a retry-on-`SQLITE_BUSY`/idempotent guard (handling concurrent duplicate-column races safely):
   - `consolidated_revision INTEGER NOT NULL DEFAULT 0`
   - `consolidation_status TEXT NOT NULL DEFAULT 'pending'` (`'pending'`, `'consolidated'`, `'skipped'`, `'failed'`)
   - `consolidated_at DATETIME`
   - `consolidation_attempts INTEGER NOT NULL DEFAULT 0`
   - `consolidation_last_error TEXT NOT NULL DEFAULT ''`
4. Create `CREATE INDEX IF NOT EXISTS idx_trajectories_consolidation ON agent_trajectories (consolidation_status, completed_at DESC);` **only after** step 3 confirms all columns exist.

### 3.2 Revision-Aware Eligibility & Dead-Letter Guard
Mirror `exported_revision < revision` in [`internal/trajectory/store.go`](../../../internal/trajectory/store.go) without breaking dead-lettering:
- **Eligibility Predicate:**
  ```sql
  consolidated_revision < revision
  AND consolidation_attempts < ?
  AND consolidation_status != 'failed'
  ```
- **Advancing Revision Reset:**
  - In `insertStagedTx` (preserving stale-generation no-op, unchanged-replay no-op, and substantive `revision++` update): ONLY reset `consolidation_status = 'pending'`, `consolidation_attempts = 0`, `consolidation_last_error = ''` when `revision` actually advances.
  - In `UpdateFeedback`: when `/bad` or `/rate` increments `revision`, reset `consolidation_status = 'pending'`, `consolidation_attempts = 0`, `consolidation_last_error = ''` so user feedback cleanly re-queues the trajectory with a fresh retry budget.

### 3.3 Owner-Scoped Priority Querying & Stale-Revision-Safe CAS Store API (`internal/trajectory/store.go`)
Add `ConsolidationStatus` constants, `ListUnconsolidatedOptions` (`FrontendID`, `ScopeID`, `ActorID`, `Limit`, `MaxAttempts`, `OnlyHighSignal`, `ExcludeIDs`), `CountUnconsolidatedOptions` (`FrontendID`, `ScopeID`, `ActorID`, `MaxAttempts`), and methods on `SQLiteStore` / `Store`:
- **SQL Pre-Limit Identity Scoping:** When `FrontendID`, `ScopeID`, or `ActorID` are set in `ListUnconsolidatedOptions` or `CountUnconsolidatedOptions`, apply them in the SQL `WHERE` clause **before** `ORDER BY` and `LIMIT` (preventing one actor's backlog from starving another actor or polluting `/sleep status`). Leave empty for explicit all-actors chat enumeration.
- **Disjoint Priority Ranking (`ListUnconsolidated`):**
  Rank eligible trajectories deterministically across disjoint tiers (then `completed_at DESC`):
  1. **Tier 1 (Explicit Negative User Feedback):** `HasUserFeedback && UserFeedback < 0`, or non-empty `FeedbackNote` with `UserFeedback <= 0`.
  2. **Tier 2 (Execution Failure / Non-Positive Failed-Tool Outcome):** Not Tier 1, AND (`r_eval < 0` OR `FSMFailed` OR `BudgetExhausted` OR (`FailedToolCalls > 0` AND `r_eval <= 0`)).
  3. **Tier 3 (Positive Recovery / Multi-Step Procedural Workflow):** Not Tiers 1–2, AND ((`r_eval > 0` AND `FailedToolCalls > 0`) OR `TotalToolCalls >= 4`).
  4. **Tier 4 (Clean 1–3-Tool Turns):** Not Tiers 1–3, `TotalToolCalls >= 1 && TotalToolCalls <= 3` (`r_eval >= 0`, no negative feedback). Marked `'skipped'` unless requested for inspection; does not trigger LLM reflection.
  5. **Tier 5 (Trivial Zero-Tool Turns):** `TotalToolCalls == 0`, `r_eval >= 0`, no negative feedback. Marked `'skipped'` without calling the proposer LLM.
- **Stale-Revision-Safe Completion (`MarkConsolidated(ctx, id, processedRevision, status, consolidatedAt)`):**
  Follow `MarkExported` semantics so a late callback for `processedRevision = N` never corrupts retry/status metadata of `revision = N+1`:
  ```sql
  UPDATE agent_trajectories
  SET consolidated_revision = ?,
      consolidated_at = ?,
      consolidation_status = CASE WHEN revision = ? THEN ? ELSE consolidation_status END,
      consolidation_attempts = CASE WHEN revision = ? THEN 0 ELSE consolidation_attempts END,
      consolidation_last_error = CASE WHEN revision = ? THEN '' ELSE consolidation_last_error END
  WHERE id = ? AND consolidated_revision < ? AND revision >= ?
  ```
  *(Validate `status` in `{'consolidated', 'skipped'}`; idempotent when `consolidated_revision >= processedRevision`.)*
- **Stale-Revision-Safe Failure (`RecordConsolidationFailure(ctx, id, attemptedRevision, errMsg, maxAttempts)`):**
  Guard strictly on the attempted revision and unconsolidated watermark:
  ```sql
  UPDATE agent_trajectories
  SET consolidation_attempts = consolidation_attempts + 1,
      consolidation_last_error = ?,
      consolidation_status = CASE
          WHEN consolidation_attempts + 1 >= ? THEN 'failed'
          ELSE 'pending'
      END
  WHERE id = ? AND revision = ? AND consolidated_revision < ?
  ```
  Truncate `errMsg` (redacted, max 512 bytes). If `revision` already moved to `N+1`, this late failure is a safe no-op.
- **`CountUnconsolidated(ctx, opts CountUnconsolidatedOptions)`:** Counts eligible rows matching the scoped filter.

### 3.4 Retention Note (`PruneExported`)
`PruneExported` in `internal/trajectory/store.go` only deletes *exported* rows and runs only when the S3 trajectory exporter is enabled in `cmd/agent/main.go`. It remains non-blocking with respect to consolidation.

---

## 4. Phase 2.2 (Reflective Skill Proposal Generator in `internal/sleep`)

### 4.1 Per-Chat Audit, State & Ownership-Enforced Lease Tables (`internal/sleep/schema.go`)
Initialize `sleep_runs`, `sleep_proposals`, `sleep_claims`, and `sleep_state` lazily inside `internal/sleep` (no `agentstore <-> sleep` import cycle):
- `sleep_runs`:
  - `id TEXT PRIMARY KEY` (`sleep_<uuid>`)
  - `frontend_id TEXT NOT NULL`, `chat_id TEXT NOT NULL`, `actor_id TEXT NOT NULL DEFAULT ''`
  - `trigger TEXT NOT NULL` (`'scheduled'`, `'command'`, `'cli'`)
  - `dry_run INTEGER NOT NULL DEFAULT 0`
  - `started_at INTEGER NOT NULL`, `finished_at INTEGER`
  - `status TEXT NOT NULL` (`'running'`, `'completed'`, `'partial'`, `'failed'`)
  - Counters: `trajectories_scanned`, `trajectories_consolidated`, `trajectories_skipped`, `skills_proposed`, `skill_revisions_proposed`, `memories_expired`, `duplicates_flagged`, `episodes_pruned`
  - `summary_json TEXT NOT NULL DEFAULT '{}'`, `error TEXT NOT NULL DEFAULT ''`
- `sleep_proposals`:
  - `id TEXT PRIMARY KEY`
  - `op_key TEXT NOT NULL UNIQUE` (SHA-256 over the **input work identity**: `(frontend_id, chat_id, actor_id, base_skill_item_id, sorted source (trajectory_id, revision) pairs)` — deterministic BEFORE calling the proposer LLM)
  - `sleep_run_id TEXT NOT NULL REFERENCES sleep_runs(id) ON DELETE CASCADE`
  - `frontend_id TEXT NOT NULL`, `chat_id TEXT NOT NULL`, `actor_id TEXT NOT NULL`
  - `kind TEXT NOT NULL` (`'skill'`)
  - `item_id TEXT NOT NULL DEFAULT ''`, `version_id TEXT NOT NULL DEFAULT ''` (both `''` when `action = 'none'`)
  - `base_version_id TEXT NOT NULL DEFAULT ''`
  - `action TEXT NOT NULL` (`'create_skill'` | `'revise_skill'` | `'none'`)
  - `source_trajectories_json TEXT NOT NULL` (array of `{"id": "...", "revision": N}`)
  - `composite_hash TEXT NOT NULL DEFAULT ''`, `rationale TEXT NOT NULL`
  - `created_at INTEGER NOT NULL`
- `sleep_proposal_sources`:
  - `proposal_id TEXT NOT NULL REFERENCES sleep_proposals(id) ON DELETE CASCADE`
  - `trajectory_id TEXT NOT NULL`, `revision INTEGER NOT NULL`
  - `PRIMARY KEY (trajectory_id, revision)` (normalized join table guaranteeing every committed proposal—whether `'create_skill'`, `'revise_skill'`, or `'none'`—covers its exact `(trajectory_id, revision)` pairs so partial-batch crashes recover deterministically before re-grouping)
- `sleep_claims`:
  - `chat_key TEXT PRIMARY KEY`, `owner_id TEXT NOT NULL`, `expires_at INTEGER NOT NULL`
- `sleep_state`:
  - `key TEXT PRIMARY KEY`, `value TEXT NOT NULL`, `updated_at INTEGER NOT NULL` (stores persistent bounded maintenance cursors such as `orphan_sweep_cursor:<chat_key>`).

### 4.2 Lease Ownership Enforcement
To prevent a paused worker from writing after another worker takes over an expired lease:
- Acquire `sleep_claims` with a unique `owner_id` (`sleep_<uuid>`) and TTL (e.g. `max(SleepChatTimeout, 5m)`).
- Renew the lease before starting each group/proposer call when remaining TTL `< 50%`, aborting immediately with `ErrLeaseLost` if `UPDATE sleep_claims SET expires_at = ? WHERE chat_key = ? AND owner_id = ? AND expires_at > ?` affects 0 rows.
- Enforce lease ownership **inside the exact same SQLite transaction or conditional SQL statement** as every sleep mutation (`VerifyClaimTx(ctx, tx, chatKey, ownerID, nowUnix)` inside staging/run updates, and `WHERE EXISTS (SELECT 1 FROM sleep_claims WHERE chat_key = ? AND owner_id = ? AND expires_at > ?)` on conditional `MarkConsolidated` / `CompleteRun`), never via a standalone pre-check followed by a separate write. Release conditionally (`DELETE FROM sleep_claims WHERE chat_key = ? AND owner_id = ?`).

### 4.3 Atomic Single-Transaction Staging, Cap Enforcement & Partial-Batch Recovery
To eliminate crash gaps between `knowledge.Store.ProposeSkill` and `sleep_proposals`, handle partial group-marking crashes, AND make `SleepMaxPendingProposalsPerChat` atomic against concurrent interactive proposals:
1. Add transaction-aware helpers on `knowledge.Store` (`internal/knowledge/store.go`):
   - `ProposeSkillTx(ctx, tx, item, version)`
   - `CountPendingVersionsTx(ctx, tx, chatID, userID, kind)` (counting `skill_versions` where `status = 'proposed' AND chat_id = ? AND user_id = ?`)
   - `HasMatchingCompositeSkillTx(ctx, tx, chatID, userID, normalizedCompositeHash)` (comparing exact normalized composite hash of `(name, description, sorted triggers, sorted tags, trimmed instructions_markdown)` against existing `proposed` and `approved` skill versions in that `(chat_id, user_id)` scope).
2. **Pre-Grouping Recovery of Partial-Batch Crashes:** At the start of Phase 2.2 (before querying/grouping unconsolidated trajectories), query `sleep_proposal_sources s JOIN agent_trajectories t ON t.id = s.trajectory_id WHERE t.consolidated_revision < s.revision` and finish `MarkConsolidated` (lease-guarded) on any trajectory revisions already covered by a committed `sleep_proposals` row—even if an earlier crash left some group members marked and others unmarked, or if the user already approved/rejected the staged proposal.
3. Before calling the proposer LLM on a newly formed group, compute the deterministic `op_key` from `(frontend_id, chat_id, actor_id, base_skill_item_id, sorted source (trajectory_id, revision) pairs)`. Look up `op_key` in `sleep_proposals`: if present, advance `MarkConsolidated` without re-invoking the proposer.
4. Commit proposal outcome **inside one SQLite transaction** (with whole-transaction retry on `SQLITE_BUSY`):
   - Verify `sleep_claims` ownership (`VerifyClaimTx`).
   - If the proposer returns `action == "none"`: insert `sleep_proposals` (`action = 'none'`, `item_id = ''`, `version_id = ''`, `composite_hash = ''`) + `sleep_proposal_sources` in one transaction, then `MarkConsolidated`.
   - If the proposer returns `revise_skill` or `create_skill`:
     - Check `CountPendingVersionsTx`: if `>= SleepMaxPendingProposalsPerChat`, abort without writing `sleep_proposals` and leave the group's trajectories `'pending'` (never silently marking cap-suppressed work consolidated).
     - Check `HasMatchingCompositeSkillTx`: if an identical normalized skill already exists, insert `sleep_proposals` (`action = 'none'`, `item_id = ''`, `version_id = ''`, `composite_hash = normalizedHash`) + `sleep_proposal_sources` in one transaction, then mark trajectories `'consolidated'`.
     - Otherwise call `knowledge.Store.ProposeSkillTx` (`Provenance.FSMRunID = "sleep:" + sleepRunID`) and `INSERT INTO sleep_proposals` + `sleep_proposal_sources` in the **same transaction**, then mark trajectories `'consolidated'`.

### 4.4 Skill History, Grouping, Redaction & Truncation
- **Historical vs Current Skill Context:** `Trajectory.ActiveSkills` stores version IDs (`skill_<id>@<rev>`). Load the **exact historical version** (`knowledge.Store.GetSkillVersion(ctx, versionID)`) used during the trajectory, AND separately load the skill item's current `ActiveVersionID` so the proposer sees whether a newer revision already superseded it.
- **Per-Owner Grouping:** Group strictly within `(frontend_id, chat_id, actor_id)`:
  1. Mark Tier 4 & Tier 5 clean/trivial trajectories `'skipped'` at their current `revision` without calling the proposer.
  2. Group high-signal (Tiers 1–3) trajectories by historical active skill item (`skill_<id>`).
  3. Group remaining high-signal trajectories by `(dominant_tool_signature, outcome_class)`.
- **Redact Before Truncating:** Run best-effort regex redaction **prior to** head+tail truncation on ALL text entering the proposer prompt (`Thought`, `ActionArgs`, `Observation`, `FeedbackNote`, skill bodies, memory content) so truncation never clips the prefix needed to identify a secret. Mask `Bearer` tokens, JSON credential fields, URL `user:pass@`, Cookie/Set-Cookie headers, PEM private keys, common key prefixes (`sk-`, `tvly-`, `ghp_`, `AIza`, `AKIA`), and `*_KEY`/`*_TOKEN`/`*_SECRET` assignments. Also sanitize and bound proposer errors and rationales (`<= 1 KiB`). Treat redaction as best-effort defense-in-depth, not a guarantee.
- **Prompt Budget:** Head+tail truncate redacted observations/steps so each proposer call fits within 24 KiB while keeping exit codes, error tail lines, and `FeedbackNote` intact.

### 4.5 Proposer Interface & Validation (`internal/sleep/proposer.go`, `gepa.go`)
- `Proposer` interface backed by `LLMProposer` (`*llm.Client`) requesting strict JSON (`action`: `"none" | "revise_skill" | "create_skill"`, `rationale`, `revises_skill_id`, `skill`).
- Validate every field with [`internal/tools/knowledge_tools.go`](../../../internal/tools/knowledge_tools.go) rules (`^[a-z0-9_]{1,64}$`, description `<= 500` chars, 1–20 triggers `<= 100` chars, 1–10 tags `<= 50` chars, instructions `<= 24 KiB`).

---

## 5. Phase 2.3 (Archival Memory & Knowledge Garbage Collection)

All Phase 2.3 operations respect strict `--dry-run` (Section 6.2) and NEVER touch raw chat chunks (`chunk_*`) or `watermark`.

### 5.1 Expired Structured Memory Sweeping (`internal/knowledge/store.go`)
Add `Store.ExpireMemories(ctx context.Context, nowUnix int64, limit int) ([]ExpiredMemory, error)`:
- Inside a single SQLite transaction:
  1. Select up to `limit` (must be `> 0`, default 100) `memory_versions` where `status = 'approved' AND expires_at IS NOT NULL AND expires_at <= nowUnix`.
  2. Update those rows to `status = 'expired'` (`VersionStatusExpired`).
  3. Update each affected parent `knowledge_items` whose `active_version_id` just expired:
     - **Preserve Pending Reviewability:** If the item has any remaining `VersionStatusProposed` revision in `memory_versions`, set `active_version_id = NULL`, `status = 'pending'` (`ItemStatusPending`), `updated_at = nowUnix`; otherwise set `active_version_id = NULL`, `status = 'archived'` (`ItemStatusArchived`), `updated_at = nowUnix`.
  4. Insert each expired `version_id` into `pending_index_deletions` (`namespace = 'dm_memories'`, `ON CONFLICT(version_id) DO NOTHING`).
- Note: `IsVersionActiveAndApproved` does NOT check `expires_at`; therefore `ExpireMemories` + `pending_index_deletions` is authoritative.

### 5.2 Knowledge <-> CortexDB Index Reconciliation & Cursor-Based Orphan Cleanup
1. **Correct Bucket Names & Persistent Keyset Cursor:** `indexMemoryVersion` / `indexSkillVersion` save with `MemoryScopeGlobal`, so CortexDB stores them under `session_id IN ('memory:global:dm_memories', 'memory:global:dm_skills')`. Add a narrow SQL keyset-paginated enumerator (`ListIndexedKnowledgeIDs(ctx, afterID string, limit int)`) querying `messages WHERE session_id IN ('memory:global:dm_memories', 'memory:global:dm_skills') AND id > ? ORDER BY id ASC LIMIT ?` (including expired records). Persist `afterID` in `sleep_state` (`orphan_sweep_cursor`) and wrap around to `""` on reaching EOF so bounded passes scan the entire index over time instead of repeating the initial prefix.
2. **Safe Deletion-Queue Reuse:** Never call `RemoveFromIndex` directly after `IsVersionActiveAndApproved`. Enqueue orphaned `version_id`s into `pending_index_deletions` (`Store.EnqueueIndexDeletion`), then run `Indexer.ReconcilePending` / `Indexer.PurgePendingDeletion` (whose `DiscardStaleDeletionJob` pre/post checks protect concurrently re-enabled/approved versions).
3. **Gate Serialization:** Extend `MemoryStoreProvider` with `MaintainKnowledgeChat(ctx, chatID, isDM, afterID, limit)` running orphan enqueue + `ReconcilePending` inside a single `entry.reconcileGate` acquisition without recursively acquiring `entry.reconcileGate`.

### 5.3 Concurrency- & Crash-Safe Episodic Index Pruning (`internal/memory/episode.go`)
Add `Manager.PruneStaleEpisodes(ctx context.Context, chatID string, isDM bool, opts EpisodePruneOptions) (*EpisodePruneReport, error)`:
- **In-Process Serialization (`acquireChatLock` Once):** `IndexMessages` already acquires `m.acquireChatLock(ctx, chatID, isDM)` before calling `saveEpisode` (`saveEpisode` must NOT re-acquire `acquireChatLock` to avoid deadlock). `PruneStaleEpisodes` acquires `m.acquireChatLock(ctx, chatID, isDM)` once at entry.
- **Cross-Process Atomic SQLite Transaction (No Check-Then-`DeleteMemory` Race):** Because `memory_episodes` and CortexDB's `messages` / `sessions` tables reside in the **same per-chat SQLite database**, execute episode pruning inside **one `BEGIN IMMEDIATE` SQLite transaction** on `db.SQL()`:
  1. Identify candidate `model_derived = 1` rows (duplicates sharing `(chat_id, chat_type, thread_id, start_seq, end_seq)` keeping newest `created_at DESC, id DESC`, or `end_time < cutoffUnix AND task_status != 'ongoing'`).
  2. Delete each candidate conditionally (`DELETE FROM memory_episodes WHERE id = ? AND model_derived = 1 AND task_status != 'ongoing' AND end_time = ?`) and check `RowsAffected() == 1` (so if a concurrent process's `saveEpisode` refreshed an episode to `'ongoing'` or updated its `end_time` via `ON CONFLICT DO UPDATE`, the prune skips it cleanly).
  3. Only for rows where `RowsAffected() == 1`, delete the matching CortexDB episode record in the **same transaction** (`DELETE FROM messages WHERE id = ? AND session_id = 'memory:global:episode'`, relying on SQLite's FTS5 delete triggers, plus `DELETE FROM sessions WHERE id = 'memory:global:episode' AND NOT EXISTS (SELECT 1 FROM messages WHERE session_id = 'memory:global:episode')`).
  4. Thus in-process calls are serialized by `acquireChatLock`, cross-process calls (`cmd/agent -sleep` vs daemon) are serialized atomically by SQLite's transaction lock, and crashes cannot strand an unidentifiable `episode:<id>` index row.
- **Hard Invariant:** Never deletes or modifies `chunk_*` rows in `messages` or rows in `watermark`.

### 5.4 Exact / Near-Duplicate Active Memory Flagging (`internal/sleep/maintenance.go`)
Per `(chat_id, actor_id)` in DM chats (bounded to active approved memories, max 100):
- Normalize text and flag exact duplicates or high token-Jaccard near-duplicates (`>= 0.90`) in `sleep_runs.summary_json` as advisory cleanup hints (`/memory forget <id>`) without mutating user-approved memories.

---

## 6. Scheduling, Strict Dry-Run, Concurrency, Configuration & Triggers

### 6.1 Background Worker, Locking & Lifecycle (`internal/sleep/worker.go`, `internal/bootstrap/runtime.go`)
- **Cron Timing:** Compute next run using `scheduler.ParseCronSchedule(cfg.SleepCron)` in server local time (`time.Now()`). Skip missed ticks on startup/downtime and schedule strictly for the next future occurrence.
- **Non-Blocking Concurrency:**
  - Never hold `agent.SessionLocker` across LLM/network calls.
  - Use `sleep_claims` (with owner-token enforcement) to prevent daemon + CLI overlap, and optionally perform an immediate non-blocking check `SessionLocker.TryAcquire(ctx, agent.NormalizeSessionKey(agentapi.SessionRef{FrontendID: frontendID, SessionID: chatID}), 0)` (releasing immediately) ONLY as a courtesy skip when an interactive turn is active.
- **Shutdown Ordering:** Stop and join `SleepWorker.Stop()` before `Runtime.Close()` closes `SandboxManager` / `MemoryManager` and before `cmd/agent`'s final shutdown S3 backup.
- **Import Cycle Avoidance:** `internal/sleep` defines narrow interfaces (`TargetProvider`, `ChatTarget`); `agentstore` does NOT import `internal/sleep`.

### 6.2 Strict Read-Only `--dry-run` Semantics
- Open existing SQLite files with read-only DSN (`file:<path>?mode=ro`, returning an empty no-op report if missing).
- Inspect `sqlite_master` / `PRAGMA table_info` before querying `sleep_*` or `consolidation_*` columns so legacy DBs without Phase 2 migrations return clean default counts (`0` runs, all trajectories unconsolidated) with zero schema creation or writes.
- Never write `sleep_runs`/`sleep_proposals`/`sleep_claims`, call `ReconcileChat`, generate embeddings, or invoke the proposer LLM during `--dry-run`.

### 6.3 Configuration (`internal/config/config.go`, `internal/config/file.go`)
Add `Sleep` settings (env vars + pointer YAML fields in `fileConfig.Sleep` + shared `validateSleepConfig()` called by `Validate`, `ValidateBesedka`, and `ValidateCLI`):
- `SleepEnabled` (`SLEEP_ENABLED`, `sleep.enabled`, `*bool`, default `false`)
- `SleepCron` (`SLEEP_CRON`, `sleep.cron`, `*string`, default `"0 3 * * *"`)
- `SleepProposerModel` (`SLEEP_PROPOSER_MODEL`, `sleep.proposer_model`)
- `SleepProposerBaseURL` (`SLEEP_PROPOSER_BASE_URL`, `sleep.proposer_base_url`)
- `SleepProposerAPIKey` (`SLEEP_PROPOSER_API_KEY`, `sleep.proposer_api_key`)
- `SleepProposerAllowUnauthenticated` (`SLEEP_PROPOSER_ALLOW_UNAUTHENTICATED`, `sleep.proposer_allow_unauthenticated`, `*bool`, default `false`)
- `SleepProposerAllowCrossOriginPrivate` (`SLEEP_PROPOSER_ALLOW_CROSS_ORIGIN_PRIVATE`, `sleep.proposer_allow_cross_origin_private`, `*bool`, default `false`)
- `SleepMaxTrajectoriesPerChat` (`SLEEP_MAX_TRAJECTORIES_PER_CHAT`, `sleep.max_trajectories_per_chat`, `*int`, default `20`, must be `>= 1`)
- `SleepMaxProposerCallsPerPass` (`SLEEP_MAX_PROPOSER_CALLS_PER_PASS`, `sleep.max_proposer_calls_per_pass`, `*int`, default `5`, must be `>= 1`)
- `SleepMaxPendingProposalsPerChat` (`SLEEP_MAX_PENDING_PROPOSALS_PER_CHAT`, `sleep.max_pending_proposals_per_chat`, `*int`, default `5`, must be `>= 1`)
- `SleepEpisodeRetentionDays` (`SLEEP_EPISODE_RETENTION_DAYS`, `sleep.episode_retention_days`, `*int`, default `90`; `0` disables age-based expiry, `< 0` invalid)
- `SleepNotifyDM` (`SLEEP_NOTIFY_DM`, `sleep.notify_dm`, `*bool`, default `true`)
- `SleepChatTimeout` (`SLEEP_CHAT_TIMEOUT`, `sleep.chat_timeout`, `*time.Duration`, default `3m`, must be `> 0`)

### 6.4 Manual Slash Command, `/skill show` Provenance & CLI Triggers + Review
- **Besedka `/sleep` (`internal/commands/sleep.go`, `internal/gateway/sleep_commands.go`):** DM-only, owner-authorized via `VerifyDMOwner`; supports `/sleep status` and `/sleep run [--dry-run]` scoped to `(frontend_id, chat_id, actor_id)`.
- **Enhanced `/skill show` (`internal/commands/skill.go`):** Optionally display `sleep_proposals` provenance (source trajectory IDs & rationale) when viewing a sleep-staged skill version.
- **Daemon CLI (`cmd/agent/main.go`):** Branch `-sleep`, `-sleep-dry-run`, `-sleep-chat <chat_id>`, and optional `-sleep-prune-graph` *before* `ValidateBesedka`, S3 recovery, GEOIP, and gateway startup, using operation-specific validation.
- **Standalone CLI (`cmd/bob/main.go`):**
  - Branch `--sleep [--dry-run]` and local proposal review (`--skill list|show|approve|reject <id>`, `--memory list|show|approve|reject <id>`) *before* `-p` enforcement and `ValidateCLI`, enforcing mutual exclusion with `-p`/`--mount`/`--sandbox`/`--net`/`--image` and operating on `dm_cli.db` (`chatID="cli"`, `actorID="local"`).

---

## 7. Acceptance Criteria

1. **Idempotent, Stale-Revision-Safe, Owner-Scoped Trajectory Consolidation:** Eligible high-surprise trajectories are queried per owner before `LIMIT`, analyzed, and marked idempotently without corrupting newer revisions; `/bad` feedback increments `revision` and re-queues consolidation cleanly.
2. **Atomic, Crash-Idempotent, Owner-Scoped Skill Proposals:** Cap check, composite dedup, `ProposeSkillTx`, and `sleep_proposals` (`op_key` keyed on input work identity) commit in one SQLite transaction with lease-ownership verification; zero auto-activation; users inspect/approve via `/skill show` & `/skill approve` (or `bob --skill ...`).
3. **Safe Archival Memory & CortexDB GC:** Maintenance expires TTL memories (preserving reviewability of pending proposals via `'pending'` state), cursor-sweeps & purges orphaned CortexDB `memory:global:dm_*` entries through `PurgePendingDeletion` inside `reconcileGate`, durably & concurrency-safely prunes stale model-derived episodes, and preserves raw `chunk_*` and `watermark` rows 100% immutable.
4. **Strict Privacy, Origin, Lease & Dry-Run Isolation:** Zero cross-DM, cross-actor, or DM-to-Townhall leakage; Townhall runs maintenance-only; distinct proposer origins never inherit `OpenAIAPIKey` or receive non-public data by default; expired leases cannot commit late writes; `--dry-run` performs zero writes even on unmigrated legacy DBs.
5. **Verification Gate:** `make check` (`golangci-lint`, `go test -race ./...`, `semgrep`, `osv-scanner`) passes with 0 errors.
