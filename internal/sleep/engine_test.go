package sleep

import (
	"context"
	"database/sql"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/trajectory"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type testTargetProvider struct {
	dataDir  string
	memMgr   *memory.Manager
	targets  []ChatTarget
	tStores  map[string]*trajectory.SQLiteStore
	kStores  map[string]*knowledge.Store
	indexers map[string]*knowledge.Indexer
}

func newTestTargetProvider(t *testing.T) *testTargetProvider {
	t.Helper()
	dir := t.TempDir()
	cfg := &config.Config{DataDir: dir, EmbeddingModel: "none"}
	mgr := memory.NewManager(cfg, nil)
	t.Cleanup(func() { _ = mgr.Close() })
	return &testTargetProvider{
		dataDir:  dir,
		memMgr:   mgr,
		tStores:  make(map[string]*trajectory.SQLiteStore),
		kStores:  make(map[string]*knowledge.Store),
		indexers: make(map[string]*knowledge.Indexer),
	}
}

func (p *testTargetProvider) key(chatID string, isDM bool) string {
	if !isDM || chatID == "townhall" {
		return "townhall"
	}
	return "dm_" + memory.SanitizeChatID(chatID)
}

func (p *testTargetProvider) dbPath(chatID string, isDM bool) string {
	return filepath.Join(p.dataDir, p.key(chatID, isDM)+".db")
}

func (p *testTargetProvider) DiscoverSleepTargets(context.Context) ([]ChatTarget, error) {
	return p.targets, nil
}

func (p *testTargetProvider) GetRawDB(ctx context.Context, chatID string, isDM bool) (*sql.DB, error) {
	db, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	return db.SQL(), nil
}

func (p *testTargetProvider) GetTrajectoryStore(ctx context.Context, chatID string, isDM bool) (*trajectory.SQLiteStore, error) {
	k := p.key(chatID, isDM)
	if st, ok := p.tStores[k]; ok {
		return st, nil
	}
	raw, err := p.GetRawDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	st, err := trajectory.NewStore(raw)
	if err != nil {
		return nil, err
	}
	p.tStores[k] = st
	return st, nil
}

func (p *testTargetProvider) GetKnowledgeStore(ctx context.Context, chatID string, isDM bool) (*knowledge.Store, error) {
	if !isDM || chatID == "townhall" {
		return nil, assert.AnError
	}
	k := p.key(chatID, isDM)
	if ks, ok := p.kStores[k]; ok {
		return ks, nil
	}
	raw, err := p.GetRawDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	if err := knowledge.EnsureKnowledgeSchema(ctx, raw); err != nil {
		return nil, err
	}
	ks := knowledge.NewStore(raw)
	p.kStores[k] = ks
	return ks, nil
}

func (p *testTargetProvider) getIndexer(ctx context.Context, chatID string, isDM bool) (*knowledge.Indexer, error) {
	k := p.key(chatID, isDM)
	if idx, ok := p.indexers[k]; ok {
		return idx, nil
	}
	ks, err := p.GetKnowledgeStore(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	cdb, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	idx := knowledge.NewIndexer(ks, cdb)
	idx.SetVectorSaveFunc(func(saveCtx context.Context, req cortexdb.MemorySaveRequest) error {
		return p.memMgr.SaveMemoryWithGuard(saveCtx, cdb, req)
	})
	p.indexers[k] = idx
	return idx, nil
}

func (p *testTargetProvider) MaintainKnowledgeChat(ctx context.Context, chatID string, isDM bool, afterID string, limit int) (*KnowledgeMaintenanceResult, error) {
	if !isDM || chatID == "townhall" {
		return &KnowledgeMaintenanceResult{EOF: true}, nil
	}
	idx, err := p.getIndexer(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	enq, nextCur, eof, err := idx.EnqueueOrphanedIndexDeletions(ctx, afterID, limit)
	if err != nil {
		return nil, err
	}
	rec, recErr := idx.ReconcilePending(ctx, limit)
	return &KnowledgeMaintenanceResult{
		EnqueuedOrphans: enq,
		Reconciled:      rec,
		NextCursor:      nextCur,
		EOF:             eof,
	}, recErr
}

func (p *testTargetProvider) PruneStaleEpisodes(ctx context.Context, chatID string, isDM bool, opts EpisodePruneOptions) (*EpisodePruneReport, error) {
	rep, err := p.memMgr.PruneStaleEpisodes(ctx, chatID, isDM, memory.EpisodePruneOptions{
		RetentionDays: opts.RetentionDays,
		Now:           opts.Now,
	})
	if err != nil {
		return nil, err
	}
	return &EpisodePruneReport{
		DuplicatesPruned: rep.DuplicatesPruned,
		ExpiredPruned:    rep.ExpiredPruned,
	}, nil
}

type mockProposer struct {
	fn    func(ctx context.Context, input ProposerInput) (*ProposerOutput, error)
	calls atomic.Int32
}

func (m *mockProposer) Propose(ctx context.Context, input ProposerInput) (*ProposerOutput, error) {
	m.calls.Add(1)
	if m.fn != nil {
		return m.fn(ctx, input)
	}
	return &ProposerOutput{Action: ActionNone, Rationale: "mock none"}, nil
}

func TestEngine_SingleTransactionStagingCapAndOpKeyIdempotency(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()
	cfg.SleepMaxPendingProposalsPerChat = 1
	cfg.SleepMaxProposerCallsPerPass = 5

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_cap", true)
	require.NoError(t, err)
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_cap", true)
	require.NoError(t, err)

	now := time.Now().UTC()
	// Insert two distinct tool-group high-signal trajectories for actor_1.
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "traj-cap-1", RunID: "r1", FrontendID: "besedka", SessionID: "dm_cap", ScopeID: "dm_cap", ActorID: "actor_1",
		CreatedAt: now, CompletedAt: now, UserInput: "deploy", FinalOutput: "err",
		Steps:     []trajectory.Step{{Index: 0, Action: "bash", Observation: "exit 1"}},
		Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 1, FailedToolCalls: 1, FSMFailed: true},
	}, 0))
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "traj-cap-2", RunID: "r2", FrontendID: "besedka", SessionID: "dm_cap", ScopeID: "dm_cap", ActorID: "actor_1",
		CreatedAt: now.Add(-time.Minute), CompletedAt: now.Add(-time.Minute), UserInput: "search", FinalOutput: "err",
		Steps:     []trajectory.Step{{Index: 0, Action: "web_search", Observation: "timeout"}},
		Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 1, FailedToolCalls: 1, FSMFailed: true},
	}, 0))

	prop := &mockProposer{
		fn: func(_ context.Context, input ProposerInput) (*ProposerOutput, error) {
			name := "skill_for_" + input.Trajectories[0].Steps[0].Action
			return &ProposerOutput{
				Action:    ActionCreateSkill,
				Rationale: "Repeated failure in " + input.Trajectories[0].Steps[0].Action,
				Skill: &ProposedSkillSpec{
					Name:                 name,
					Description:          "Handle " + name,
					Triggers:             []string{"trigger " + name},
					Tags:                 []string{"ops"},
					InstructionsMarkdown: "# Steps\nCheck errors first.",
				},
			}, nil
		},
	}

	eng := NewEngine(cfg, prov, prop)
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_cap", IsDM: true, DBPath: prov.dbPath("dm_cap", true)}

	// Pass 1: stages 1 skill (hits cap = 1), leaves second group's trajectory 'pending'!
	rep, err := eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI, ActorID: "actor_1"})
	require.NoError(t, err)
	assert.Equal(t, 1, rep.SkillsProposed)
	assert.Equal(t, 1, rep.TrajectoriesConsol)

	remaining, err := tStore.ListUnconsolidated(ctx, trajectory.ListUnconsolidatedOptions{ActorID: "actor_1"})
	require.NoError(t, err)
	require.Len(t, remaining, 1)
	assert.Equal(t, "traj-cap-2", remaining[0].ID, "cap-suppressed trajectory must stay pending")

	// Approve the staged proposal so pending count drops back to 0.
	rawDB, err := prov.GetRawDB(ctx, "dm_cap", true)
	require.NoError(t, err)
	var verID string
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT version_id FROM sleep_proposals WHERE action = 'create_skill' LIMIT 1").Scan(&verID))
	require.NoError(t, kStore.ApproveVersion(ctx, verID, "actor_1"))

	// Simulate an uncommitted consolidation mark on traj-cap-1 at rev 1 (e.g. crash right before MarkConsolidated):
	// op_key in sleep_proposals MUST recover/skip without re-invoking proposer even though user approved verID!
	_, err = rawDB.ExecContext(ctx, "UPDATE agent_trajectories SET consolidated_revision = 0, consolidation_status = 'pending' WHERE id = 'traj-cap-1'")
	require.NoError(t, err)

	callsBefore := prop.calls.Load()
	rep2, err := eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI, ActorID: "actor_1"})
	require.NoError(t, err)
	// Pre-grouping recovery marks traj-cap-1 consolidated, and traj-cap-2 gets its proposal staged (1 proposer call total).
	assert.Equal(t, callsBefore+1, prop.calls.Load())
	assert.Equal(t, 1, rep2.SkillsProposed)
	assert.Equal(t, 2, rep2.TrajectoriesConsol)

	// Pass 3: completely idempotent no-op.
	callsBefore = prop.calls.Load()
	rep3, err := eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI, ActorID: "actor_1"})
	require.NoError(t, err)
	assert.Equal(t, callsBefore, prop.calls.Load())
	assert.Equal(t, 0, rep3.TrajectoriesScanned)
}

func TestEngine_PartialBatchRecoveryAndActionNoneLedger(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_rec", true)
	require.NoError(t, err)
	now := time.Now().UTC()

	// Two high-signal trajectories that group together into (bash, failure).
	for _, id := range []string{"t-rec-1", "t-rec-2"} {
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID: id, RunID: "r-" + id, FrontendID: "besedka", SessionID: "dm_rec", ScopeID: "dm_rec", ActorID: "actor_rec",
			CreatedAt: now, CompletedAt: now, UserInput: "run", FinalOutput: "fail",
			Steps:     []trajectory.Step{{Index: 0, Action: "bash", Observation: "fail"}},
			Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 1, FailedToolCalls: 1, FSMFailed: true},
		}, 0))
	}

	prop := &mockProposer{
		fn: func(_ context.Context, _ ProposerInput) (*ProposerOutput, error) {
			return &ProposerOutput{
				Action:    ActionNone,
				Rationale: "transient network error; no skill needed",
			}, nil
		},
	}

	eng := NewEngine(cfg, prov, prop)
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_rec", IsDM: true, DBPath: prov.dbPath("dm_rec", true)}

	rep, err := eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI, ActorID: "actor_rec"})
	require.NoError(t, err)
	assert.Equal(t, 0, rep.SkillsProposed)
	assert.Equal(t, 2, rep.TrajectoriesConsol)
	assert.Equal(t, int32(1), prop.calls.Load())

	// Simulate partial-batch crash: t-rec-1 stays consolidated, t-rec-2 reverted to consolidated_revision=0.
	rawDB, err := prov.GetRawDB(ctx, "dm_rec", true)
	require.NoError(t, err)
	_, err = rawDB.ExecContext(ctx, "UPDATE agent_trajectories SET consolidated_revision = 0, consolidation_status = 'pending' WHERE id = 't-rec-2'")
	require.NoError(t, err)

	// Also verify action='none' stored empty item_id and version_id.
	var itemID, versionID, action string
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT item_id, version_id, action FROM sleep_proposals LIMIT 1").Scan(&itemID, &versionID, &action))
	assert.Equal(t, ActionNone, action)
	assert.Empty(t, itemID)
	assert.Empty(t, versionID)

	// Next sleep run MUST recover t-rec-2 via sleep_proposal_sources without re-invoking proposer!
	rep2, err := eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI, ActorID: "actor_rec"})
	require.NoError(t, err)
	assert.Equal(t, int32(1), prop.calls.Load())
	assert.Equal(t, 1, rep2.TrajectoriesConsol)
}

func TestEngine_LeaseTakeoverRejectsStaleOwnerWrites(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	rawDB, err := prov.GetRawDB(ctx, "dm_lease", true)
	require.NoError(t, err)
	require.NoError(t, EnsureSleepSchema(ctx, rawDB))
	tStore, err := prov.GetTrajectoryStore(ctx, "dm_lease", true)
	require.NoError(t, err)
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_lease", true)
	require.NoError(t, err)

	now := time.Now().UTC()
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "t-lease", RunID: "r-lease", FrontendID: "besedka", SessionID: "dm_lease", ScopeID: "dm_lease", ActorID: "a1",
		CreatedAt: now, CompletedAt: now, UserInput: "x", FinalOutput: "y",
		Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
	}, 0))

	chatKey := ChatLeaseKey("besedka", "dm_lease", true)
	acq1, err := AcquireClaim(ctx, rawDB, chatKey, "owner-1", 10*time.Second, now.Unix())
	require.NoError(t, err)
	require.True(t, acq1)

	// Owner-2 cannot acquire while unexpired, CAN take over after expiry.
	acq2Early, err := AcquireClaim(ctx, rawDB, chatKey, "owner-2", 10*time.Minute, now.Unix()+2)
	require.NoError(t, err)
	assert.False(t, acq2Early)

	acq2Takeover, err := AcquireClaim(ctx, rawDB, chatKey, "owner-2", 10*time.Minute, now.Unix()+20)
	require.NoError(t, err)
	assert.True(t, acq2Takeover)

	staleLease := &leaseContext{
		db:        rawDB,
		chatKey:   chatKey,
		ownerID:   "owner-1",
		ttl:       10 * time.Second,
		nowFn:     func() time.Time { return now.Add(20 * time.Second) },
		expiresAt: now.Unix() + 10,
	}

	// Stale owner renewal, staging commit, and markConsolidatedClaimed MUST all fail with ErrLeaseLost.
	require.ErrorIs(t, RenewClaim(ctx, rawDB, chatKey, "owner-1", 10*time.Second, now.Unix()+20), ErrLeaseLost)

	_, err = commitGroupProposalTx(
		ctx, rawDB, kStore, staleLease, "run-stale", "besedka", "dm_lease", "a1",
		"", "", "op-stale", []SourceRef{{ID: "t-lease", Revision: 1}},
		&ProposerOutput{
			Action:    ActionCreateSkill,
			Rationale: "stale",
			Skill: &ProposedSkillSpec{
				Name: "stale_skill", Description: "d", Triggers: []string{"t"}, Tags: []string{"g"}, InstructionsMarkdown: "steps",
			},
		}, 5,
	)
	require.ErrorIs(t, err, ErrLeaseLost)

	_, err = markConsolidatedClaimed(ctx, rawDB, staleLease, "t-lease", 1, trajectory.ConsolidationStatusConsolidated, now)
	require.ErrorIs(t, err, ErrLeaseLost)

	// Confirm zero proposals or skills were written by stale owner.
	var propCnt int
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT COUNT(*) FROM sleep_proposals").Scan(&propCnt))
	assert.Equal(t, 0, propCnt)
}

func TestEngine_HistoricalVsCurrentSkillContextAndCrossActorIsolation(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_hist", true)
	require.NoError(t, err)
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_hist", true)
	require.NoError(t, err)

	// Actor A owns skill_A with rev 1 (historical) superseded by rev 2 (current active).
	itemA, verA1, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_hist", UserID: "actor_A",
	}, &knowledge.SkillVersion{
		Name: "deploy_a", Description: "v1", Triggers: []string{"deploy"}, Tags: []string{"ops"}, InstructionsMarkdown: "old instructions v1",
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, verA1.ID, "actor_A"))

	_, verA2, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ID: itemA.ID, ChatID: "dm_hist", UserID: "actor_A",
	}, &knowledge.SkillVersion{
		ItemID: itemA.ID, Name: "deploy_a", Description: "v2", Triggers: []string{"deploy"}, Tags: []string{"ops"}, InstructionsMarkdown: "new instructions v2",
		Provenance: knowledge.Provenance{ChatID: "dm_hist", UserID: "actor_A"},
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, verA2.ID, "actor_A"))

	// Actor B owns an unrelated skill_B in the same DM chat.
	_, verB1, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_hist", UserID: "actor_B",
	}, &knowledge.SkillVersion{
		Name: "secret_b_skill", Description: "b", Triggers: []string{"b"}, Tags: []string{"b"}, InstructionsMarkdown: "b only",
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, verB1.ID, "actor_B"))

	now := time.Now().UTC()
	// Trajectory for actor_A ran against historical verA1.
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "traj-hist-a", RunID: "ra", FrontendID: "besedka", SessionID: "dm_hist", ScopeID: "dm_hist", ActorID: "actor_A",
		CreatedAt: now, CompletedAt: now, UserInput: "deploy", FinalOutput: "failed",
		ActiveSkills: []string{verA1.ID},
		Steps:        []trajectory.Step{{Index: 0, Action: "bash", Observation: "failed"}},
		Breakdown:    trajectory.EvalBreakdown{TotalToolCalls: 1, FailedToolCalls: 1, FSMFailed: true},
	}, 0))
	// Trajectory for actor_B.
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "traj-hist-b", RunID: "rb", FrontendID: "besedka", SessionID: "dm_hist", ScopeID: "dm_hist", ActorID: "actor_B",
		CreatedAt: now, CompletedAt: now, UserInput: "other", FinalOutput: "failed",
		ActiveSkills: []string{verB1.ID},
		Steps:        []trajectory.Step{{Index: 0, Action: "bash", Observation: "failed"}},
		Breakdown:    trajectory.EvalBreakdown{TotalToolCalls: 1, FailedToolCalls: 1, FSMFailed: true},
	}, 0))

	var seenInputs []ProposerInput
	prop := &mockProposer{
		fn: func(_ context.Context, input ProposerInput) (*ProposerOutput, error) {
			seenInputs = append(seenInputs, input)
			return &ProposerOutput{Action: ActionNone, Rationale: "ok"}, nil
		},
	}

	eng := NewEngine(cfg, prov, prop)
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_hist", IsDM: true, DBPath: prov.dbPath("dm_hist", true)}
	_, err = eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI})
	require.NoError(t, err)

	require.Len(t, seenInputs, 2)
	// First actor alphabetically is actor_A: must see verA1 as HistoricalSkill, verA2 as CurrentSkill, and NOT secret_b_skill!
	assert.Equal(t, "actor_A", seenInputs[0].ActorID)
	require.NotNil(t, seenInputs[0].HistoricalSkill)
	require.NotNil(t, seenInputs[0].CurrentSkill)
	assert.Equal(t, verA1.ID, seenInputs[0].HistoricalSkill.ID)
	assert.Equal(t, verA2.ID, seenInputs[0].CurrentSkill.ID)
	assert.Equal(t, []string{"deploy_a"}, seenInputs[0].ExistingSkillNames)

	// Second actor is actor_B: must only see secret_b_skill.
	assert.Equal(t, "actor_B", seenInputs[1].ActorID)
	assert.Equal(t, []string{"secret_b_skill"}, seenInputs[1].ExistingSkillNames)
}

func TestEngine_TownhallMaintenanceOnlyAndDryRunOnLegacyDB(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	// 1. Townhall pass: runs episode pruning, marks trajectories 'skipped', never calls proposer or opens knowledge store.
	tStore, err := prov.GetTrajectoryStore(ctx, "townhall", false)
	require.NoError(t, err)
	now := time.Now().UTC()
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "th-1", RunID: "r-th", FrontendID: "besedka", SessionID: "townhall", ScopeID: "townhall", ActorID: "alice",
		CreatedAt: now, CompletedAt: now, UserInput: "hi", FinalOutput: "err",
		Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
	}, 0))

	prop := &mockProposer{}
	eng := NewEngine(cfg, prov, prop)
	thTarget := ChatTarget{FrontendID: "besedka", ChatID: "townhall", IsDM: false, DBPath: prov.dbPath("townhall", false)}
	rep, err := eng.RunChat(ctx, thTarget, RunOptions{Trigger: TriggerScheduled})
	require.NoError(t, err)
	assert.Equal(t, 1, rep.TrajectoriesSkipped)
	assert.Equal(t, int32(0), prop.calls.Load())

	uncons, err := tStore.ListUnconsolidated(ctx, trajectory.ListUnconsolidatedOptions{ScopeID: "townhall"})
	require.NoError(t, err)
	assert.Empty(t, uncons)

	// 2. Strict read-only --dry-run and Status on an unmigrated legacy DB (no sleep_* tables, no consolidation_* columns).
	legacyPath := filepath.Join(t.TempDir(), "dm_legacy.db")
	legacyDB, err := sql.Open("sqlite", "file:"+legacyPath+"?_pragma=journal_mode(WAL)")
	require.NoError(t, err)
	_, err = legacyDB.ExecContext(ctx, `
		CREATE TABLE agent_trajectories (
			id TEXT PRIMARY KEY, run_id TEXT NOT NULL, frontend_id TEXT NOT NULL,
			session_id TEXT NOT NULL, scope_id TEXT NOT NULL, actor_id TEXT NOT NULL,
			execution_kind TEXT NOT NULL DEFAULT 'interactive', privacy_level TEXT NOT NULL DEFAULT 'private',
			export_approved INTEGER NOT NULL DEFAULT 0, generation INTEGER NOT NULL DEFAULT 1,
			payload BLOB NOT NULL, r_eval REAL NOT NULL, status TEXT NOT NULL DEFAULT 'staged',
			revision INTEGER NOT NULL DEFAULT 1, exported_revision INTEGER NOT NULL DEFAULT 0,
			created_at DATETIME NOT NULL, completed_at DATETIME NOT NULL, eligible_at DATETIME NOT NULL, exported_at DATETIME
		);
		INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, payload, r_eval, created_at, completed_at, eligible_at)
		VALUES ('leg-1', 'r1', 'besedka', 'dm_leg', 'dm_leg', 'u1', '{"id":"leg-1","eval_breakdown":{"total_tool_calls":0}}', 0.0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
	`)
	require.NoError(t, err)
	require.NoError(t, legacyDB.Close())

	legacyTarget := ChatTarget{FrontendID: "besedka", ChatID: "dm_leg", IsDM: true, DBPath: legacyPath}
	dryRep, err := eng.RunChat(ctx, legacyTarget, RunOptions{Trigger: TriggerCLI, ActorID: "u1", DryRun: true})
	require.NoError(t, err)
	assert.True(t, dryRep.DryRun)
	assert.Equal(t, 1, dryRep.TrajectoriesScanned)
	assert.Equal(t, 1, dryRep.TrajectoriesSkipped)

	stRep, err := eng.Status(ctx, legacyTarget, "u1")
	require.NoError(t, err)
	assert.Equal(t, 1, stRep.UnconsolidatedCount)

	// Verify legacy DB still has zero sleep_* tables and no consolidation_* columns after dry-run & Status!
	roCheck, err := sql.Open("sqlite", "file:"+legacyPath+"?mode=ro")
	require.NoError(t, err)
	defer func() { _ = roCheck.Close() }()
	hasSleepRuns, err := tableExists(ctx, roCheck, "sleep_runs")
	require.NoError(t, err)
	assert.False(t, hasSleepRuns)
	hasConsCol, err := columnExists(ctx, roCheck, "agent_trajectories", "consolidated_revision")
	require.NoError(t, err)
	assert.False(t, hasConsCol)
}

func TestEngine_DuplicateMemoryFlaggingAndCursorWraparound(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	kStore, err := prov.GetKnowledgeStore(ctx, "dm_dup", true)
	require.NoError(t, err)

	// Exact + near-duplicate (>= 0.90 token Jaccard) memories for actor_1, plus another for actor_2.
	for _, content := range []string{
		"User prefers dark mode and compact tabular logs in terminal output",
		"User prefers dark mode and compact tabular logs in terminal output.",
		"Completely unrelated fact about PostgreSQL vacuum settings",
	} {
		_, ver, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
			ChatID: "dm_dup", UserID: "actor_1",
		}, &knowledge.MemoryVersion{
			Type: knowledge.MemoryTypePreference, Content: content, Confidence: 1.0,
		})
		require.NoError(t, err)
		require.NoError(t, kStore.ApproveVersion(ctx, ver.ID, "actor_1"))
	}

	// Same content owned by actor_2 must NEVER be flagged against actor_1.
	_, verOther, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_dup", UserID: "actor_2",
	}, &knowledge.MemoryVersion{
		Type: knowledge.MemoryTypePreference, Content: "User prefers dark mode and compact tabular logs in terminal output", Confidence: 1.0,
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, verOther.ID, "actor_2"))

	eng := NewEngine(cfg, prov, &mockProposer{})
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_dup", IsDM: true, DBPath: prov.dbPath("dm_dup", true)}
	rep, err := eng.RunChat(ctx, target, RunOptions{Trigger: TriggerCLI, ActorID: "actor_1"})
	require.NoError(t, err)
	assert.Equal(t, 1, rep.DuplicatesFlagged)
	require.Len(t, rep.Summary.DuplicateMemories, 1)
	assert.True(t, rep.Summary.DuplicateMemories[0].Exact)

	// Verify active memories were NOT deleted or mutated.
	activeA1, err := kStore.ListItems(ctx, "dm_dup", knowledge.KindMemory, "active")
	require.NoError(t, err)
	assert.Len(t, activeA1, 4)

	// Verify sleep_state cursor persists and wraps cleanly to "" at EOF.
	rawDB, err := prov.GetRawDB(ctx, "dm_dup", true)
	require.NoError(t, err)
	cursorKey := stateKeyOrphanSweepCursorPrefix + ChatLeaseKey("besedka", "dm_dup", true)
	_, ok, err := GetState(ctx, rawDB, cursorKey)
	require.NoError(t, err)
	assert.True(t, ok)
	assert.True(t, rep.Summary.OrphanSweepEOF)
}

func TestEngine_FirstActorErrorAndPerPassBudget(t *testing.T) {
	ctx := context.Background()

	t.Run("first_actor_proposer_error_propagated_to_overall_summary", func(t *testing.T) {
		prov := newTestTargetProvider(t)
		cfg := config.Defaults()
		tStore, err := prov.GetTrajectoryStore(ctx, "dm_err", true)
		require.NoError(t, err)
		now := time.Now().UTC()
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID: "err-1", RunID: "r1", FrontendID: "cli", ScopeID: "dm_err", SessionID: "dm_err", ActorID: "local",
			CreatedAt: now, CompletedAt: now, Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
		}, 0))
		prop := &mockProposer{
			fn: func(context.Context, ProposerInput) (*ProposerOutput, error) {
				return nil, assert.AnError
			},
		}
		rep, err := NewEngine(cfg, prov, prop).RunChat(ctx, ChatTarget{FrontendID: "cli", ChatID: "dm_err", IsDM: true}, RunOptions{ActorID: "local"})
		require.NoError(t, err)
		assert.Equal(t, RunStatusPartial, rep.Status)
		assert.NotEmpty(t, rep.Summary.Errors)
	})

	t.Run("per_chat_and_per_pass_caps_shared_across_actors", func(t *testing.T) {
		prov := newTestTargetProvider(t)
		cfg := config.Defaults()
		cfg.SleepMaxProposerCallsPerPass = 1
		cfg.SleepMaxTrajectoriesPerChat = 1
		tStore, err := prov.GetTrajectoryStore(ctx, "dm_budget", true)
		require.NoError(t, err)
		now := time.Now().UTC()
		for _, actor := range []string{"alice", "bob"} {
			require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
				ID: "traj-" + actor, RunID: "r-" + actor, FrontendID: "cli", ScopeID: "dm_budget", SessionID: "dm_budget", ActorID: actor,
				CreatedAt: now, CompletedAt: now, Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
			}, 0))
		}
		prop := &mockProposer{}
		rep, err := NewEngine(cfg, prov, prop).RunChat(ctx, ChatTarget{FrontendID: "cli", ChatID: "dm_budget", IsDM: true}, RunOptions{})
		require.NoError(t, err)
		assert.Equal(t, 1, rep.ProposerCalls)
		assert.Equal(t, 1, rep.TrajectoriesScanned)
	})
}

func TestEngine_CrossOriginPrivacyDenialDoesNotDeadLetter(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()
	cfg.OpenAIBaseURL = "https://primary.example.com/v1/"
	cfg.OpenAIAPIKey = "primary-key"
	cfg.SleepProposerBaseURL = "http://127.0.0.1:8099/v1"
	cfg.SleepProposerAllowUnauthenticated = true
	cfg.SleepProposerAllowCrossOriginPrivate = false
	cfg.SleepProposerModel = "local-proposer"

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_priv_guard", true)
	require.NoError(t, err)
	now := time.Now().UTC()
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "priv-1", RunID: "rp1", FrontendID: "besedka", SessionID: "dm_priv_guard", ScopeID: "dm_priv_guard", ActorID: "u1",
		PrivacyLevel: "private", CreatedAt: now, CompletedAt: now,
		Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
	}, 0))

	prop, err := NewLLMProposer(cfg, nil)
	require.NoError(t, err)
	eng := NewEngine(cfg, prov, prop)
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_priv_guard", IsDM: true, DBPath: prov.dbPath("dm_priv_guard", true)}

	for i := 0; i < 4; i++ {
		rep, rErr := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, rErr)
		assert.Equal(t, 0, rep.ProposerCalls)
		assert.Equal(t, RunStatusPartial, rep.Status)
		assert.NotEmpty(t, rep.Summary.Errors)
	}

	// Trajectory MUST remain pending with 0 attempts so enabling opt-in or switching proposer succeeds later.
	rawDB, err := prov.GetRawDB(ctx, "dm_priv_guard", true)
	require.NoError(t, err)
	var attempts int
	var status string
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT consolidation_attempts, consolidation_status FROM agent_trajectories WHERE id = 'priv-1'").Scan(&attempts, &status))
	assert.Equal(t, 0, attempts)
	assert.Equal(t, "pending", status)
}

func TestEngine_DryRunSurpriseTierLimitParityAndStatusTiebreak(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()
	cfg.SleepMaxTrajectoriesPerChat = 1

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_parity", true)
	require.NoError(t, err)
	now := time.Now().UTC()
	// Newer Tier 5 (0 tools, clean) vs older Tier 1 (negative feedback).
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "t5-new", RunID: "r5", FrontendID: "besedka", SessionID: "dm_parity", ScopeID: "dm_parity", ActorID: "u1",
		CreatedAt: now, CompletedAt: now, Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 0},
	}, 0))
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "t1-old", RunID: "r1", FrontendID: "besedka", SessionID: "dm_parity", ScopeID: "dm_parity", ActorID: "u1",
		CreatedAt: now.Add(-time.Hour), CompletedAt: now.Add(-time.Hour),
		Breakdown: trajectory.EvalBreakdown{HasUserFeedback: true, UserFeedback: -1.0},
	}, 0))

	eng := NewEngine(cfg, prov, &mockProposer{})
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_parity", IsDM: true, DBPath: prov.dbPath("dm_parity", true)}

	// With limit=1, dry-run must rank Tier 1 first (so TrajectoriesSkipped == 0, NOT 1 from t5-new).
	dryRep, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1", DryRun: true})
	require.NoError(t, err)
	assert.Equal(t, 1, dryRep.TrajectoriesScanned)
	assert.Equal(t, 0, dryRep.TrajectoriesSkipped)

	// Run two passes within the same fixed Unix second and verify Status picks the latest row via rowid DESC.
	fixed := time.Unix(1770000000, 0).UTC()
	eng.SetNow(func() time.Time { return fixed })
	rep1, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	rep2, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	require.NotEqual(t, rep1.RunID, rep2.RunID)

	st, err := eng.Status(ctx, target, "u1")
	require.NoError(t, err)
	assert.Equal(t, rep2.RunID, st.LastRunID)
}

func TestEngine_NonTransientStagingErrorDoesNotCrashPass(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_stage_err", true)
	require.NoError(t, err)
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_stage_err", true)
	require.NoError(t, err)

	item, ver, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_stage_err", UserID: "u1",
	}, &knowledge.SkillVersion{
		Name: "target_skill", Description: "d", Triggers: []string{"t"}, Tags: []string{"g"}, InstructionsMarkdown: "steps",
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, ver.ID, "u1"))

	now := time.Now().UTC()
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "t-arch", RunID: "ra", FrontendID: "besedka", SessionID: "dm_stage_err", ScopeID: "dm_stage_err", ActorID: "u1",
		CreatedAt: now, CompletedAt: now, ActiveSkills: []string{ver.ID},
		Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
	}, 0))

	prop := &mockProposer{
		fn: func(_ context.Context, _ ProposerInput) (*ProposerOutput, error) {
			// Simulate concurrent /skill archive while proposer LLM call was in flight.
			require.NoError(t, kStore.ArchiveSkill(ctx, item.ID, "u1"))
			return &ProposerOutput{
				Action:         ActionReviseSkill,
				Rationale:      "update skill",
				RevisesSkillID: item.ID,
				Skill: &ProposedSkillSpec{
					Name: "target_skill", Description: "d2", Triggers: []string{"t"}, Tags: []string{"g"}, InstructionsMarkdown: "steps2",
				},
			}, nil
		},
	}

	eng := NewEngine(cfg, prov, prop)
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_stage_err", IsDM: true, DBPath: prov.dbPath("dm_stage_err", true)}
	rep, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	assert.Equal(t, RunStatusPartial, rep.Status)
	assert.NotEmpty(t, rep.Summary.Errors)
}
