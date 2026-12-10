package sleep

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/llm"
	"bob/internal/memory"
	"bob/internal/trajectory"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
	openai "github.com/sashabaranov/go-openai"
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

func TestEngine_ProposedSkillBodyRedactedBeforePersistence(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_redact", true)
	require.NoError(t, err)
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_redact", true)
	require.NoError(t, err)

	now := time.Now().UTC()
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID: "t-redact-1", RunID: "r-redact", FrontendID: "besedka", SessionID: "dm_redact", ScopeID: "dm_redact", ActorID: "u1",
		CreatedAt: now, CompletedAt: now, Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
	}, 0))

	prop := &mockProposer{
		fn: func(context.Context, ProposerInput) (*ProposerOutput, error) {
			return &ProposerOutput{
				Action:    ActionCreateSkill,
				Rationale: "Saw PASSWORD=ratpass and postgres://u:ratdb@host/db",
				Skill: &ProposedSkillSpec{
					Name:                 "safe_db_connect",
					Description:          "Use postgres://app:descpass@db.internal/app",
					Triggers:             []string{"PASSWORD=trigpass", "connect db"},
					Tags:                 []string{"X-Api-Key: tagsecret"},
					InstructionsMarkdown: "Run `--password clipass` not xoxb-123456789012-1234567890123-slacktok\ncurl -H 'Authorization: Digest username=\"alice\", nonce=\"n1\", response=\"digestsec\"'\nAuthorization: AWS4-HMAC-SHA256 Credential=AKIA1/1, SignedHeaders=host;x-amz-date, Signature=aws4sec\n{'password': 'pysecret', \"client_secret\": 'mixsecret'}",
				},
			}, nil
		},
	}

	eng := NewEngine(cfg, prov, prop)
	rep, err := eng.RunChat(ctx, ChatTarget{FrontendID: "besedka", ChatID: "dm_redact", IsDM: true, DBPath: prov.dbPath("dm_redact", true)}, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	assert.Equal(t, 1, rep.SkillsProposed)

	items, err := kStore.ListItems(ctx, "dm_redact", knowledge.KindSkill, "pending")
	require.NoError(t, err)
	require.Len(t, items, 1)
	rawDB, err := prov.GetRawDB(ctx, "dm_redact", true)
	require.NoError(t, err)
	var verID string
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT id FROM skill_versions WHERE item_id = ? LIMIT 1", items[0].ID).Scan(&verID))
	ver, err := kStore.GetSkillVersion(ctx, verID)
	require.NoError(t, err)

	combined := ver.Description + "\n" + fmt.Sprint(ver.Triggers) + "\n" + fmt.Sprint(ver.Tags) + "\n" + ver.InstructionsMarkdown
	for _, secret := range []string{"descpass", "trigpass", "tagsecret", "clipass", "slacktok", "digestsec", "aws4sec", "pysecret", "mixsecret"} {
		assert.NotContains(t, combined, secret)
	}
}

func TestEngine_PendingCapSkipsProposerBeforeCalling(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()
	cfg.SleepMaxPendingProposalsPerChat = 1

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_precap", true)
	require.NoError(t, err)
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_precap", true)
	require.NoError(t, err)

	// Pre-populate pending proposal cap (1/1).
	_, _, err = kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_precap", UserID: "u1",
	}, &knowledge.SkillVersion{
		Name: "existing_pending", Description: "d", Triggers: []string{"t"}, Tags: []string{"ops"}, InstructionsMarkdown: "steps",
	})
	require.NoError(t, err)

	now := time.Now().UTC()
	for _, spec := range []struct{ id, tool string }{{"t-pre-1", "bash"}, {"t-pre-2", "web_search"}} {
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID: spec.id, RunID: "r-" + spec.id, FrontendID: "besedka", SessionID: "dm_precap", ScopeID: "dm_precap", ActorID: "u1",
			CreatedAt: now, CompletedAt: now,
			Steps:     []trajectory.Step{{Index: 0, Action: spec.tool, Observation: "err"}},
			Breakdown: trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 1, FailedToolCalls: 1},
		}, 0))
	}

	prop := &mockProposer{}
	eng := NewEngine(cfg, prov, prop)
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_precap", IsDM: true, DBPath: prov.dbPath("dm_precap", true)}

	// With cap already reached, ZERO proposer calls should be made.
	rep, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	assert.Equal(t, int32(0), prop.calls.Load())
	assert.Equal(t, 0, rep.ProposerCalls)
	assert.NotEmpty(t, rep.Summary.Notes)

	// Raise cap to 2 (1 slot free) -> only ONE proposer call for the two groups!
	cfg.SleepMaxPendingProposalsPerChat = 2
	prop = &mockProposer{
		fn: func(_ context.Context, input ProposerInput) (*ProposerOutput, error) {
			return &ProposerOutput{
				Action:    ActionCreateSkill,
				Rationale: "new skill",
				Skill: &ProposedSkillSpec{
					Name: "skill_" + input.Trajectories[0].Steps[0].Action, Description: "d", Triggers: []string{"t"}, Tags: []string{"ops"}, InstructionsMarkdown: "steps",
				},
			}, nil
		},
	}
	eng = NewEngine(cfg, prov, prop)
	rep2, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	assert.Equal(t, int32(1), prop.calls.Load())
	assert.Equal(t, 1, rep2.SkillsProposed)
}

func TestEngine_TransientErrorLeavesPendingAndRetryFailedResets(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	tStore, err := prov.GetTrajectoryStore(ctx, "dm_trans", true)
	require.NoError(t, err)
	now := time.Now().UTC()
	for _, id := range []string{"t-tr-1", "t-tr-2"} {
		tool := "bash"
		if id == "t-tr-2" {
			tool = "web_search"
		}
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID: id, RunID: "r-" + id, FrontendID: "besedka", SessionID: "dm_trans", ScopeID: "dm_trans", ActorID: "u1",
			CreatedAt: now, CompletedAt: now,
			Steps:     []trajectory.Step{{Index: 0, Action: tool, Observation: "err"}},
			Breakdown: trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 1, FailedToolCalls: 1},
		}, 0))
	}

	// 1. Transient errors (429 / TimeoutError / ErrTransientProposer) across 4 runs never increment attempts, and defer subsequent groups.
	transientErrors := []error{
		fmt.Errorf("rate limited: %w", &openai.APIError{HTTPStatusCode: http.StatusTooManyRequests, Message: "429"}),
		&llm.TimeoutError{Kind: llm.TimeoutKindRequest, Limit: time.Second},
		fmt.Errorf("upstream down: %w", ErrTransientProposer),
		fmt.Errorf("server 503: %w", &openai.APIError{HTTPStatusCode: http.StatusServiceUnavailable, Message: "503"}),
	}
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_trans", IsDM: true, DBPath: prov.dbPath("dm_trans", true)}
	for _, tErr := range transientErrors {
		curErr := tErr
		prop := &mockProposer{
			fn: func(context.Context, ProposerInput) (*ProposerOutput, error) {
				return nil, curErr
			},
		}
		rep, err := NewEngine(cfg, prov, prop).RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
		assert.Equal(t, RunStatusPartial, rep.Status)
		assert.Equal(t, int32(1), prop.calls.Load(), "transient error should stop calling remaining groups in pass")
	}

	rawDB, err := prov.GetRawDB(ctx, "dm_trans", true)
	require.NoError(t, err)
	for _, id := range []string{"t-tr-1", "t-tr-2"} {
		var attempts int
		var status string
		require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT consolidation_attempts, consolidation_status FROM agent_trajectories WHERE id = ?", id).Scan(&attempts, &status))
		assert.Equal(t, 0, attempts)
		assert.Equal(t, "pending", status)
	}

	// 2. Permanent non-transient errors dead-letter after 3 attempts, surfaced via Status.FailedCount, and reset via RetryFailed.
	permProp := &mockProposer{
		fn: func(context.Context, ProposerInput) (*ProposerOutput, error) {
			return nil, errors.New("malformed JSON payload")
		},
	}
	eng := NewEngine(cfg, prov, permProp)
	for i := 0; i < 3; i++ {
		_, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
	}

	st, err := eng.Status(ctx, target, "u1")
	require.NoError(t, err)
	assert.Equal(t, 0, st.UnconsolidatedCount)
	assert.Equal(t, 2, st.FailedCount)

	// RetryFailed resets failed trajectories so a healthy proposer consolidates them.
	healthyProp := &mockProposer{
		fn: func(context.Context, ProposerInput) (*ProposerOutput, error) {
			return &ProposerOutput{Action: ActionNone, Rationale: "transient user mistake"}, nil
		},
	}
	repRetry, err := NewEngine(cfg, prov, healthyProp).RunChat(ctx, target, RunOptions{ActorID: "u1", RetryFailed: true})
	require.NoError(t, err)
	assert.Equal(t, 2, repRetry.TrajectoriesConsol)

	stAfter, err := eng.Status(ctx, target, "u1")
	require.NoError(t, err)
	assert.Equal(t, 0, stAfter.FailedCount)
	assert.Equal(t, 0, stAfter.UnconsolidatedCount)
}

func TestEngine_LowSignalNotStarvedByBlockedHighSignal(t *testing.T) {
	ctx := context.Background()
	now := time.Now().UTC()

	seedBacklog := func(t *testing.T, prov *testTargetProvider, chatID string, highCount, lowCount int) {
		t.Helper()
		tStore, err := prov.GetTrajectoryStore(ctx, chatID, true)
		require.NoError(t, err)
		for i := 0; i < highCount; i++ {
			require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
				ID: fmt.Sprintf("hi-%s-%d", chatID, i), RunID: fmt.Sprintf("rh-%d", i),
				FrontendID: "besedka", SessionID: chatID, ScopeID: chatID, ActorID: "u1", PrivacyLevel: "private",
				CreatedAt: now.Add(-time.Duration(i) * time.Second), CompletedAt: now.Add(-time.Duration(i) * time.Second),
				Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
			}, 0))
		}
		for i := 0; i < lowCount; i++ {
			require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
				ID: fmt.Sprintf("lo-%s-%d", chatID, i), RunID: fmt.Sprintf("rl-%d", i),
				FrontendID: "besedka", SessionID: chatID, ScopeID: chatID, ActorID: "u1", PrivacyLevel: "private",
				CreatedAt: now.Add(-time.Duration(i) * time.Second), CompletedAt: now.Add(-time.Duration(i) * time.Second),
				Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 0},
			}, 0))
		}
	}

	t.Run("nil_proposer_rescues_low_signal", func(t *testing.T) {
		prov := newTestTargetProvider(t)
		seedBacklog(t, prov, "dm_starve_nil", 25, 5)
		cfg := config.Defaults()
		cfg.SleepMaxTrajectoriesPerChat = 20
		target := ChatTarget{FrontendID: "besedka", ChatID: "dm_starve_nil", IsDM: true, DBPath: prov.dbPath("dm_starve_nil", true)}

		rep, err := NewEngine(cfg, prov, nil).RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
		assert.LessOrEqual(t, rep.TrajectoriesScanned, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 20, rep.TrajectoriesScanned)
		assert.Equal(t, 5, rep.TrajectoriesSkipped)

		st, err := NewEngine(cfg, prov, nil).Status(ctx, target, "u1")
		require.NoError(t, err)
		assert.Equal(t, 25, st.UnconsolidatedCount)
	})

	t.Run("cross_origin_denied_rescues_low_signal_and_warns_status", func(t *testing.T) {
		prov := newTestTargetProvider(t)
		seedBacklog(t, prov, "dm_starve_xo", 25, 5)
		cfg := config.Defaults()
		cfg.OpenAIBaseURL = "https://primary.example.com/v1/"
		cfg.OpenAIAPIKey = "primary-key"
		cfg.SleepProposerBaseURL = "http://127.0.0.1:8099/v1"
		cfg.SleepProposerAllowUnauthenticated = true
		cfg.SleepProposerAllowCrossOriginPrivate = false
		cfg.SleepProposerModel = "local-proposer"
		cfg.SleepMaxTrajectoriesPerChat = 20

		prop, err := NewLLMProposer(cfg, nil)
		require.NoError(t, err)
		eng := NewEngine(cfg, prov, prop)
		target := ChatTarget{FrontendID: "besedka", ChatID: "dm_starve_xo", IsDM: true, DBPath: prov.dbPath("dm_starve_xo", true)}

		rep, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
		assert.LessOrEqual(t, rep.TrajectoriesScanned, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 20, rep.TrajectoriesScanned)
		assert.Equal(t, 5, rep.TrajectoriesSkipped)

		st, err := eng.Status(ctx, target, "u1")
		require.NoError(t, err)
		assert.NotEmpty(t, st.Warnings)
		assert.Equal(t, 25, st.UnconsolidatedCount)
	})

	t.Run("pending_cap_full_rescues_low_signal", func(t *testing.T) {
		prov := newTestTargetProvider(t)
		seedBacklog(t, prov, "dm_starve_cap", 25, 5)
		kStore, err := prov.GetKnowledgeStore(ctx, "dm_starve_cap", true)
		require.NoError(t, err)
		_, _, err = kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{ChatID: "dm_starve_cap", UserID: "u1"}, &knowledge.SkillVersion{
			Name: "cap_skill", Description: "d", Triggers: []string{"t"}, Tags: []string{"ops"}, InstructionsMarkdown: "steps",
		})
		require.NoError(t, err)

		cfg := config.Defaults()
		cfg.SleepMaxTrajectoriesPerChat = 20
		cfg.SleepMaxPendingProposalsPerChat = 1
		prop := &mockProposer{}
		target := ChatTarget{FrontendID: "besedka", ChatID: "dm_starve_cap", IsDM: true, DBPath: prov.dbPath("dm_starve_cap", true)}

		rep, err := NewEngine(cfg, prov, prop).RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
		assert.Equal(t, int32(0), prop.calls.Load())
		assert.LessOrEqual(t, rep.TrajectoriesScanned, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 20, rep.TrajectoriesScanned)
		assert.Equal(t, 5, rep.TrajectoriesSkipped)
	})

	t.Run("progressing_high_signal_backlog_still_drains_low_signal_within_budget", func(t *testing.T) {
		prov := newTestTargetProvider(t)
		tStore, err := prov.GetTrajectoryStore(ctx, "dm_starve_prog", true)
		require.NoError(t, err)
		for i := 0; i < 25; i++ {
			require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
				ID: fmt.Sprintf("hi-prog-%d", i), RunID: fmt.Sprintf("rhp-%d", i),
				FrontendID: "besedka", SessionID: "dm_starve_prog", ScopeID: "dm_starve_prog", ActorID: "u1", PrivacyLevel: "private",
				CreatedAt: now.Add(-time.Duration(i) * time.Second), CompletedAt: now.Add(-time.Duration(i) * time.Second),
				Steps:     []trajectory.Step{{Index: 0, Action: fmt.Sprintf("tool_%02d", i), Observation: "err"}},
				Breakdown: trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 1, FailedToolCalls: 1},
			}, 0))
		}
		for i := 0; i < 10; i++ {
			require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
				ID: fmt.Sprintf("lo-prog-%d", i), RunID: fmt.Sprintf("rlp-%d", i),
				FrontendID: "besedka", SessionID: "dm_starve_prog", ScopeID: "dm_starve_prog", ActorID: "u1", PrivacyLevel: "private",
				CreatedAt: now.Add(-time.Duration(i) * time.Second), CompletedAt: now.Add(-time.Duration(i) * time.Second),
				Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 0},
			}, 0))
		}

		cfg := config.Defaults()
		cfg.SleepMaxTrajectoriesPerChat = 20
		cfg.SleepMaxProposerCallsPerPass = 1
		prop := &mockProposer{}
		eng := NewEngine(cfg, prov, prop)
		target := ChatTarget{FrontendID: "besedka", ChatID: "dm_starve_prog", IsDM: true, DBPath: prov.dbPath("dm_starve_prog", true)}

		dryRep, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1", DryRun: true})
		require.NoError(t, err)
		assert.Equal(t, 20, dryRep.TrajectoriesScanned)
		assert.Equal(t, 5, dryRep.TrajectoriesSkipped)

		rep1, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
		assert.LessOrEqual(t, rep1.TrajectoriesScanned, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 20, rep1.TrajectoriesScanned)
		assert.Equal(t, 5, rep1.TrajectoriesSkipped)
		assert.Equal(t, 1, rep1.TrajectoriesConsol)

		// Replenish high-signal work so high-signal queue stays >= 25 on pass 2.
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID: "hi-prog-replenish", RunID: "rhp-repl",
			FrontendID: "besedka", SessionID: "dm_starve_prog", ScopeID: "dm_starve_prog", ActorID: "u1", PrivacyLevel: "private",
			CreatedAt: now.Add(time.Second), CompletedAt: now.Add(time.Second),
			Steps:     []trajectory.Step{{Index: 0, Action: "tool_replenish", Observation: "err"}},
			Breakdown: trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 1, FailedToolCalls: 1},
		}, 0))

		rep2, err := eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
		require.NoError(t, err)
		assert.LessOrEqual(t, rep2.TrajectoriesScanned, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 20, rep2.TrajectoriesScanned)
		assert.Equal(t, 5, rep2.TrajectoriesSkipped)
		assert.Equal(t, 1, rep2.TrajectoriesConsol)

		// All 10 low-signal trajectories should now be drained without starving behind high-signal work.
		remLow, err := tStore.ListUnconsolidated(ctx, trajectory.ListUnconsolidatedOptions{
			FrontendID: "besedka", ScopeID: "dm_starve_prog", ActorID: "u1", OnlyLowSignal: true, Limit: 20,
		})
		require.NoError(t, err)
		assert.Empty(t, remLow)
	})
}

func TestEngine_ReapsStaleRunningRunsAndStatusDetectsOrphan(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()

	rawDB, err := prov.GetRawDB(ctx, "dm_orphan", true)
	require.NoError(t, err)
	require.NoError(t, EnsureSleepSchema(ctx, rawDB))

	fixed := time.Unix(1770001000, 0).UTC()
	_, err = rawDB.ExecContext(ctx, `
		INSERT INTO sleep_runs (id, frontend_id, chat_id, actor_id, trigger, status, started_at)
		VALUES ('run_orphan_1', 'besedka', 'dm_orphan', 'u1', 'scheduled', 'running', ?)
	`, fixed.Unix()-600)
	require.NoError(t, err)

	eng := NewEngine(cfg, prov, &mockProposer{})
	eng.SetNow(func() time.Time { return fixed })
	target := ChatTarget{FrontendID: "besedka", ChatID: "dm_orphan", IsDM: true, DBPath: prov.dbPath("dm_orphan", true)}

	// With active unexpired lease, Status still reports running.
	chatKey := ChatLeaseKey("besedka", "dm_orphan", true)
	acq, err := AcquireClaim(ctx, rawDB, chatKey, "active_worker", 5*time.Minute, fixed.Unix())
	require.NoError(t, err)
	require.True(t, acq)

	stActive, err := eng.Status(ctx, target, "u1")
	require.NoError(t, err)
	assert.Equal(t, RunStatusRunning, stActive.LastRunStatus)

	// After lease expires, Status reports failed immediately without waiting for another run.
	eng.SetNow(func() time.Time { return fixed.Add(10 * time.Minute) })
	stExpired, err := eng.Status(ctx, target, "u1")
	require.NoError(t, err)
	assert.Equal(t, RunStatusFailed, stExpired.LastRunStatus)
	assert.Equal(t, "interrupted or lease lost", stExpired.LastRunError)

	// Next RunChat reaps the stale running row permanently in SQLite.
	_, err = eng.RunChat(ctx, target, RunOptions{ActorID: "u1"})
	require.NoError(t, err)

	var dbStatus, dbErr string
	var finishedAt int64
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT status, COALESCE(finished_at, 0), error FROM sleep_runs WHERE id = 'run_orphan_1'").Scan(&dbStatus, &finishedAt, &dbErr))
	assert.Equal(t, RunStatusFailed, dbStatus)
	assert.Equal(t, fixed.Add(10*time.Minute).Unix(), finishedAt)
	assert.Equal(t, "interrupted or lease lost", dbErr)
}

func TestEngine_HistoryRetentionPrunesExpiredWithoutBreakingActiveProvenance(t *testing.T) {
	ctx := context.Background()
	prov := newTestTargetProvider(t)
	cfg := config.Defaults()
	cfg.SleepHistoryRetentionDays = 30

	rawDB, err := prov.GetRawDB(ctx, "dm_hist_prune", true)
	require.NoError(t, err)
	require.NoError(t, EnsureSleepSchema(ctx, rawDB))
	kStore, err := prov.GetKnowledgeStore(ctx, "dm_hist_prune", true)
	require.NoError(t, err)
	tStore, err := prov.GetTrajectoryStore(ctx, "dm_hist_prune", true)
	require.NoError(t, err)

	now := time.Unix(1775000000, 0).UTC()
	oldUnix := now.AddDate(0, 0, -45).Unix()

	// Seed consolidated and unconsolidated trajectories.
	for _, id := range []string{"t-old-done", "t-old-rej", "t-old-unmarked"} {
		require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
			ID: id, RunID: "r-" + id, FrontendID: "besedka", SessionID: "dm_hist_prune", ScopeID: "dm_hist_prune", ActorID: "u1",
			CreatedAt: now, CompletedAt: now, Breakdown: trajectory.EvalBreakdown{FSMFailed: true},
		}, 0))
	}
	require.NoError(t, tStore.MarkConsolidated(ctx, "t-old-done", 1, trajectory.ConsolidationStatusConsolidated, now))
	require.NoError(t, tStore.MarkConsolidated(ctx, "t-old-rej", 1, trajectory.ConsolidationStatusConsolidated, now))

	// Create one rejected skill and one approved (active) skill.
	_, rejVer, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{ChatID: "dm_hist_prune", UserID: "u1"}, &knowledge.SkillVersion{
		Name: "rejected_old_skill", Description: "d", Triggers: []string{"t"}, Tags: []string{"ops"}, InstructionsMarkdown: "s",
	})
	require.NoError(t, err)
	require.NoError(t, kStore.RejectVersion(ctx, rejVer.ID, "u1"))

	_, appVer, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{ChatID: "dm_hist_prune", UserID: "u1"}, &knowledge.SkillVersion{
		Name: "active_old_skill", Description: "d", Triggers: []string{"t"}, Tags: []string{"ops"}, InstructionsMarkdown: "s",
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, appVer.ID, "u1"))

	// Insert 4 old runs and matching old proposals.
	for _, r := range []struct {
		runID, propID, opKey, itemID, verID, action, trajID string
	}{
		{"srun_none", "sprop_none", "op_none", "", "", ActionNone, "t-old-done"},
		{"srun_rej", "sprop_rej", "op_rej", rejVer.ItemID, rejVer.ID, ActionCreateSkill, "t-old-rej"},
		{"srun_app", "sprop_app", "op_app", appVer.ItemID, appVer.ID, ActionCreateSkill, "t-old-done"},
		{"srun_unmarked", "sprop_unmarked", "op_unmarked", "", "", ActionNone, "t-old-unmarked"},
	} {
		_, err = rawDB.ExecContext(ctx, `
			INSERT INTO sleep_runs (id, frontend_id, chat_id, actor_id, trigger, status, started_at, finished_at)
			VALUES (?, 'besedka', 'dm_hist_prune', 'u1', 'scheduled', 'completed', ?, ?)
		`, r.runID, oldUnix, oldUnix+10)
		require.NoError(t, err)
		_, err = rawDB.ExecContext(ctx, `
			INSERT INTO sleep_proposals (id, op_key, sleep_run_id, frontend_id, chat_id, actor_id, kind, item_id, version_id, action, source_trajectories_json, composite_hash, rationale, created_at)
			VALUES (?, ?, ?, 'besedka', 'dm_hist_prune', 'u1', 'skill', ?, ?, ?, '[]', '', 'old', ?)
		`, r.propID, r.opKey, r.runID, r.itemID, r.verID, r.action, oldUnix)
		require.NoError(t, err)
	}
	// Note sleep_proposal_sources PK is (trajectory_id, revision), so use distinct sources.
	for _, s := range []struct{ propID, trajID string }{
		{"sprop_none", "t-old-done"},
		{"sprop_rej", "t-old-rej"},
		{"sprop_unmarked", "t-old-unmarked"},
	} {
		_, err = rawDB.ExecContext(ctx, `
			INSERT INTO sleep_proposal_sources (proposal_id, trajectory_id, revision)
			VALUES (?, ?, 1)
		`, s.propID, s.trajID)
		require.NoError(t, err)
	}

	eng := NewEngine(cfg, prov, &mockProposer{})
	eng.SetNow(func() time.Time { return now })
	rep, err := eng.RunChat(ctx, ChatTarget{
		FrontendID: "besedka", ChatID: "dm_hist_prune", IsDM: true,
		DBPath: prov.dbPath("dm_hist_prune", true), KnownActors: []string{"u1"},
	}, RunOptions{ActorID: "u1"})
	require.NoError(t, err)
	assert.Equal(t, 2, rep.Summary.ProposalsPruned)
	assert.Equal(t, 2, rep.Summary.RunsPruned)
	assert.Equal(t, 1, rep.TrajectoriesConsol, "unmarked proposal source must be protected from pre-pruning and recovered")

	// Rejected & old action=none proposals + runs are gone.
	var cnt int
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT COUNT(*) FROM sleep_proposals WHERE id IN ('sprop_none', 'sprop_rej')").Scan(&cnt))
	assert.Equal(t, 0, cnt)
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT COUNT(*) FROM sleep_runs WHERE id IN ('srun_none', 'srun_rej')").Scan(&cnt))
	assert.Equal(t, 0, cnt)

	// Active skill provenance & its parent run remain intact for /skill show.
	provInfo, ok, err := LookupProposalProvenance(ctx, rawDB, appVer.ID)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, "sprop_app", provInfo.ProposalID)
	require.NoError(t, rawDB.QueryRowContext(ctx, "SELECT COUNT(*) FROM sleep_runs WHERE id = 'srun_app'").Scan(&cnt))
	assert.Equal(t, 1, cnt)
}
