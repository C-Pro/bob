package sleep_test

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"bob/internal/agentapi"
	"bob/internal/agentstore"
	"bob/internal/bootstrap"
	"bob/internal/commands"
	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/sleep"
	"bob/internal/trajectory"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type integrationProposer struct {
	calls int
	fn    func(ctx context.Context, input sleep.ProposerInput) (*sleep.ProposerOutput, error)
}

func (p *integrationProposer) Propose(ctx context.Context, input sleep.ProposerInput) (*sleep.ProposerOutput, error) {
	p.calls++
	return p.fn(ctx, input)
}

func TestPhase2_EndToEndSleepLifecycle_RealSQLiteAndCortexDB(t *testing.T) {
	ctx := context.Background()
	dataDir := t.TempDir()

	cfg := config.Defaults()
	cfg.DataDir = dataDir
	cfg.EmbeddingModel = "none"
	cfg.SleepMaxTrajectoriesPerChat = 20
	cfg.SleepMaxProposerCallsPerPass = 5
	cfg.SleepMaxPendingProposalsPerChat = 5
	cfg.SleepEpisodeRetentionDays = 90
	cfg.SleepChatTimeout = time.Minute

	memMgr := memory.NewManager(cfg, nil)
	defer func() { require.NoError(t, memMgr.Close()) }()

	sp := agentstore.NewMemoryStoreProvider(memMgr, dataDir)
	adapter := bootstrap.NewSleepTargetAdapter(sp)

	const (
		frontendID = "besedka"
		chatID     = "dm_alice"
		actorID    = "alice"
	)

	// 1. Store raw conversation chunks + watermark in SQLite/CortexDB and capture baseline counts.
	nowUnix := time.Now().Unix()
	require.NoError(t, memMgr.IndexMessages(ctx, chatID, true, []memory.MessageToStore{
		{Seq: 1, Timestamp: nowUnix - 120, ChatID: chatID, UserID: actorID, SenderName: "Alice", Role: "user", Content: "Deploy the release script."},
		{Seq: 2, Timestamp: nowUnix - 110, ChatID: chatID, UserID: "bot", SenderName: "Bob", Role: "assistant", Content: "Running release script now."},
	}))

	rawDB, err := sp.GetRawDB(ctx, chatID, true)
	require.NoError(t, err)

	var chunkCountBefore, watermarkSeqBefore int64
	require.NoError(t, rawDB.QueryRowContext(ctx, `SELECT COUNT(*) FROM messages WHERE id LIKE 'chunk_%'`).Scan(&chunkCountBefore))
	require.GreaterOrEqual(t, chunkCountBefore, int64(1))
	require.NoError(t, rawDB.QueryRowContext(ctx, `SELECT last_indexed_seq FROM watermark WHERE id = 1`).Scan(&watermarkSeqBefore))
	require.Equal(t, int64(2), watermarkSeqBefore)

	// 2. Seed an active skill and a failure trajectory referencing it, then record /bad feedback.
	kStore, err := sp.GetKnowledgeStore(ctx, chatID, true)
	require.NoError(t, err)
	indexer, err := sp.GetKnowledgeIndexer(ctx, chatID, true)
	require.NoError(t, err)

	skillItem, baseSkillVer, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: chatID,
		UserID: actorID,
	}, &knowledge.SkillVersion{
		Name:                 "release_deploy",
		Description:          "Run release deployment steps",
		Triggers:             []string{"deploy release"},
		Tags:                 []string{"ops"},
		InstructionsMarkdown: "Execute ./scripts/release.sh.",
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, baseSkillVer.ID, actorID))
	require.NoError(t, indexer.IndexVersion(ctx, baseSkillVer.ID))

	tStore, err := sp.GetTrajectoryStore(ctx, chatID, true)
	require.NoError(t, err)
	exitTwo := 2
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID:            "traj_e2e_1",
		RunID:         "run_e2e_1",
		FrontendID:    frontendID,
		SessionID:     chatID,
		ScopeID:       chatID,
		ActorID:       actorID,
		ExecutionKind: "interactive",
		PrivacyLevel:  "private",
		Generation:    1,
		ActiveSkills:  []string{baseSkillVer.ID},
		Reward:        -0.5,
		Breakdown:     trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 2, FailedToolCalls: 1},
		Steps: []trajectory.Step{{
			Index:       0,
			Iteration:   1,
			Thought:     "Invoke release script",
			Action:      "bash",
			ActionArgs:  json.RawMessage(`{"cmd":"./scripts/release.sh"}`),
			Observation: "missing ENV_TARGET; exited 2",
			ExitCode:    &exitTwo,
		}},
		CreatedAt:   time.Now().UTC().Add(-time.Minute),
		CompletedAt: time.Now().UTC(),
	}, 0))

	fbHandler := commands.NewFeedbackHandler(sp)
	fbRes, err := fbHandler.Handle(ctx, commands.Request{
		MessageID: "besedka:dm_alice:99",
		Session: agentapi.SessionRef{
			FrontendID: frontendID,
			SessionID:  chatID,
			ScopeID:    chatID,
			IsDM:       true,
		},
		Actor:    agentapi.Actor{ID: actorID},
		IsDirect: true,
		Command:  "bad",
		Args:     []string{"Always check ENV_TARGET before calling release.sh"},
	})
	require.NoError(t, err)
	assert.Contains(t, fbRes.Reply, "Feedback recorded")

	bumped, err := tStore.Get(ctx, "traj_e2e_1")
	require.NoError(t, err)
	require.Equal(t, 2, bumped.Revision)

	// 3. Run Sleep Engine -> proposes revision for release_deploy citing traj_e2e_1@2.
	prop := &integrationProposer{
		fn: func(_ context.Context, input sleep.ProposerInput) (*sleep.ProposerOutput, error) {
			require.NotNil(t, input.HistoricalSkill)
			assert.Equal(t, baseSkillVer.ID, input.HistoricalSkill.ID)
			require.Len(t, input.Trajectories, 1)
			assert.Equal(t, 2, input.Trajectories[0].Revision)
			return &sleep.ProposerOutput{
				Action:         sleep.ActionReviseSkill,
				Rationale:      "Release script failed with exit code 2 without ENV_TARGET verification.",
				RevisesSkillID: skillItem.ID,
				Skill: &sleep.ProposedSkillSpec{
					Name:                 "release_deploy",
					Description:          "Verify ENV_TARGET and run release deployment steps",
					Triggers:             []string{"deploy release"},
					Tags:                 []string{"ops"},
					InstructionsMarkdown: "Verify ENV_TARGET is non-empty, then execute ./scripts/release.sh.",
				},
			}, nil
		},
	}

	engine := sleep.NewEngine(cfg, adapter, prop)
	targets, err := adapter.DiscoverSleepTargets(ctx)
	require.NoError(t, err)
	var target sleep.ChatTarget
	for _, tgt := range targets {
		if tgt.ChatID == chatID {
			target = tgt
			break
		}
	}
	require.Equal(t, frontendID, target.FrontendID)
	require.False(t, target.MaintenanceOnly)

	run1, err := engine.RunChat(ctx, target, sleep.RunOptions{Trigger: sleep.TriggerCLI})
	require.NoError(t, err)
	assert.Equal(t, 1, prop.calls)
	assert.Equal(t, 1, run1.SkillRevisionsProposed)
	assert.Equal(t, 1, run1.TrajectoriesConsol)

	// 4. Inspect staged revision via /skill show and verify sleep provenance appears.
	rev2ID := knowledge.FormatVersionID(skillItem.ID, 2)
	allowOwner := commands.AuthorizerFunc(func(context.Context, agentapi.SessionRef, agentapi.Actor, string, string) error {
		return nil
	})
	skillHandler := commands.NewSkillHandler(kStore, indexer, allowOwner, "bot")
	skillHandler.SetSleepProvenanceLookup(commands.SleepProvenanceLookupFunc(func(lookupCtx context.Context, versionID string) (*commands.SleepProposalProvenance, bool, error) {
		db, dbErr := sp.GetRawDB(lookupCtx, chatID, true)
		if dbErr != nil {
			return nil, false, dbErr
		}
		p, ok, pErr := sleep.LookupProposalProvenance(lookupCtx, db, versionID)
		if pErr != nil || !ok || p == nil {
			return nil, ok, pErr
		}
		out := &commands.SleepProposalProvenance{
			ProposalID: p.ProposalID,
			SleepRunID: p.SleepRunID,
			Action:     p.Action,
			Rationale:  p.Rationale,
			CreatedAt:  p.CreatedAt,
		}
		for _, src := range p.SourceTrajectories {
			out.SourceTrajectories = append(out.SourceTrajectories, commands.SleepSourceRef{
				ID:       src.ID,
				Revision: src.Revision,
			})
		}
		return out, true, nil
	}))

	cmdSess := agentapi.SessionRef{FrontendID: frontendID, SessionID: chatID, ScopeID: chatID, IsDM: true}
	showRes, err := skillHandler.Handle(ctx, commands.Request{
		Session:    cmdSess,
		Actor:      agentapi.Actor{ID: actorID},
		IsDirect:   true,
		Command:    "skill",
		Subcommand: "show",
		Args:       []string{rev2ID},
	})
	require.NoError(t, err)
	assert.Contains(t, showRes.Reply, "traj_e2e_1@2")
	assert.Contains(t, showRes.Reply, "ENV_TARGET verification")

	// 5. Approve revision via /skill approve -> active version updated cleanly.
	appRes, err := skillHandler.Handle(ctx, commands.Request{
		Session:    cmdSess,
		Actor:      agentapi.Actor{ID: actorID},
		IsDirect:   true,
		Command:    "skill",
		Subcommand: "approve",
		Args:       []string{rev2ID},
	})
	require.NoError(t, err)
	assert.Contains(t, appRes.Reply, "has been approved and activated")

	updatedSkill, err := kStore.GetItem(ctx, skillItem.ID)
	require.NoError(t, err)
	assert.Equal(t, rev2ID, updatedSkill.ActiveVersionID)

	// 6. Second sleep pass is a clean no-op with 0 additional proposer calls.
	run2, err := engine.RunChat(ctx, target, sleep.RunOptions{Trigger: sleep.TriggerCLI})
	require.NoError(t, err)
	assert.Equal(t, 1, prop.calls)
	assert.Equal(t, 0, run2.TrajectoriesScanned)
	assert.Equal(t, 0, run2.SkillsProposed)
	assert.Equal(t, 0, run2.SkillRevisionsProposed)

	// 7. Seed two TTL memories (future expiry when approved & indexed, then expired at sleep time).
	futureExp := time.Now().Unix() + 10
	memItemA, memVerA, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: chatID,
		UserID: actorID,
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "Temporary deploy lock held by build-42.",
		Confidence: 0.9,
		ExpiresAt:  &futureExp,
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, memVerA.ID, actorID))
	require.NoError(t, indexer.IndexVersion(ctx, memVerA.ID))

	memItemB, memVerB1, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: chatID,
		UserID: actorID,
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "Staging endpoint is old-host:8080.",
		Confidence: 0.9,
		ExpiresAt:  &futureExp,
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, memVerB1.ID, actorID))
	require.NoError(t, indexer.IndexVersion(ctx, memVerB1.ID))

	_, memVerB2, err := kStore.ProposeMemory(ctx, memItemB, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "Staging endpoint moved to new-host:8443.",
		Confidence: 0.95,
	})
	require.NoError(t, err)
	assert.Equal(t, knowledge.VersionStatusProposed, memVerB2.Status)

	// Confirm both versions are currently indexed in memory:global:dm_memories.
	cdb, err := memMgr.GetDB(ctx, chatID, true)
	require.NoError(t, err)
	preIndexed, _, _, err := knowledge.ListIndexedKnowledgeIDs(ctx, cdb.SQL(), "", 100)
	require.NoError(t, err)
	indexedSet := make(map[string]bool)
	for _, r := range preIndexed {
		if r.Namespace == knowledge.NamespaceMemories {
			indexedSet[r.VersionID] = true
		}
	}
	require.True(t, indexedSet[memVerA.ID])
	require.True(t, indexedSet[memVerB1.ID])

	// Advance engine clock past TTL expiry and run third sleep pass.
	engine.SetNow(func() time.Time { return time.Unix(futureExp+60, 0) })
	run3, err := engine.RunChat(ctx, target, sleep.RunOptions{Trigger: sleep.TriggerCLI})
	require.NoError(t, err)
	assert.Equal(t, 2, run3.MemoriesExpired)
	assert.GreaterOrEqual(t, run3.Summary.ReconciledIndex, 2)

	postIndexed, _, postEOF, err := knowledge.ListIndexedKnowledgeIDs(ctx, cdb.SQL(), "", 100)
	require.NoError(t, err)
	assert.True(t, postEOF)
	for _, r := range postIndexed {
		if r.Namespace == knowledge.NamespaceMemories {
			assert.NotEqual(t, memVerA.ID, r.VersionID)
			assert.NotEqual(t, memVerB1.ID, r.VersionID)
		}
	}

	gotA, err := kStore.GetItem(ctx, memItemA.ID)
	require.NoError(t, err)
	assert.Equal(t, knowledge.ItemStatusArchived, gotA.Status)

	gotB, err := kStore.GetItem(ctx, memItemB.ID)
	require.NoError(t, err)
	assert.Equal(t, knowledge.ItemStatusPending, gotB.Status)
	pendingMems, err := kStore.ListItems(ctx, chatID, knowledge.KindMemory, "pending")
	require.NoError(t, err)
	require.Len(t, pendingMems, 1)
	assert.Equal(t, memItemB.ID, pendingMems[0].ID)

	// 8. Raw conversation chunk_* and watermark rows MUST remain 100% intact.
	var chunkCountAfter, watermarkSeqAfter int64
	require.NoError(t, rawDB.QueryRowContext(ctx, `SELECT COUNT(*) FROM messages WHERE id LIKE 'chunk_%'`).Scan(&chunkCountAfter))
	require.NoError(t, rawDB.QueryRowContext(ctx, `SELECT last_indexed_seq FROM watermark WHERE id = 1`).Scan(&watermarkSeqAfter))
	assert.Equal(t, chunkCountBefore, chunkCountAfter)
	assert.Equal(t, watermarkSeqBefore, watermarkSeqAfter)
}
