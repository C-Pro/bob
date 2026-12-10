package bootstrap

import (
	"context"
	"testing"
	"time"

	"bob/internal/agentapi"
	"bob/internal/knowledge"
	"bob/internal/sleep"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRuntime_SleepWiringAndAdapter(t *testing.T) {
	ctx := context.Background()

	// 1. SleepEnabled=true fails loudly when proposer model/key are invalid.
	badCfg := testConfig(t)
	badCfg.OpenAIAPIKey = ""
	badCfg.SleepEnabled = true
	badCfg.SleepCron = "0 3 * * *"
	_, err := New(badCfg, Options{})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "sleep proposer")

	// 2. SleepEnabled=true succeeds with valid proposer config and builds SleepEngine + Worker.
	cfg := testConfig(t)
	cfg.SleepEnabled = true
	cfg.SleepCron = "0 3 * * *"
	cfg.SleepChatTimeout = time.Minute
	cfg.SleepMaxTrajectoriesPerChat = 20
	cfg.SleepMaxProposerCallsPerPass = 5
	cfg.SleepMaxPendingProposalsPerChat = 5

	rt, err := New(cfg, Options{
		Frontends: map[string]agentapi.Frontend{"besedka": &dummyFrontend{}},
	})
	require.NoError(t, err)
	defer func() { _ = rt.Close() }()

	require.NotNil(t, rt.SleepAdapter)
	require.NotNil(t, rt.SleepEngine)

	// Seed a DM knowledge item and verify adapter DiscoverSleepTargets + Maintenance + Episode pruning work.
	kStore, err := rt.SleepAdapter.GetKnowledgeStore(ctx, "dm_alice", true)
	require.NoError(t, err)
	_, _, err = kStore.ProposeMemory(ctx,
		&knowledge.KnowledgeItem{ChatID: "dm_alice", UserID: "alice"},
		&knowledge.MemoryVersion{
			Type:       knowledge.MemoryTypeFact,
			Content:    "Prefers verbose diffs",
			Confidence: 1.0,
			Provenance: knowledge.Provenance{
				ChatID:      "dm_alice",
				UserID:      "alice",
				ContentHash: "hash_boot_1",
			},
		},
	)
	require.NoError(t, err)

	targets, err := rt.SleepAdapter.DiscoverSleepTargets(ctx)
	require.NoError(t, err)
	require.Len(t, targets, 1)
	assert.Equal(t, "besedka", targets[0].FrontendID)
	assert.Equal(t, "dm_alice", targets[0].ChatID)

	maint, err := rt.SleepAdapter.MaintainKnowledgeChat(ctx, "dm_alice", true, "", 10)
	require.NoError(t, err)
	assert.True(t, maint.EOF)

	epRep, err := rt.SleepAdapter.PruneStaleEpisodes(ctx, "dm_alice", true, sleep.EpisodePruneOptions{
		RetentionDays: 30,
		Now:           time.Now(),
	})
	require.NoError(t, err)
	assert.NotNil(t, epRep)

	worker, err := rt.NewSleepWorker(nil)
	require.NoError(t, err)
	require.NotNil(t, worker)

	worker.Start(ctx)
	worker.Stop()
}
