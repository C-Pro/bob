package main

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/memory"
	"bob/internal/trajectory"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRunSleepCLI_DryRunChatFilterAndGraphPrune(t *testing.T) {
	ctx := context.Background()
	dataDir := t.TempDir()

	cfg := config.Defaults()
	cfg.DataDir = dataDir
	cfg.BesedkaURL = ""
	cfg.BesedkaAPIKey = ""
	cfg.OpenAIAPIKey = ""
	cfg.SleepCron = "0 3 * * *"
	cfg.SleepChatTimeout = time.Minute

	// Seed a DM DB with a trajectory without configuring Besedka or OpenAI credentials.
	memMgr := memory.NewManager(cfg, nil)
	cdb, err := memMgr.GetDB(ctx, "dm_alice", true)
	require.NoError(t, err)
	tStore, err := trajectory.NewStore(cdb.SQL())
	require.NoError(t, err)
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID:            "traj_agent_cli_1",
		RunID:         "run_agent_cli_1",
		FrontendID:    "besedka",
		SessionID:     "dm_alice",
		ScopeID:       "dm_alice",
		ActorID:       "alice",
		ExecutionKind: "interactive",
		PrivacyLevel:  "private",
		Generation:    1,
		Reward:        -1.0,
		Breakdown:     trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 1, FailedToolCalls: 1},
		Steps:         []trajectory.Step{{Index: 0, Action: "bash", Observation: "err"}},
		CreatedAt:     time.Now().UTC(),
		CompletedAt:   time.Now().UTC(),
	}, 0))
	require.NoError(t, memMgr.Close())

	// 1. Dry-run + -sleep-prune-graph + -sleep-chat works with zero writes and no Besedka/LLM config.
	var stdout bytes.Buffer
	err = runSleepCLI(ctx, cfg, nil, sleepCLIOptions{
		DryRun:     true,
		ChatFilter: "dm_alice",
		PruneGraph: true,
	}, &stdout)
	require.NoError(t, err)

	var out sleepCLIOutput
	require.NoError(t, json.Unmarshal(stdout.Bytes(), &out))
	assert.True(t, out.DryRun)
	assert.Equal(t, 1, out.Targets)
	require.Len(t, out.Reports, 1)
	assert.True(t, out.Reports[0].DryRun)
	assert.Equal(t, 1, out.Reports[0].TrajectoriesScanned)
	assert.Contains(t, out.Notes, "graph prune skipped in strict read-only dry-run")
	assert.Empty(t, out.GraphPruned)

	// Verify sleep_runs table was NOT created during strict read-only dry-run.
	memMgr2 := memory.NewManager(cfg, nil)
	cdb2, err := memMgr2.GetDB(ctx, "dm_alice", true)
	require.NoError(t, err)
	var sleepTableCount int
	require.NoError(t, cdb2.SQL().QueryRowContext(ctx, "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='sleep_runs'").Scan(&sleepTableCount))
	assert.Equal(t, 0, sleepTableCount)
	require.NoError(t, memMgr2.Close())

	// 2. Non-existent -sleep-chat filter fails cleanly.
	stdout.Reset()
	err = runSleepCLI(ctx, cfg, nil, sleepCLIOptions{
		DryRun:     true,
		ChatFilter: "dm_missing",
	}, &stdout)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no sleep target found")

	// 3. Opt-in live -sleep-prune-graph executes cleanly without requiring LLM key.
	stdout.Reset()
	err = runSleepCLI(ctx, cfg, nil, sleepCLIOptions{
		ChatFilter: "dm_alice",
		PruneGraph: true,
	}, &stdout)
	require.NoError(t, err)
	out = sleepCLIOutput{}
	require.NoError(t, json.Unmarshal(stdout.Bytes(), &out))
	require.NotNil(t, out.GraphPruned["dm_alice"])
}
