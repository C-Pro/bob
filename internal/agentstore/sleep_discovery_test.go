package agentstore

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/trajectory"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMemoryStoreProvider_DiscoverSleepTargetsAndHelpers(t *testing.T) {
	tempDir := t.TempDir()
	cfg := &config.Config{DataDir: tempDir}
	memMgr := memory.NewManager(cfg, nil)
	defer func() { _ = memMgr.Close() }()

	provider := NewMemoryStoreProvider(memMgr, tempDir)
	ctx := context.Background()

	// 1. Townhall DB
	_, err := provider.GetStore(ctx, "townhall", false)
	require.NoError(t, err)

	// 2. Non-trivial canonical chat ID containing '/' and ':' stored via lossy sanitized filename
	canonicalDM := "dm:user/alice"
	tStore, err := provider.GetTrajectoryStore(ctx, canonicalDM, true)
	require.NoError(t, err)
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID:            "traj_canon_1",
		RunID:         "run_canon_1",
		FrontendID:    "besedka",
		SessionID:     canonicalDM,
		ScopeID:       canonicalDM,
		ActorID:       "alice",
		ExecutionKind: "interactive",
		PrivacyLevel:  "private",
		Generation:    1,
		Reward:        1.0,
		CreatedAt:     time.Now().UTC(),
		CompletedAt:   time.Now().UTC(),
	}, 0))

	// 3. CLI DB populated with knowledge_items only -> FrontendID="cli", ChatID="cli"
	cliKStore, err := provider.GetKnowledgeStore(ctx, "cli", true)
	require.NoError(t, err)
	_, _, err = cliKStore.ProposeMemory(ctx,
		&knowledge.KnowledgeItem{
			ChatID: "cli",
			UserID: "local",
		},
		&knowledge.MemoryVersion{
			Type:       knowledge.MemoryTypeFact,
			Content:    "User prefers dark theme",
			Confidence: 1.0,
			Provenance: knowledge.Provenance{
				ChatID:      "cli",
				UserID:      "local",
				ContentHash: "hash_cli_1",
			},
		},
	)
	require.NoError(t, err)

	// 4. Empty DB file -> MaintenanceOnly=true
	emptyPath := filepath.Join(tempDir, "dm_empty_only.db")
	require.NoError(t, os.WriteFile(emptyPath, nil, 0o600))

	// 5. Ambiguous colliding DB containing two distinct chat IDs -> MaintenanceOnly=true
	ambigStore, err := provider.GetKnowledgeStore(ctx, "a/b", true)
	require.NoError(t, err)
	_, _, err = ambigStore.ProposeMemory(ctx,
		&knowledge.KnowledgeItem{
			ChatID: "a/b",
			UserID: "user1",
		},
		&knowledge.MemoryVersion{
			Type:       knowledge.MemoryTypeFact,
			Content:    "First colliding chat",
			Confidence: 1.0,
			Provenance: knowledge.Provenance{
				ChatID:      "a/b",
				UserID:      "user1",
				ContentHash: "hash_ambig_1",
			},
		},
	)
	require.NoError(t, err)

	ambigDB, err := provider.GetRawDB(ctx, "a_b", true)
	require.NoError(t, err)
	require.NotNil(t, ambigDB)
	_, err = ambigDB.ExecContext(ctx, `
		INSERT INTO knowledge_items (id, chat_id, user_id, kind, status, created_at, updated_at)
		VALUES ('ki_2', 'a_b', 'user2', 'memory', 'active', 1, 1)
	`)
	require.NoError(t, err)

	// 5b. Corrupt non-SQLite DB file must be skipped without blocking healthy targets
	corruptPath := filepath.Join(tempDir, "dm_broken.db")
	require.NoError(t, os.WriteFile(corruptPath, []byte("not sqlite"), 0o600))

	// 6. PruneStaleEpisodes delegates cleanly without error on empty DB
	pruneRep, err := provider.PruneStaleEpisodes(ctx, canonicalDM, true, memory.EpisodePruneOptions{
		RetentionDays: 30,
		Now:           time.Now(),
	})
	require.NoError(t, err)
	require.NotNil(t, pruneRep)

	targets, err := provider.DiscoverSleepTargets(ctx)
	require.NoError(t, err)

	byPath := make(map[string][]SleepTargetInfo, len(targets))
	for _, tgt := range targets {
		base := filepath.Base(tgt.DBPath)
		byPath[base] = append(byPath[base], tgt)
	}

	require.Len(t, byPath["townhall.db"], 1)
	th := byPath["townhall.db"][0]
	assert.False(t, th.IsDM)
	assert.Equal(t, "townhall", th.ChatID)

	require.Len(t, byPath["dm_dm_user_alice.db"], 1)
	dmCanon := byPath["dm_dm_user_alice.db"][0]
	assert.True(t, dmCanon.IsDM)
	assert.False(t, dmCanon.MaintenanceOnly)
	assert.Equal(t, "besedka", dmCanon.FrontendID)
	assert.Equal(t, canonicalDM, dmCanon.ChatID)
	assert.Equal(t, []string{"alice"}, dmCanon.KnownActors)

	require.Len(t, byPath["dm_cli.db"], 1)
	dmCLI := byPath["dm_cli.db"][0]
	assert.True(t, dmCLI.IsDM)
	assert.False(t, dmCLI.MaintenanceOnly)
	assert.Equal(t, "cli", dmCLI.FrontendID)
	assert.Equal(t, "cli", dmCLI.ChatID)
	assert.Equal(t, []string{"local"}, dmCLI.KnownActors)

	require.Len(t, byPath["dm_empty_only.db"], 1)
	assert.True(t, byPath["dm_empty_only.db"][0].IsDM)
	assert.True(t, byPath["dm_empty_only.db"][0].MaintenanceOnly)

	assert.Empty(t, byPath["dm_broken.db"])

	dmAmbig := byPath["dm_a_b.db"]
	require.Len(t, dmAmbig, 2)
	var ambigChats []string
	for _, entry := range dmAmbig {
		assert.True(t, entry.IsDM)
		assert.True(t, entry.MaintenanceOnly)
		assert.Equal(t, []string{"user1", "user2"}, entry.KnownActors)
		ambigChats = append(ambigChats, entry.ChatID)
	}
	assert.ElementsMatch(t, []string{"a/b", "a_b"}, ambigChats)
}
