package gateway

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"bob/internal/knowledge"
	"bob/internal/models"
	"bob/internal/sleep"
	"bob/internal/trajectory"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGateway_SleepCommandsAndSkillProvenance(t *testing.T) {
	gw, kStore, receivedMsgs, cleanup := setupKnowledgeTestGateway(t)
	defer cleanup()

	ctx := context.Background()

	// Drain initial greeting/startup frames
	for len(receivedMsgs) > 0 {
		<-receivedMsgs
	}

	// Seed unconsolidated failure trajectory for owner user_alice in dm_user_alice.
	tStore, err := gw.storeProvider.GetTrajectoryStore(ctx, "dm_user_alice", true)
	require.NoError(t, err)
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID:            "traj_gw_1",
		RunID:         "run_gw_1",
		FrontendID:    "besedka",
		SessionID:     "dm_user_alice",
		ScopeID:       "dm_user_alice",
		ActorID:       "user_alice",
		ExecutionKind: "interactive",
		PrivacyLevel:  "private",
		Generation:    1,
		Reward:        -1.0,
		Breakdown:     trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 2, FailedToolCalls: 1},
		Steps: []trajectory.Step{{
			Index:       0,
			Action:      "bash",
			Observation: "exit status 1",
		}},
		CreatedAt:   time.Now().UTC(),
		CompletedAt: time.Now().UTC(),
	}, 0))

	// Seed a skill version and sleep_proposals provenance record to verify /skill show lookup.
	_, ver, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_user_alice",
		UserID: "user_alice",
	}, &knowledge.SkillVersion{
		Name:                 "gw_skill",
		Description:          "Verify gateway command paths",
		InstructionsMarkdown: "Inspect error before retrying.",
	})
	require.NoError(t, err)

	rawDB, err := gw.storeProvider.GetRawDB(ctx, "dm_user_alice", true)
	require.NoError(t, err)
	require.NoError(t, sleep.EnsureSleepSchema(ctx, rawDB))
	srcBytes, err := json.Marshal([]sleep.SourceRef{{ID: "traj_gw_1", Revision: 1}})
	require.NoError(t, err)
	_, err = rawDB.ExecContext(ctx, `
		INSERT INTO sleep_runs (id, frontend_id, chat_id, actor_id, trigger, status, started_at)
		VALUES ('srun_gw', 'besedka', 'dm_user_alice', 'user_alice', 'command', 'completed', 100)
	`)
	require.NoError(t, err)
	_, err = rawDB.ExecContext(ctx, `
		INSERT INTO sleep_proposals (id, op_key, sleep_run_id, frontend_id, chat_id, actor_id, kind, item_id, version_id, action, source_trajectories_json, composite_hash, rationale, created_at)
		VALUES ('sprop_gw_1', 'op_gw_1', 'srun_gw', 'besedka', 'dm_user_alice', 'user_alice', 'skill', ?, ?, 'create_skill', ?, 'chash', 'Repeated bash failure requires pre-check.', 100)
	`, ver.ItemID, ver.ID, string(srcBytes))
	require.NoError(t, err)

	recvReply := func() models.ClientMessage {
		select {
		case msg := <-receivedMsgs:
			return msg
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for gateway reply")
			return models.ClientMessage{}
		}
	}

	// 1. Townhall /sleep rejected as DM-only (both mentioned and unmentioned bare command).
	require.NoError(t, gw.ProcessMessage(ctx, models.Message{
		Seq:     1,
		ChatID:  "townhall",
		UserID:  "user_alice",
		Content: "@bot /sleep status",
	}))
	reply := recvReply()
	assert.Contains(t, reply.Content, "only available in private Direct Messages")

	require.NoError(t, gw.ProcessMessage(ctx, models.Message{
		Seq:     11,
		ChatID:  "townhall",
		UserID:  "user_alice",
		Content: "/sleep status",
	}))
	reply = recvReply()
	assert.Contains(t, reply.Content, "only available in private Direct Messages")

	// 2. Unauthorized actor in dm_user_alice rejected.
	require.NoError(t, gw.ProcessMessage(ctx, models.Message{
		Seq:     2,
		ChatID:  "dm_user_alice",
		UserID:  "user_eve",
		Content: "/sleep status",
	}))
	reply = recvReply()
	assert.Contains(t, reply.Content, "only the owner of this DM")

	// 3. Authorized owner /sleep status works and reports unconsolidated count.
	require.NoError(t, gw.ProcessMessage(ctx, models.Message{
		Seq:     3,
		ChatID:  "dm_user_alice",
		UserID:  "user_alice",
		Content: "/sleep status",
	}))
	reply = recvReply()
	assert.Contains(t, reply.Content, "Unconsolidated Trajectories:** 1")

	// 4. Authorized owner /sleep run --dry-run executes read-only preview.
	require.NoError(t, gw.ProcessMessage(ctx, models.Message{
		Seq:     4,
		ChatID:  "dm_user_alice",
		UserID:  "user_alice",
		Content: "/sleep run --dry-run",
	}))
	reply = recvReply()
	assert.Contains(t, reply.Content, "Sleep Dry-Run Summary")
	assert.Contains(t, reply.Content, "scanned 1")

	// 5. /skill show renders sleep provenance for sleep-staged version.
	require.NoError(t, gw.ProcessMessage(ctx, models.Message{
		Seq:     5,
		ChatID:  "dm_user_alice",
		UserID:  "user_alice",
		Content: "/skill show " + ver.ID,
	}))
	reply = recvReply()
	assert.Contains(t, reply.Content, "sprop_gw_1")
	assert.Contains(t, reply.Content, "traj_gw_1@1")
	assert.Contains(t, reply.Content, "Repeated bash failure requires pre-check.")
}
