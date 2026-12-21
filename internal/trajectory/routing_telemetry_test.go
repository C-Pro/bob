package trajectory

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMakeModelRouteEvent_DeterministicStepIDAndValidation(t *testing.T) {
	_, err := MakeModelRouteEvent("t1", "r1", 1, 1, ModelRoutePayload{
		DispatchSeq: 0,
		Phase:       "loop",
		Attempt:     1,
		TargetTier:  "tier1",
		Reason:      "default",
		Outcome:     "succeeded",
	})
	require.ErrorContains(t, err, "dispatch_seq must be positive")

	ev1, err := MakeModelRouteEvent("t1", "r1", 1, 2, ModelRoutePayload{
		DispatchSeq:  3,
		Phase:        "repair",
		Attempt:      2,
		FromTier:     "tier1",
		TargetTier:   "tier2",
		SelectedTier: "tier2",
		Model:        "qwen4-teacher",
		Reason:       "escalate_malformed_output",
		Outcome:      "succeeded",
		LatencyMS:    42,
	})
	require.NoError(t, err)
	assert.Equal(t, EventTypeModelRoute, ev1.EventType)
	assert.Equal(t, "repair", ev1.Phase)
	assert.Equal(t, 2, ev1.Attempt)
	assert.Equal(t, "route_repair_a2_seq3", ev1.StepID)

	ev2, err := MakeModelRouteEvent("t1", "r1", 1, 2, ModelRoutePayload{
		DispatchSeq:  3,
		Phase:        "repair",
		Attempt:      2,
		FromTier:     "tier1",
		TargetTier:   "tier2",
		SelectedTier: "tier2",
		Model:        "qwen4-teacher",
		Reason:       "escalate_malformed_output",
		Outcome:      "succeeded",
		LatencyMS:    42,
	})
	require.NoError(t, err)
	assert.Equal(t, ev1.StepID, ev2.StepID)
	assert.Equal(t, string(ev1.Payload), string(ev2.Payload))
}

func TestStore_ReconcileAndExportRoutingTelemetry(t *testing.T) {
	_, store := setupTestDB(t)

	ctx := context.Background()
	trajID := "run_route_test_1"
	runID := trajID

	startEv, err := MakeTurnStartEvent(trajID, runID, 1, TurnStartPayload{
		RunID:          runID,
		FrontendID:     "besedka",
		SessionID:      "townhall",
		ScopeID:        "townhall",
		ActorID:        "alice",
		Model:          "qwen4-local",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		Input:          "help me debug",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, startEv))

	// Generation 1: tier1 failed -> escalated to tier2 (attempted, failed) -> blocked compaction route.
	// Insert out of dispatch_seq order to prove ordering uses dispatch_seq, not phase/attempt/timestamp.
	routeGen1Seq2, err := MakeModelRouteEvent(trajID, runID, 1, 0, ModelRoutePayload{
		DispatchSeq:  2,
		Phase:        "loop",
		Attempt:      2,
		FromTier:     "tier1",
		TargetTier:   "tier2",
		SelectedTier: "tier2",
		Model:        "qwen4-teacher",
		Reason:       "escalate_provider_error",
		Outcome:      "failed",
		ErrorClass:   "http_5xx",
		LatencyMS:    120,
	})
	require.NoError(t, err)
	routeGen1Seq1, err := MakeModelRouteEvent(trajID, runID, 1, 0, ModelRoutePayload{
		DispatchSeq:  1,
		Phase:        "loop",
		Attempt:      1,
		FromTier:     "tier1",
		TargetTier:   "tier1",
		SelectedTier: "tier1",
		Model:        "qwen4-local",
		AdapterID:    "lora-v1",
		Reason:       "default",
		Outcome:      "failed",
		ErrorClass:   "http_429",
		LatencyMS:    30,
	})
	require.NoError(t, err)
	routeBlocked, err := MakeModelRouteEvent(trajID, runID, 1, 1, ModelRoutePayload{
		DispatchSeq: 3,
		Phase:       "synthesis",
		Attempt:     1,
		FromTier:    "tier1",
		TargetTier:  "tier2",
		Reason:      "privacy_denied",
		Outcome:     "denied",
		ErrorClass:  "route_denied",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, routeGen1Seq2))
	require.NoError(t, store.RecordEvent(ctx, routeGen1Seq1))
	require.NoError(t, store.RecordEvent(ctx, routeBlocked))

	// Replaying identical route event must be idempotent.
	require.NoError(t, store.RecordEvent(ctx, routeGen1Seq1))

	// Generation 2 (volatile fallback): completes cleanly on tier1.
	routeGen2, err := MakeModelRouteEvent(trajID, runID, 2, 1, ModelRoutePayload{
		DispatchSeq:  4,
		Phase:        "synthesis",
		Attempt:      1,
		FromTier:     "tier1",
		TargetTier:   "tier1",
		SelectedTier: "tier1",
		Model:        "qwen4-local",
		AdapterID:    "lora-v1",
		Reason:       "privacy_fallback_primary",
		Outcome:      "succeeded",
		LatencyMS:    50,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, routeGen2))

	respGen2, err := MakeLLMResponseEventWithMeta(trajID, runID, 2, 1, "synthesis", "resp_gen2_synth", 1, LLMResponsePayload{
		Content:   "final answer from primary",
		Tier:      "tier1",
		Model:     "qwen4-local",
		AdapterID: "lora-v1",
	})
	require.NoError(t, err)
	// A compaction response after synthesis must NOT overwrite final_* actor attribution.
	respCompact, err := MakeLLMResponseEventWithMeta(trajID, runID, 2, 1, "compaction", "resp_gen2_compact", 1, LLMResponsePayload{
		Content: "compacted summary",
		Tier:    "tier1",
		Model:   "compact-only-model",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, respGen2))
	require.NoError(t, store.RecordEvent(ctx, respCompact))

	termEv, err := MakeTurnTerminalEvent(trajID, runID, 2, TurnTerminalPayload{
		Generation: 2,
		Reason:     "completed",
		Failed:     false,
		FinalReply: "final answer from primary",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, termEv))

	require.NoError(t, store.ReconcileTerminalRuns(ctx))

	traj, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	require.NotNil(t, traj)

	assert.Equal(t, "qwen4-local", traj.Model, "originally requested model must be preserved")
	assert.Equal(t, "tier1", traj.InitialTier)
	assert.Equal(t, "tier1", traj.FinalTier)
	assert.Equal(t, "qwen4-local", traj.FinalModel)
	assert.Equal(t, "lora-v1", traj.FinalAdapterID)
	assert.Equal(t, 1, traj.EscalationCount)
	assert.Equal(t, "escalate_provider_error", traj.EscalationReason)
	assert.True(t, traj.EscalationBlocked)
	require.Len(t, traj.RoutingHistory, 4)
	assert.Equal(t, []int{1, 2, 3, 4}, []int{
		traj.RoutingHistory[0].DispatchSeq,
		traj.RoutingHistory[1].DispatchSeq,
		traj.RoutingHistory[2].DispatchSeq,
		traj.RoutingHistory[3].DispatchSeq,
	})
	assert.Equal(t, "failed", traj.RoutingHistory[1].Outcome)
	assert.Equal(t, "denied", traj.RoutingHistory[2].Outcome)

	// Feedback update must preserve all routing fields across revision bump.
	_, err = store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:    "fb_1",
		FrontendID:   "besedka",
		SessionID:    "townhall",
		ScopeID:      "townhall",
		ActorID:      "alice",
		TrajectoryID: trajID,
		Rating:       1.0,
		Note:         "good",
	})
	require.NoError(t, err)

	afterFB, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, traj.Revision+1, afterFB.Revision)
	assert.Equal(t, traj.InitialTier, afterFB.InitialTier)
	assert.Equal(t, traj.FinalTier, afterFB.FinalTier)
	assert.Equal(t, traj.FinalModel, afterFB.FinalModel)
	assert.Equal(t, traj.FinalAdapterID, afterFB.FinalAdapterID)
	assert.Equal(t, traj.EscalationCount, afterFB.EscalationCount)
	assert.Equal(t, traj.EscalationReason, afterFB.EscalationReason)
	assert.Equal(t, traj.EscalationBlocked, afterFB.EscalationBlocked)
	assert.Equal(t, traj.RoutingHistory, afterFB.RoutingHistory)

	// substantive equality detects routing changes.
	mutated := *afterFB
	mutated.EscalationBlocked = false
	assert.False(t, trajectoriesSubstantivelyEqual(afterFB, &mutated))
	mutated2 := *afterFB
	mutated2.RoutingHistory = append([]ModelRoutePayload(nil), afterFB.RoutingHistory...)
	mutated2.RoutingHistory[0].Outcome = "succeeded"
	assert.False(t, trajectoriesSubstantivelyEqual(afterFB, &mutated2))

	// JSON export round-trip preserves all routing fields cleanly.
	raw, err := json.Marshal(afterFB)
	require.NoError(t, err)
	var decoded Trajectory
	require.NoError(t, json.Unmarshal(raw, &decoded))
	assert.Equal(t, afterFB.RoutingHistory, decoded.RoutingHistory)
	assert.Equal(t, afterFB.FinalAdapterID, decoded.FinalAdapterID)
	assert.True(t, decoded.EscalationBlocked)

	// Verify BuildTrajectoryProjectionWithRouting is strict (response-only) and idempotent.
	projectedNoResp := BuildTrajectoryProjectionWithRouting(
		TurnStartPayload{RunID: runID, Model: "qwen4-local", PrivacyLevel: "public", ExportApproved: true, Generation: 1},
		TurnTerminalPayload{Generation: 2, Reason: "completed", FinalReply: "final answer from primary"},
		nil,
		"final answer from primary",
		0,
		afterFB.RoutingHistory,
		nil,
	)
	assert.Equal(t, "qwen4-local", projectedNoResp.Model)
	assert.Equal(t, "tier1", projectedNoResp.InitialTier)
	assert.Empty(t, projectedNoResp.FinalTier, "must not infer final_tier from route without actor response")
	assert.Empty(t, projectedNoResp.FinalModel)
	assert.Empty(t, projectedNoResp.FinalAdapterID)
	assert.Equal(t, 1, projectedNoResp.EscalationCount)
	assert.True(t, projectedNoResp.EscalationBlocked)

	// Reapplying ApplyRoutingProjection is idempotent and picks latest response by dispatch_seq across attempt resets.
	responses := []ActorResponseMeta{
		{Phase: "synthesis", Payload: LLMResponsePayload{DispatchSeq: 5, Content: "synth", Tier: "tier2", Model: "qwen4-teacher"}},
		{Phase: "repair", Payload: LLMResponsePayload{DispatchSeq: 4, Content: "repair", Tier: "tier1", Model: "qwen4-local", AdapterID: "lora-v1"}},
	}
	ApplyRoutingProjection(projectedNoResp, afterFB.RoutingHistory, responses)
	ApplyRoutingProjection(projectedNoResp, afterFB.RoutingHistory, responses)
	assert.Equal(t, 1, projectedNoResp.EscalationCount)
	assert.Equal(t, "tier2", projectedNoResp.FinalTier)
	assert.Equal(t, "qwen4-teacher", projectedNoResp.FinalModel)
	assert.Empty(t, projectedNoResp.FinalAdapterID)

	// Blocked initial tier2 before any tier1 dispatch must not set InitialTier to blocked target.
	var blockedFirst Trajectory
	ApplyRoutingProjection(&blockedFirst, []ModelRoutePayload{
		{DispatchSeq: 1, Phase: "loop", Attempt: 1, TargetTier: "tier2", Reason: "privacy_denied", Outcome: "denied"},
		{DispatchSeq: 2, Phase: "loop", Attempt: 1, TargetTier: "tier1", SelectedTier: "tier1", Model: "qwen4-local", Outcome: "succeeded"},
	}, nil)
	assert.Equal(t, "tier1", blockedFirst.InitialTier)
	assert.True(t, blockedFirst.EscalationBlocked)

	// Verify Exporter.Put uploads JSON containing routing fields.
	uploader := newMockUploader()
	exp := NewExporter(ExporterConfig{
		Prefix:       "trajectories/",
		AllowPrivate: false,
	}, nil, uploader)
	require.NoError(t, exp.flushStore(ctx, store, time.Now().UTC().Add(time.Hour)))
	require.NotEmpty(t, uploader.uploads)
	var exported Trajectory
	for _, body := range uploader.uploads {
		require.NoError(t, json.Unmarshal(body, &exported))
	}
	assert.Equal(t, afterFB.RoutingHistory, exported.RoutingHistory)
	assert.Equal(t, "qwen4-local", exported.Model)
	assert.Equal(t, "escalate_provider_error", exported.EscalationReason)

	// Pre-dispatch pending intent + final outcome must count as 1 escalation, not 2;
	// a standalone pending intent (crash before outcome) still counts as 1.
	var withIntent Trajectory
	ApplyRoutingProjection(&withIntent, []ModelRoutePayload{
		{DispatchSeq: 1, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "pending"},
		{DispatchSeq: 2, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "succeeded"},
	}, nil)
	assert.Equal(t, 1, withIntent.EscalationCount)

	var crashIntent Trajectory
	ApplyRoutingProjection(&crashIntent, []ModelRoutePayload{
		{DispatchSeq: 1, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "pending"},
	}, nil)
	assert.Equal(t, 1, crashIntent.EscalationCount)

	// Orphaned pending escalation followed by a sticky tier2->tier2 retry must still count as 1.
	var orphanedThenRetry Trajectory
	ApplyRoutingProjection(&orphanedThenRetry, []ModelRoutePayload{
		{DispatchSeq: 1, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "pending"},
		{DispatchSeq: 2, Phase: "loop", Attempt: 1, FromTier: "tier2", TargetTier: "tier2", SelectedTier: "tier2", Reason: "sticky_escalated", Outcome: "succeeded"},
	}, nil)
	assert.Equal(t, 1, orphanedThenRetry.EscalationCount)

	// One outcome must only supersede its nearest preceding matching pending intent (not two).
	var twoPendingOneOutcome Trajectory
	ApplyRoutingProjection(&twoPendingOneOutcome, []ModelRoutePayload{
		{DispatchSeq: 1, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "pending"},
		{DispatchSeq: 2, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "pending"},
		{DispatchSeq: 3, Phase: "loop", Attempt: 1, FromTier: "tier1", TargetTier: "tier2", SelectedTier: "tier2", Reason: "escalate_provider_error", Outcome: "succeeded"},
	}, nil)
	assert.Equal(t, 2, twoPendingOneOutcome.EscalationCount)
}
