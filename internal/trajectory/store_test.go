package trajectory

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func setupTestDB(t *testing.T) (*sql.DB, *SQLiteStore) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "test_trajectory.db")
	db, err := sql.Open("sqlite", "file:"+dbPath+"?_pragma=journal_mode(WAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(5000)")
	require.NoError(t, err)

	store, err := NewSQLiteStore(db, true)
	require.NoError(t, err)

	t.Cleanup(func() {
		_ = store.Close()
	})
	return db, store
}

func TestStore_RecordEventTx_AtomicAndConflict(t *testing.T) {
	db, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	runID := "run-1"

	// 1. Rollback test
	tx, err := db.BeginTx(ctx, nil)
	require.NoError(t, err)

	ev := &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    1,
		Phase:        "loop",
		StepID:       "step-1",
		Attempt:      1,
		EventType:    "tool_attempt",
		Payload:      json.RawMessage(`{"action":"web_search"}`),
	}
	err = store.RecordEventTx(ctx, tx, ev)
	require.NoError(t, err)
	require.NoError(t, tx.Rollback())

	var count int
	err = db.QueryRow("SELECT count(*) FROM agent_trajectory_events WHERE trajectory_id = ?", trajID).Scan(&count)
	require.NoError(t, err)
	assert.Equal(t, 0, count)

	// 2. Commit test
	tx2, err := db.BeginTx(ctx, nil)
	require.NoError(t, err)
	err = store.RecordEventTx(ctx, tx2, ev)
	require.NoError(t, err)
	require.NoError(t, tx2.Commit())

	err = db.QueryRow("SELECT count(*) FROM agent_trajectory_events WHERE trajectory_id = ?", trajID).Scan(&count)
	require.NoError(t, err)
	assert.Equal(t, 1, count)

	// 3. Replay with identical payload: should be idempotent no-op
	tx3, err := db.BeginTx(ctx, nil)
	require.NoError(t, err)
	err = store.RecordEventTx(ctx, tx3, ev)
	require.NoError(t, err)
	require.NoError(t, tx3.Commit())

	// 4. Replay with conflicting payload: should return error
	conflictingEv := *ev
	conflictingEv.Payload = json.RawMessage(`{"action":"web_search_modified"}`)
	tx4, err := db.BeginTx(ctx, nil)
	require.NoError(t, err)
	err = store.RecordEventTx(ctx, tx4, &conflictingEv)
	assert.ErrorContains(t, err, "conflict")
	_ = tx4.Rollback()
}

func TestStore_InsertStaged_InitialAndStaleFinalizer(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC()

	traj := &Trajectory{
		ID:             trajID,
		RunID:          "run-100",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "user-1",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     2,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "What is the weather?",
		FinalOutput:    "It is sunny.",
		Breakdown: EvalBreakdown{
			TotalToolCalls:      1,
			SuccessfulToolCalls: 1,
			TerminationReason:   "completed",
		},
	}

	// 1. Initial insert
	err := store.InsertStaged(ctx, traj, 15*time.Minute)
	require.NoError(t, err)

	stored, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, trajID, stored.ID)
	assert.Equal(t, 1, stored.Revision)
	assert.Equal(t, 2, stored.Generation)
	assert.InDelta(t, 0.40, stored.Reward, 0.0001)

	// 2. Stale finalizer arrives with Generation 1 (should be rejected as no-op)
	stale := &Trajectory{
		ID:             trajID,
		RunID:          "run-100",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "user-1",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1, // older!
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "What is the weather?",
		FinalOutput:    "STALE ERROR",
		Breakdown: EvalBreakdown{
			FSMFailed:         true,
			TerminationReason: "fsm_failed",
		},
	}
	err = store.InsertStaged(ctx, stale, 15*time.Minute)
	require.NoError(t, err)

	afterStale, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, "It is sunny.", afterStale.FinalOutput) // unmolested
	assert.Equal(t, 2, afterStale.Generation)
	assert.Equal(t, 1, afterStale.Revision)
}

func TestStore_InsertStaged_ChangedStepsBumpsRevision(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC()

	exitZero := 0
	exitOne := 1

	traj := &Trajectory{
		ID:             trajID,
		RunID:          "run-1",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "user-1",
		Model:          "gemini",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Hello",
		FinalOutput:    "Hi there",
		Steps: []Step{
			{Index: 0, Action: "ping", ExitCode: &exitZero, Observation: "pong"},
		},
		Breakdown: EvalBreakdown{
			TotalToolCalls:      1,
			SuccessfulToolCalls: 1,
			TerminationReason:   "completed",
		},
	}

	require.NoError(t, store.InsertStaged(ctx, traj, 15*time.Minute))
	firstGet, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 1, firstGet.Revision)

	// Same number of steps, but step content/exitCode changed -> must bump revision to 2
	changedTraj := *traj
	changedTraj.Steps = []Step{
		{Index: 0, Action: "ping", ExitCode: &exitOne, Observation: "error: timeout"},
	}
	changedTraj.Breakdown.SuccessfulToolCalls = 0
	changedTraj.Breakdown.FailedToolCalls = 1

	require.NoError(t, store.InsertStaged(ctx, &changedTraj, 15*time.Minute))
	secondGet, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 2, secondGet.Revision)
	assert.Equal(t, "error: timeout", secondGet.Steps[0].Observation)
}

func TestStore_InsertStaged_FallbackAfterExport(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC()

	// 1. Initial execution outcome (e.g. FSM failed, Generation 1)
	initial := &Trajectory{
		ID:             trajID,
		RunID:          "run-fail",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "user-1",
		Model:          "gemini",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Calculate 2+2",
		FinalOutput:    "Tool execution failed",
		Breakdown: EvalBreakdown{
			TotalToolCalls:      1,
			SuccessfulToolCalls: 0,
			FailedToolCalls:     1,
			FSMFailed:           true,
			TerminationReason:   "fsm_failed",
		},
	}
	require.NoError(t, store.InsertStaged(ctx, initial, 15*time.Minute))

	// 2. User feedback arrives while staged
	feedbackReq := FeedbackRequest{
		MessageID:  "msg-fb-1",
		FrontendID: "besedka",
		SessionID:  "chat-1",
		ScopeID:    "townhall",
		ActorID:    "user-1",
		Rating:     -1.0,
		Note:       "It failed",
	}
	withFb, err := store.UpdateFeedback(ctx, feedbackReq)
	require.NoError(t, err)
	assert.Equal(t, 2, withFb.Revision)
	assert.True(t, withFb.Breakdown.HasUserFeedback)

	// 3. Exporter uploads revision 2
	require.NoError(t, store.MarkExported(ctx, trajID, 2, now))

	// 4. Fallback execution finishes (Generation 2) with successful direct answer
	fallback := &Trajectory{
		ID:             trajID,
		RunID:          "run-fail",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "user-1",
		Model:          "gemini",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     2,
		CreatedAt:      now,
		CompletedAt:    time.Now().UTC(),
		UserInput:      "Calculate 2+2",
		FinalOutput:    "2 + 2 = 4 (fallback answer)",
		Breakdown: EvalBreakdown{
			TotalToolCalls:    0,
			FSMFailed:         false,
			TerminationReason: "completed",
		},
	}
	require.NoError(t, store.InsertStaged(ctx, fallback, 15*time.Minute))

	// 5. Verify feedback survives (-1.0), revision is 3, status is staged
	res, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 3, res.Revision)
	assert.True(t, res.Breakdown.HasUserFeedback)
	assert.Equal(t, -1.0, res.Breakdown.UserFeedback)
	assert.Equal(t, "2 + 2 = 4 (fallback answer)", res.FinalOutput)

	// Check staged in DB
	ready, err := store.ListReadyForExport(ctx, time.Now().UTC().Add(20*time.Minute), ListExportOptions{Limit: 10})
	require.NoError(t, err)
	require.Len(t, ready, 1)
	assert.Equal(t, 3, ready[0].Revision)
}

func TestStore_UpdateFeedback_ScopeAndActorAuthorization(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC()

	traj := &Trajectory{
		ID:             trajID,
		RunID:          "run-2",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "alice",
		Model:          "gemini",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Help me",
		FinalOutput:    "Here is help",
		Breakdown: EvalBreakdown{
			TotalToolCalls:    0,
			TerminationReason: "completed",
		},
	}
	require.NoError(t, store.InsertStaged(ctx, traj, 15*time.Minute))

	// 1. Cross-scope attack (different scope): should be rejected
	reqCrossScope := FeedbackRequest{
		MessageID:    "msg-cross-scope",
		FrontendID:   "besedka",
		SessionID:    "chat-1",
		ScopeID:      "wrong-channel",
		ActorID:      "alice",
		TrajectoryID: trajID,
		Rating:       1.0,
	}
	_, err := store.UpdateFeedback(ctx, reqCrossScope)
	assert.ErrorIs(t, err, ErrUnauthorized)

	// 2. Cross-actor unauthorized rating: should be rejected
	reqCrossActor := FeedbackRequest{
		MessageID:    "msg-cross-actor",
		FrontendID:   "besedka",
		SessionID:    "chat-1",
		ScopeID:      "townhall",
		ActorID:      "mallory",
		TrajectoryID: trajID,
		Rating:       -1.0,
	}
	_, err = store.UpdateFeedback(ctx, reqCrossActor)
	assert.ErrorIs(t, err, ErrUnauthorized)

	// 3. Valid feedback from alice
	reqValid := FeedbackRequest{
		MessageID:    "msg-valid-1",
		FrontendID:   "besedka",
		SessionID:    "chat-1",
		ScopeID:      "townhall",
		ActorID:      "alice",
		TrajectoryID: trajID,
		Rating:       1.0,
	}
	res, err := store.UpdateFeedback(ctx, reqValid)
	require.NoError(t, err)
	assert.Equal(t, 2, res.Revision)
}

func TestStore_MarkExported_FeedbackRaceSequence(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC()

	traj := &Trajectory{
		ID:             trajID,
		RunID:          "run-race",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "alice",
		Model:          "gemini",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Test race",
		FinalOutput:    "Response",
		Breakdown: EvalBreakdown{
			TotalToolCalls:    0,
			TerminationReason: "completed",
		},
	}
	require.NoError(t, store.InsertStaged(ctx, traj, 0))

	// Step 1: Exporter reads ready list, fetches revision 1
	ready, err := store.ListReadyForExport(ctx, now.Add(1*time.Minute), ListExportOptions{Limit: 10})
	require.NoError(t, err)
	require.Len(t, ready, 1)
	assert.Equal(t, 1, ready[0].Revision)

	// Step 2: User submits feedback while exporter is uploading revision 1
	// This bumps revision to 2 in DB
	_, err = store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:    "msg-race-fb",
		FrontendID:   "besedka",
		SessionID:    "chat-1",
		ScopeID:      "townhall",
		ActorID:      "alice",
		TrajectoryID: trajID,
		Rating:       1.0,
	})
	require.NoError(t, err)

	// Step 3: Exporter finishes upload of revision 1 and calls MarkExported(id, 1)
	err = store.MarkExported(ctx, trajID, 1, now)
	require.NoError(t, err)

	// Step 4: Verify status REMAINS 'staged' because revision in DB is 2!
	// And exported_revision became 1.
	stored, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 2, stored.Revision)

	readyAfter, err := store.ListReadyForExport(ctx, time.Now().UTC().Add(5*time.Minute), ListExportOptions{Limit: 10})
	require.NoError(t, err)
	require.Len(t, readyAfter, 1)
	assert.Equal(t, 2, readyAfter[0].Revision)

	// Step 5: Exporter uploads revision 2 and acknowledges MarkExported(id, 2)
	err = store.MarkExported(ctx, trajID, 2, now)
	require.NoError(t, err)

	// Now it is fully exported
	readyFinal, err := store.ListReadyForExport(ctx, time.Now().UTC().Add(10*time.Minute), ListExportOptions{Limit: 10})
	require.NoError(t, err)
	assert.Empty(t, readyFinal)
}

func TestStore_ReconcileTerminalRuns(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	runID := "run-reconcile"
	now := time.Now().UTC()

	// 1. Record turn_start event
	startPayload, err := json.Marshal(TurnStartPayload{
		RunID:          runID,
		FrontendID:     "besedka",
		SessionID:      "chat-reconcile",
		ScopeID:        "townhall",
		ActorID:        "bob_user",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		Input:          "Recover me",
		TaskState:      "task context",
	})
	require.NoError(t, err)

	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    0,
		Phase:        "start",
		EventType:    "turn_start",
		Payload:      startPayload,
		CreatedAt:    now,
	}))

	// 2. Running turn without terminal event: should NOT be reconciled yet
	require.NoError(t, store.ReconcileTerminalRuns(ctx))
	_, err = store.Get(ctx, trajID)
	assert.ErrorIs(t, err, ErrTrajectoryNotFound)

	// 3. Record tool attempt
	stepPayload, err := json.Marshal(Step{
		Index:       0,
		Action:      "search",
		Observation: "found 1 item",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    1,
		Phase:        "loop",
		EventType:    "tool_attempt",
		Payload:      stepPayload,
		CreatedAt:    now.Add(1 * time.Second),
	}))

	// 4. Record terminal event
	termPayload, err := json.Marshal(TurnTerminalPayload{
		Generation: 1,
		Reason:     "completed",
		Failed:     false,
		FinalReply: "Here is your recovery",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    1,
		Phase:        "terminal",
		EventType:    "turn_terminal",
		Payload:      termPayload,
		CreatedAt:    now.Add(2 * time.Second),
	}))

	// 5. Reconcile terminal runs: should materialize trajectory
	require.NoError(t, store.ReconcileTerminalRuns(ctx))

	reconciled, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, trajID, reconciled.ID)
	assert.Equal(t, "chat-reconcile", reconciled.SessionID)
	assert.Equal(t, "Recover me", reconciled.UserInput)
	assert.Equal(t, "Here is your recovery", reconciled.FinalOutput)
	assert.Len(t, reconciled.Steps, 1)
	assert.Equal(t, 1, reconciled.Revision)
	assert.Equal(t, 1, reconciled.Generation)
}

func TestStore_PruneExported_PreventsResurrection(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC().Add(-2 * time.Hour)

	traj := &Trajectory{
		ID:             trajID,
		RunID:          "run-prune",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "alice",
		Model:          "gemini",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Prune me",
		FinalOutput:    "Pruned response",
		Breakdown: EvalBreakdown{
			TotalToolCalls:    0,
			TerminationReason: "completed",
		},
	}
	require.NoError(t, store.InsertStaged(ctx, traj, 10*time.Minute))

	// Mark exported 1 hour ago
	require.NoError(t, store.MarkExported(ctx, trajID, 1, now.Add(30*time.Minute)))

	// Prune trajectories older than 30 minutes
	prunedCount, err := store.PruneExported(ctx, 30*time.Minute)
	require.NoError(t, err)
	assert.Equal(t, int64(1), prunedCount)

	// 1. Get returns ErrTrajectoryExpired
	_, err = store.Get(ctx, trajID)
	assert.ErrorIs(t, err, ErrTrajectoryExpired)

	// 2. Feedback returns ErrTrajectoryExpired
	_, err = store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:    "msg-late",
		FrontendID:   "besedka",
		SessionID:    "chat-1",
		ScopeID:      "townhall",
		ActorID:      "alice",
		TrajectoryID: trajID,
		Rating:       1.0,
	})
	assert.ErrorIs(t, err, ErrTrajectoryExpired)

	// 3. Late InsertStaged does not resurrect
	require.NoError(t, store.InsertStaged(ctx, traj, 10*time.Minute))
	_, err = store.Get(ctx, trajID)
	assert.ErrorIs(t, err, ErrTrajectoryExpired)

	// 4. ReconcileTerminalRuns does not resurrect
	require.NoError(t, store.ReconcileTerminalRuns(ctx))
	_, err = store.Get(ctx, trajID)
	assert.ErrorIs(t, err, ErrTrajectoryExpired)
}

func TestStore_ListReadyForExport_Privacy(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	now := time.Now().UTC()

	// 1. Public approved
	t1 := &Trajectory{
		ID:             "traj-pub",
		RunID:          "run-pub",
		FrontendID:     "besedka",
		SessionID:      "chat-1",
		ScopeID:        "townhall",
		ActorID:        "user-1",
		PrivacyLevel:   "public",
		ExportApproved: true,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Public prompt",
		FinalOutput:    "Public reply",
	}
	require.NoError(t, store.InsertStaged(ctx, t1, 0))

	// 2. Private approved
	t2 := &Trajectory{
		ID:             "traj-priv",
		RunID:          "run-priv",
		FrontendID:     "besedka",
		SessionID:      "chat-2",
		ScopeID:        "dm",
		ActorID:        "user-2",
		PrivacyLevel:   "private",
		ExportApproved: true,
		CreatedAt:      now,
		CompletedAt:    now,
		UserInput:      "Private prompt",
		FinalOutput:    "Private reply",
	}
	require.NoError(t, store.InsertStaged(ctx, t2, 0))

	// Query with AllowPrivate = false -> only public
	listPub, err := store.ListReadyForExport(ctx, now.Add(1*time.Minute), ListExportOptions{AllowPrivate: false})
	require.NoError(t, err)
	require.Len(t, listPub, 1)
	assert.Equal(t, "traj-pub", listPub[0].ID)

	// Query with AllowPrivate = true -> both public and private
	listAll, err := store.ListReadyForExport(ctx, now.Add(1*time.Minute), ListExportOptions{AllowPrivate: true})
	require.NoError(t, err)
	require.Len(t, listAll, 2)
}

func TestStore_ReconcileTerminalRuns_PreservesFeedbackAndIncrementsRevision(t *testing.T) {
	db, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	runID := "run-feedback-reconcile"
	now := time.Now().UTC()

	// 1. Record turn_start event
	startPayload, err := json.Marshal(TurnStartPayload{
		RunID:          runID,
		FrontendID:     "besedka",
		SessionID:      "chat-fb-rec",
		ScopeID:        "townhall",
		ActorID:        "user-fb",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		Input:          "Initial question",
		TaskState:      "task context",
	})
	require.NoError(t, err)

	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    0,
		Phase:        "start",
		EventType:    "turn_start",
		Payload:      startPayload,
		CreatedAt:    now,
	}))

	// 2. Record initial terminal event
	termPayload, err := json.Marshal(TurnTerminalPayload{
		Generation: 1,
		Reason:     "completed",
		Failed:     false,
		FinalReply: "Initial answer",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    1,
		Phase:        "terminal",
		EventType:    "turn_terminal",
		Payload:      termPayload,
		CreatedAt:    now.Add(1 * time.Second),
	}))

	// 3. Reconcile: creates revision 1
	require.NoError(t, store.ReconcileTerminalRuns(ctx))
	t1, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 1, t1.Revision)
	assert.False(t, t1.Breakdown.HasUserFeedback)

	// 4. User provides positive feedback via /good -> revision 2
	t2, err := store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:  "msg-fb-1",
		FrontendID: "besedka",
		SessionID:  "chat-fb-rec",
		ScopeID:    "townhall",
		ActorID:    "user-fb",
		Rating:     1.0,
		Note:       "Great response!",
	})
	require.NoError(t, err)
	assert.Equal(t, 2, t2.Revision)
	assert.True(t, t2.Breakdown.HasUserFeedback)
	assert.Equal(t, 1.0, t2.Breakdown.UserFeedback)

	// Verify SQL revision is 2
	var sqlRev int
	err = db.QueryRowContext(ctx, "SELECT revision FROM agent_trajectories WHERE id = ?", trajID).Scan(&sqlRev)
	require.NoError(t, err)
	assert.Equal(t, 2, sqlRev)

	// 5. Subsequent delivery terminal event arrives after completed_at
	termPayload2, err := json.Marshal(TurnTerminalPayload{
		Generation: 1,
		Reason:     "delivery_failed",
		Failed:     true,
		FinalReply: "Initial answer",
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    2,
		Phase:        "delivery",
		EventType:    "turn_terminal",
		Payload:      termPayload2,
		CreatedAt:    now.Add(10 * time.Second),
	}))

	// 6. Reconcile again: must merge feedback and advance to revision 3
	require.NoError(t, store.ReconcileTerminalRuns(ctx))
	t3, err := store.Get(ctx, trajID)
	require.NoError(t, err)

	// Assert feedback was NOT erased
	assert.True(t, t3.Breakdown.HasUserFeedback)
	assert.Equal(t, 1.0, t3.Breakdown.UserFeedback)
	assert.Equal(t, "Great response!", t3.Breakdown.FeedbackNote)
	assert.Equal(t, "delivery_failed", t3.Breakdown.TerminationReason)
	assert.True(t, t3.Breakdown.FSMFailed)

	// Assert SQL revision and JSON payload revision equality
	assert.Equal(t, 3, t3.Revision)
	err = db.QueryRowContext(ctx, "SELECT revision FROM agent_trajectories WHERE id = ?", trajID).Scan(&sqlRev)
	require.NoError(t, err)
	assert.Equal(t, 3, sqlRev)

	// 7. Repeated reconciliation without new events: must be an unchanged no-op
	require.NoError(t, store.ReconcileTerminalRuns(ctx))
	t4, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 3, t4.Revision)
	err = db.QueryRowContext(ctx, "SELECT revision FROM agent_trajectories WHERE id = ?", trajID).Scan(&sqlRev)
	require.NoError(t, err)
	assert.Equal(t, 3, sqlRev)
}

func TestStore_ConfiguredStagingDelay(t *testing.T) {
	db, store := setupTestDB(t)
	ctx := context.Background()

	// Configure custom staging delay
	customDelay := 45 * time.Minute
	store.SetStagingDelay(customDelay)

	trajID := uuid.NewString()
	runID := "run-delay-test"
	now := time.Now().UTC()

	startPayload, err := json.Marshal(TurnStartPayload{
		RunID:          runID,
		FrontendID:     "besedka",
		SessionID:      "chat-delay",
		ScopeID:        "townhall",
		ActorID:        "user-delay",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		Input:          "Delay test",
	})
	require.NoError(t, err)

	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Phase:        "start",
		EventType:    "turn_start",
		Payload:      startPayload,
		CreatedAt:    now,
	}))

	termPayload, err := json.Marshal(TurnTerminalPayload{
		Generation: 1,
		Reason:     "completed",
		Failed:     false,
		FinalReply: "Done",
	})
	require.NoError(t, err)

	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Phase:        "terminal",
		EventType:    "turn_terminal",
		Payload:      termPayload,
		CreatedAt:    now.Add(1 * time.Second),
	}))

	require.NoError(t, store.ReconcileTerminalRuns(ctx))

	var eligibleAtStr string
	err = db.QueryRowContext(ctx, "SELECT eligible_at FROM agent_trajectories WHERE id = ?", trajID).Scan(&eligibleAtStr)
	require.NoError(t, err)

	eligibleAt, err := parseTime(eligibleAtStr)
	require.NoError(t, err)

	// Eligible at should be at least now + 40m (honoring the 45m delay, not hardcoded 15m)
	assert.True(t, eligibleAt.After(now.Add(40*time.Minute)), "expected eligible_at to honor 45m delay, got: %v", eligibleAt)
}

func TestStore_InsertStaged_PreservesFeedbackAndNoopOnIdenticalReplay(t *testing.T) {
	db, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	now := time.Now().UTC()

	// 1. Initial InsertStaged -> Revision 1
	traj := &Trajectory{
		ID:             trajID,
		RunID:          "run-replay-fb",
		FrontendID:     "besedka",
		SessionID:      "chat-replay",
		ScopeID:        "townhall",
		ActorID:        "user-r",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now.Add(-10 * time.Minute),
		CompletedAt:    now.Add(-9 * time.Minute),
		UserInput:      "Replay test",
		FinalOutput:    "Answer 1",
		Steps: []Step{
			{Index: 0, Action: "tool_a", Observation: "obs_a"},
		},
		Breakdown: EvalBreakdown{
			TotalToolCalls:      1,
			SuccessfulToolCalls: 1,
			ToolSuccessRate:     1.0,
		},
	}
	require.NoError(t, store.InsertStaged(ctx, traj, 15*time.Minute))

	// 2. User feedback arrives -> Revision 2
	t2, err := store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:  "msg-replay-1",
		FrontendID: "besedka",
		SessionID:  "chat-replay",
		ScopeID:    "townhall",
		ActorID:    "user-r",
		Rating:     1.0,
		Note:       "Great replay test!",
	})
	require.NoError(t, err)
	assert.Equal(t, 2, t2.Revision)
	assert.True(t, t2.Breakdown.HasUserFeedback)

	var feedbackEligibleAt string
	err = db.QueryRowContext(ctx, "SELECT eligible_at FROM agent_trajectories WHERE id = ?", trajID).Scan(&feedbackEligibleAt)
	require.NoError(t, err)

	// 3. Stale/identical execution replay (e.g. finalizer re-executes with original traj without feedback)
	trajReplay := &Trajectory{
		ID:             trajID,
		RunID:          "run-replay-fb",
		FrontendID:     "besedka",
		SessionID:      "chat-replay",
		ScopeID:        "townhall",
		ActorID:        "user-r",
		Model:          "gemini-2.5-flash",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Generation:     1,
		CreatedAt:      now.Add(-10 * time.Minute),
		CompletedAt:    now.Add(-9 * time.Minute),
		UserInput:      "Replay test",
		FinalOutput:    "Answer 1",
		Steps: []Step{
			{Index: 0, Action: "tool_a", Observation: "obs_a"},
		},
		Breakdown: EvalBreakdown{
			TotalToolCalls:      1,
			SuccessfulToolCalls: 1,
			ToolSuccessRate:     1.0,
		},
	}
	require.NoError(t, store.InsertStaged(ctx, trajReplay, 15*time.Minute))

	// Assert unchanged revision (still 2, not incremented to 3)
	tAfter, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, 2, tAfter.Revision)
	assert.True(t, tAfter.Breakdown.HasUserFeedback)
	assert.Equal(t, 1.0, tAfter.Breakdown.UserFeedback)
	assert.Equal(t, "Great replay test!", tAfter.Breakdown.FeedbackNote)

	// Assert unchanged eligibility (not reset to now + 15m)
	var finalEligibleAt string
	err = db.QueryRowContext(ctx, "SELECT eligible_at FROM agent_trajectories WHERE id = ?", trajID).Scan(&finalEligibleAt)
	require.NoError(t, err)
	assert.Equal(t, feedbackEligibleAt, finalEligibleAt, "eligible_at should remain unchanged after identical execution replay")
}

func TestParseTime(t *testing.T) {
	testCases := []struct {
		name     string
		input    string
		expected time.Time
	}{
		{
			name:     "microsecond with trailing zero stripped (5 digits)",
			input:    "2026-10-30T04:48:47.93654Z",
			expected: time.Date(2026, 10, 30, 4, 48, 47, 936540000, time.UTC),
		},
		{
			name:     "full 6-digit microsecond layout",
			input:    "2026-10-30T04:48:47.936540Z",
			expected: time.Date(2026, 10, 30, 4, 48, 47, 936540000, time.UTC),
		},
		{
			name:     "millisecond 3-digit layout",
			input:    "2026-10-30T04:48:47.936Z",
			expected: time.Date(2026, 10, 30, 4, 48, 47, 936000000, time.UTC),
		},
		{
			name:     "standard RFC3339 second precision",
			input:    "2026-10-30T04:48:47Z",
			expected: time.Date(2026, 10, 30, 4, 48, 47, 0, time.UTC),
		},
		{
			name:     "sqlite standard datetime with subseconds",
			input:    "2026-10-30 04:48:47.93654",
			expected: time.Date(2026, 10, 30, 4, 48, 47, 936540000, time.UTC),
		},
		{
			name:     "sqlite standard datetime without subseconds",
			input:    "2026-10-30 04:48:47",
			expected: time.Date(2026, 10, 30, 4, 48, 47, 0, time.UTC),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseTime(tc.input)
			require.NoError(t, err)
			assert.Equal(t, tc.expected, got)
		})
	}
}

func TestStore_ReconcileTerminalRuns_ProvenanceFromStartStepsCompactionAndTerminal(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()

	trajID := uuid.NewString()
	runID := "run-provenance-test"
	now := time.Now().UTC()

	manifestJSON := json.RawMessage(`{"memory_versions":["mem_init@1"],"skill_versions":["skill_init@1"],"ring_buffer":{"min_seq":10,"max_seq":15,"entry_count":6}}`)
	startPayload, err := json.Marshal(TurnStartPayload{
		RunID:           runID,
		FrontendID:      "besedka",
		SessionID:       "chat-prov",
		ScopeID:         "townhall",
		ActorID:         "user-prov",
		Model:           "gemini-2.5-flash",
		ExecutionKind:   "interactive",
		PrivacyLevel:    "public",
		ExportApproved:  true,
		Generation:      1,
		Input:           "Deploy with provenance",
		TaskState:       "Base system prompt",
		ActiveSkills:    []string{"skill_init@1"},
		ActiveMemories:  []string{"mem_init@1"},
		ContextManifest: manifestJSON,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    0,
		Phase:        "start",
		EventType:    "turn_start",
		Payload:      startPayload,
		CreatedAt:    now,
	}))

	// Successful load_skill tool_attempt
	exitZero := 0
	exitOne := 1
	stepSkillOK, err := json.Marshal(Step{
		Index:       0,
		Action:      "load_skill",
		ActionArgs:  json.RawMessage(`{"id":"skill_dyn@2"}`),
		Observation: `{"item_id":"skill_dyn","version_id":"skill_dyn@2","revision":2}`,
		ExitCode:    &exitZero,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    1,
		Phase:        "tool",
		StepID:       "step-0",
		EventType:    "tool_attempt",
		Payload:      stepSkillOK,
		CreatedAt:    now.Add(100 * time.Millisecond),
	}))

	// Failed load_skill tool_attempt (must NOT be recorded in ActiveSkills)
	stepSkillFail, err := json.Marshal(Step{
		Index:       1,
		Action:      "load_skill",
		ActionArgs:  json.RawMessage(`{"id":"skill_failed@9"}`),
		Observation: `{"error":"budget exceeded"}`,
		ExitCode:    &exitOne,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    1,
		Phase:        "tool",
		StepID:       "step-1",
		EventType:    "tool_attempt",
		Payload:      stepSkillFail,
		CreatedAt:    now.Add(200 * time.Millisecond),
	}))

	// Successful load_memory tool_attempt
	stepMemOK, err := json.Marshal(Step{
		Index:       2,
		Action:      "load_memory",
		ActionArgs:  json.RawMessage(`{"id":"mem_dyn@3"}`),
		Observation: `{"item_id":"mem_dyn","version_id":"mem_dyn@3","revision":3}`,
		ExitCode:    &exitZero,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    2,
		Phase:        "tool",
		StepID:       "step-2",
		EventType:    "tool_attempt",
		Payload:      stepMemOK,
		CreatedAt:    now.Add(300 * time.Millisecond),
	}))

	// JSON error observation with nil ExitCode and ActionArgs fallback candidate (must NOT be recorded)
	stepSkillJSONErr, err := json.Marshal(Step{
		Index:       3,
		Action:      "load_skill",
		ActionArgs:  json.RawMessage(`{"skill_id":"skill_json_err@1"}`),
		Observation: `{"error":"skill not approved"}`,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    2,
		Phase:        "tool",
		StepID:       "step-3",
		EventType:    "tool_attempt",
		Payload:      stepSkillJSONErr,
		CreatedAt:    now.Add(320 * time.Millisecond),
	}))

	// Unversioned item_id / ActionArgs without resolved version_id (must NOT be recorded)
	stepMemUnversioned, err := json.Marshal(Step{
		Index:       4,
		Action:      "load_memory",
		ActionArgs:  json.RawMessage(`{"memory_id":"mem_unversioned"}`),
		Observation: `{"item_id":"mem_unversioned"}`,
		ExitCode:    &exitZero,
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    2,
		Phase:        "tool",
		StepID:       "step-4",
		EventType:    "tool_attempt",
		Payload:      stepMemUnversioned,
		CreatedAt:    now.Add(340 * time.Millisecond),
	}))

	// Compaction event carrying active_skill_versions and active_memory_versions in StateJSON
	compPayload, err := json.Marshal(CompactionEventPayload{
		Version:           1,
		ParentVersion:     0,
		CompactedUpToIter: 2,
		RubricVerdict:     "probed_compact",
		StateJSON:         json.RawMessage(`{"active_skill_versions":["skill_comp@4"],"active_memory_versions":["mem_comp@2"]}`),
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    2,
		Phase:        "compaction",
		EventType:    "compaction",
		Payload:      compPayload,
		CreatedAt:    now.Add(400 * time.Millisecond),
	}))

	// Terminal event
	termPayload, err := json.Marshal(TurnTerminalPayload{
		Generation:     1,
		Reason:         "completed",
		Failed:         false,
		FinalReply:     "Deployment complete",
		ActiveSkills:   []string{"skill_term@5"},
		ActiveMemories: []string{"mem_term@4"},
	})
	require.NoError(t, err)
	require.NoError(t, store.RecordEvent(ctx, &Event{
		TrajectoryID: trajID,
		RunID:        runID,
		Generation:   1,
		Iteration:    3,
		Phase:        "terminal",
		EventType:    "turn_terminal",
		Payload:      termPayload,
		CreatedAt:    now.Add(500 * time.Millisecond),
	}))

	require.NoError(t, store.ReconcileTerminalRuns(ctx))

	traj, err := store.Get(ctx, trajID)
	require.NoError(t, err)
	assert.Equal(t, []string{"skill_init@1", "skill_comp@4", "skill_dyn@2", "skill_term@5"}, traj.ActiveSkills)
	assert.Equal(t, []string{"mem_init@1", "mem_comp@2", "mem_dyn@3", "mem_term@4"}, traj.ActiveMemories)
	assert.Contains(t, traj.TaskState, "Base system prompt")
	assert.Contains(t, traj.TaskState, "[Provenance Manifest]")

	basePrompt, parsedManifest, parsedMemories, parsedSkills := ParseTaskStateProvenance(traj.TaskState)
	assert.Equal(t, "Base system prompt", basePrompt)
	assert.JSONEq(t, string(manifestJSON), string(parsedManifest))
	assert.Equal(t, traj.ActiveMemories, parsedMemories)
	assert.Equal(t, traj.ActiveSkills, parsedSkills)
}

func TestTaskStateProvenance_LiteralMarkerInBasePromptRoundTrip(t *testing.T) {
	literalPrompt := "You are an assistant.\n\n[Provenance Manifest]\nThis is literal documentation explaining how [Provenance Manifest] works in prompts.\nDo not truncate this text!"

	// 1. Without any provenance fields, ParseTaskStateProvenance must leave literalPrompt untouched.
	base, manifest, mems, skills := ParseTaskStateProvenance(literalPrompt)
	assert.Equal(t, literalPrompt, base)
	assert.Nil(t, manifest)
	assert.Empty(t, mems)
	assert.Empty(t, skills)

	// 2. Formatting with real provenance and parsing back must preserve literalPrompt byte-for-byte.
	manifestJSON := json.RawMessage(`{"memory_versions":["mem_1@1"]}`)
	formatted := FormatTaskStateWithProvenance(literalPrompt, manifestJSON, []string{"mem_1@1"}, []string{"skill_1@2"})
	assert.Contains(t, formatted, literalPrompt)

	roundTripBase, roundTripManifest, roundTripMems, roundTripSkills := ParseTaskStateProvenance(formatted)
	assert.Equal(t, literalPrompt, roundTripBase)
	assert.JSONEq(t, string(manifestJSON), string(roundTripManifest))
	assert.Equal(t, []string{"mem_1@1"}, roundTripMems)
	assert.Equal(t, []string{"skill_1@2"}, roundTripSkills)

	// 3. Re-formatting an already formatted string updates provenance in place without duplicating blocks.
	reformatted := FormatTaskStateWithProvenance(formatted, nil, []string{"mem_2@3"}, []string{"skill_2@1"})
	base2, manifest2, mems2, skills2 := ParseTaskStateProvenance(reformatted)
	assert.Equal(t, literalPrompt, base2)
	assert.JSONEq(t, string(manifestJSON), string(manifest2))
	assert.Equal(t, []string{"mem_1@1", "mem_2@3"}, mems2)
	assert.Equal(t, []string{"skill_1@2", "skill_2@1"}, skills2)
}

func TestEnsureSchema_LegacyDBMigrationOrdering(t *testing.T) {
	db, err := sql.Open("sqlite", ":memory:")
	require.NoError(t, err)
	defer func() { _ = db.Close() }()

	// Simulate legacy schema before Phase 2.1 consolidation columns existed.
	_, err = db.Exec(`
		CREATE TABLE agent_trajectories (
			id TEXT PRIMARY KEY,
			run_id TEXT NOT NULL,
			frontend_id TEXT NOT NULL,
			session_id TEXT NOT NULL,
			scope_id TEXT NOT NULL,
			actor_id TEXT NOT NULL,
			execution_kind TEXT NOT NULL DEFAULT 'interactive',
			privacy_level TEXT NOT NULL DEFAULT 'private',
			export_approved INTEGER NOT NULL DEFAULT 0,
			generation INTEGER NOT NULL DEFAULT 1,
			payload BLOB NOT NULL,
			r_eval REAL NOT NULL,
			status TEXT NOT NULL DEFAULT 'staged',
			revision INTEGER NOT NULL DEFAULT 1,
			exported_revision INTEGER NOT NULL DEFAULT 0,
			created_at DATETIME NOT NULL,
			completed_at DATETIME NOT NULL,
			eligible_at DATETIME NOT NULL,
			exported_at DATETIME
		);
	`)
	require.NoError(t, err)

	ctx := context.Background()
	require.NoError(t, EnsureSchema(ctx, db))
	// Idempotent second run must also succeed.
	require.NoError(t, EnsureSchema(ctx, db))

	cols, err := inspectTableColumns(ctx, db, "agent_trajectories")
	require.NoError(t, err)
	for _, col := range []string{
		"consolidated_revision",
		"consolidation_status",
		"consolidated_at",
		"consolidation_attempts",
		"consolidation_last_error",
	} {
		assert.True(t, cols[col], "expected migrated column %s", col)
	}

	var idxCount int
	err = db.QueryRowContext(ctx, "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_trajectories_consolidation'").Scan(&idxCount)
	require.NoError(t, err)
	assert.Equal(t, 1, idxCount)
}

func TestStore_ListUnconsolidated_OwnerScopedPreLimitAndTiers(t *testing.T) {
	_, store := setupTestDB(t)
	ctx := context.Background()
	now := time.Now().UTC()

	insert := func(id, actor string, completedOffset time.Duration, steps []Step, bd EvalBreakdown) {
		traj := &Trajectory{
			ID:          id,
			RunID:       "run-" + id,
			FrontendID:  "besedka",
			SessionID:   "dm_1",
			ScopeID:     "dm_1",
			ActorID:     actor,
			CreatedAt:   now.Add(completedOffset - time.Minute),
			CompletedAt: now.Add(completedOffset),
			UserInput:   "input-" + id,
			FinalOutput: "output-" + id,
			Steps:       steps,
			Breakdown:   bd,
		}
		require.NoError(t, store.InsertStaged(ctx, traj, 0))
	}

	// Actor A has multiple Tier 1 items to ensure actor A cannot starve actor B under Limit=1.
	for i := 0; i < 4; i++ {
		insert(fmt.Sprintf("a-t1-%d", i), "actor-A", time.Duration(i)*time.Minute, nil, EvalBreakdown{
			HasUserFeedback: true,
			UserFeedback:    -1.0,
		})
	}

	// Actor B has all 5 disjoint tiers (timestamps intentionally inverted vs tier priority).
	// Tier 5: 0 tools, clean (newest)
	insert("b-t5", "actor-B", 50*time.Minute, nil, EvalBreakdown{
		TotalToolCalls: 0,
	})
	// Tier 4: 2 tools, clean
	insert("b-t4", "actor-B", 40*time.Minute, nil, EvalBreakdown{
		TotalToolCalls:      2,
		SuccessfulToolCalls: 2,
		ToolSuccessRate:     1.0,
	})
	// Tier 3: >= 4 tools, clean
	insert("b-t3", "actor-B", 30*time.Minute, nil, EvalBreakdown{
		TotalToolCalls:      4,
		SuccessfulToolCalls: 4,
		ToolSuccessRate:     1.0,
	})
	// Tier 2: FSM failed
	insert("b-t2", "actor-B", 20*time.Minute, nil, EvalBreakdown{
		TotalToolCalls:  1,
		FailedToolCalls: 1,
		FSMFailed:       true,
	})
	// Tier 1: neutral rating + non-empty FeedbackNote
	insert("b-t1", "actor-B", 10*time.Minute, nil, EvalBreakdown{
		HasUserFeedback: true,
		UserFeedback:    0.0,
		FeedbackNote:    "needs improvement",
	})

	// Pre-LIMIT owner scoping: Actor B must still get b-t1 with Limit=1 despite Actor A's Tier-1 backlog.
	bOne, err := store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{
		FrontendID: "besedka",
		ScopeID:    "dm_1",
		ActorID:    "actor-B",
		Limit:      1,
	})
	require.NoError(t, err)
	require.Len(t, bOne, 1)
	assert.Equal(t, "b-t1", bOne[0].ID)

	// Full priority order for Actor B across all 5 tiers.
	bAll, err := store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{
		FrontendID: "besedka",
		ScopeID:    "dm_1",
		ActorID:    "actor-B",
		Limit:      10,
	})
	require.NoError(t, err)
	require.Len(t, bAll, 5)
	assert.Equal(t, []string{"b-t1", "b-t2", "b-t3", "b-t4", "b-t5"}, []string{
		bAll[0].ID, bAll[1].ID, bAll[2].ID, bAll[3].ID, bAll[4].ID,
	})
	for i, tr := range bAll {
		assert.Equal(t, i+1, ConsolidationTier(tr))
	}

	// OnlyHighSignal excludes Tiers 4 and 5.
	bHigh, err := store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{
		FrontendID:     "besedka",
		ScopeID:        "dm_1",
		ActorID:        "actor-B",
		OnlyHighSignal: true,
		Limit:          10,
	})
	require.NoError(t, err)
	require.Len(t, bHigh, 3)
	assert.Equal(t, []string{"b-t1", "b-t2", "b-t3"}, []string{bHigh[0].ID, bHigh[1].ID, bHigh[2].ID})

	// OnlyLowSignal excludes Tiers 1-3.
	bLow, err := store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{
		FrontendID:    "besedka",
		ScopeID:       "dm_1",
		ActorID:       "actor-B",
		OnlyLowSignal: true,
		Limit:         10,
	})
	require.NoError(t, err)
	require.Len(t, bLow, 2)
	assert.Equal(t, []string{"b-t4", "b-t5"}, []string{bLow[0].ID, bLow[1].ID})

	_, err = store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{
		OnlyHighSignal: true,
		OnlyLowSignal:  true,
	})
	require.Error(t, err)

	countB, err := store.CountUnconsolidated(ctx, CountUnconsolidatedOptions{
		FrontendID: "besedka",
		ScopeID:    "dm_1",
		ActorID:    "actor-B",
	})
	require.NoError(t, err)
	assert.Equal(t, 5, countB)
}

func TestStore_MarkConsolidatedAndFailure_StaleRevisionAndDeadLetter(t *testing.T) {
	db, store := setupTestDB(t)
	ctx := context.Background()
	now := time.Now().UTC()

	traj := &Trajectory{
		ID:          "traj-cas",
		RunID:       "run-cas",
		FrontendID:  "besedka",
		SessionID:   "dm_cas",
		ScopeID:     "dm_cas",
		ActorID:     "actor-cas",
		CreatedAt:   now,
		CompletedAt: now,
		UserInput:   "help",
		FinalOutput: "done",
		Breakdown: EvalBreakdown{
			TotalToolCalls:  1,
			FailedToolCalls: 1,
		},
	}
	require.NoError(t, store.InsertStaged(ctx, traj, 0))

	// Simulate /bad feedback arriving before sleep worker finishes processing revision 1 -> bumps revision to 2.
	updated, err := store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:  "msg-bad-1",
		FrontendID: "besedka",
		SessionID:  "dm_cas",
		ScopeID:    "dm_cas",
		ActorID:    "actor-cas",
		Rating:     -1.0,
		Note:       "wrong command",
	})
	require.NoError(t, err)
	require.Equal(t, 2, updated.Revision)

	// Late completion callback for revision 1 must advance consolidated_revision to 1
	// WITHOUT overwriting revision 2's consolidation_status ('pending').
	require.NoError(t, store.MarkConsolidated(ctx, "traj-cas", 1, ConsolidationStatusConsolidated, now))

	var consRev, attempts int
	var status, lastErr string
	err = db.QueryRowContext(ctx, `
		SELECT consolidated_revision, consolidation_status, consolidation_attempts, consolidation_last_error
		FROM agent_trajectories WHERE id = 'traj-cas'
	`).Scan(&consRev, &status, &attempts, &lastErr)
	require.NoError(t, err)
	assert.Equal(t, 1, consRev)
	assert.Equal(t, "pending", status)
	assert.Equal(t, 0, attempts)

	// Still eligible for revision 2.
	list, err := store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	require.Len(t, list, 1)
	assert.Equal(t, 2, list[0].Revision)

	// Late failure callback for stale revision 1 must be a safe no-op.
	require.NoError(t, store.RecordConsolidationFailure(ctx, "traj-cas", 1, "stale failure", 3))
	err = db.QueryRowContext(ctx, `
		SELECT consolidation_status, consolidation_attempts, consolidation_last_error
		FROM agent_trajectories WHERE id = 'traj-cas'
	`).Scan(&status, &attempts, &lastErr)
	require.NoError(t, err)
	assert.Equal(t, "pending", status)
	assert.Equal(t, 0, attempts)
	assert.Equal(t, "", lastErr)

	// Record failures on revision 2 until dead-lettered at maxAttempts = 2.
	longErr := strings.Repeat("a", 600)
	require.NoError(t, store.RecordConsolidationFailure(ctx, "traj-cas", 2, longErr, 2))
	err = db.QueryRowContext(ctx, `
		SELECT consolidation_status, consolidation_attempts, length(consolidation_last_error)
		FROM agent_trajectories WHERE id = 'traj-cas'
	`).Scan(&status, &attempts, &consRev)
	require.NoError(t, err)
	assert.Equal(t, "pending", status)
	assert.Equal(t, 1, attempts)
	assert.Equal(t, 512, consRev)

	require.NoError(t, store.RecordConsolidationFailure(ctx, "traj-cas", 2, "second error", 2))
	err = db.QueryRowContext(ctx, `
		SELECT consolidation_status, consolidation_attempts, consolidation_last_error
		FROM agent_trajectories WHERE id = 'traj-cas'
	`).Scan(&status, &attempts, &lastErr)
	require.NoError(t, err)
	assert.Equal(t, "failed", status)
	assert.Equal(t, 2, attempts)
	assert.Equal(t, "second error", lastErr)

	// Dead-lettered trajectory is excluded from ListUnconsolidated and CountUnconsolidated.
	list, err = store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	assert.Empty(t, list)

	cnt, err := store.CountUnconsolidated(ctx, CountUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	assert.Equal(t, 0, cnt)

	// Subsequent /bad feedback bumps revision to 3 and resets consolidation_status='pending', attempts=0.
	updated3, err := store.UpdateFeedback(ctx, FeedbackRequest{
		MessageID:  "msg-bad-2",
		FrontendID: "besedka",
		SessionID:  "dm_cas",
		ScopeID:    "dm_cas",
		ActorID:    "actor-cas",
		Rating:     -1.0,
		Note:       "still broken",
	})
	require.NoError(t, err)
	assert.Equal(t, 3, updated3.Revision)

	list, err = store.ListUnconsolidated(ctx, ListUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	require.Len(t, list, 1)

	// Idempotent MarkConsolidated on revision 3.
	require.NoError(t, store.MarkConsolidated(ctx, "traj-cas", 3, ConsolidationStatusSkipped, now))
	require.NoError(t, store.MarkConsolidated(ctx, "traj-cas", 3, ConsolidationStatusSkipped, now))

	cnt, err = store.CountUnconsolidated(ctx, CountUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	assert.Equal(t, 0, cnt)

	// Unchanged replay of revision 3 does NOT reset consolidation_status.
	replay := *updated3
	require.NoError(t, store.InsertStaged(ctx, &replay, 0))
	cnt, err = store.CountUnconsolidated(ctx, CountUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	assert.Equal(t, 0, cnt)

	// Substantive update bumps revision to 4 and resets consolidation_status='pending'.
	changed := *updated3
	changed.FinalOutput = "new output"
	require.NoError(t, store.InsertStaged(ctx, &changed, 0))
	cnt, err = store.CountUnconsolidated(ctx, CountUnconsolidatedOptions{ActorID: "actor-cas"})
	require.NoError(t, err)
	assert.Equal(t, 1, cnt)
}
