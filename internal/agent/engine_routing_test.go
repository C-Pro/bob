package agent

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"bob/internal/agentapi"
	"bob/internal/config"
	"bob/internal/fsm"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

type errFSMEngine struct {
	err error
}

func (e errFSMEngine) RunToolLoop(_ context.Context, _ fsm.ToolLoopRequest) (*fsm.ToolLoopResult, error) {
	return nil, e.err
}

func newAgentTestTrajStore(t *testing.T) (*sql.DB, *trajectory.SQLiteStore) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "agent_traj.db")
	db, err := sql.Open("sqlite", "file:"+dbPath+"?_pragma=journal_mode(WAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(5000)")
	require.NoError(t, err)
	store, err := trajectory.NewSQLiteStore(db, true)
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })
	return db, store
}

func TestEngine_BlocksVolatileFallbackOnRouteDeniedAndTeacherUnavailable(t *testing.T) {
	for _, sentinel := range []error{llm.ErrRouteDenied, llm.ErrTeacherUnavailable} {
		t.Run(sentinel.Error(), func(t *testing.T) {
			mockLLM := &mockLLMClient{plainReply: "must-not-run-volatile"}
			eng, err := NewEngine(Dependencies{
				Config:    Config{DefaultModel: "qwen4-local", MaxIterations: 5},
				LLMClient: mockLLM,
				FSMEngine: errFSMEngine{err: sentinel},
				Frontends: map[string]agentapi.Frontend{"besedka": &mockFrontend{}},
			})
			require.NoError(t, err)
			defer func() { _ = eng.Close() }()

			_, runErr := eng.Run(context.Background(), agentapi.Turn{
				Run: agentapi.RunDescriptor{
					RunID:   "run_blocked",
					Session: agentapi.SessionRef{FrontendID: "besedka", SessionID: "townhall", ScopeID: "townhall"},
					Actor:   agentapi.Actor{ID: "alice"},
					Kind:    agentapi.Interactive,
					Model:   "qwen4-local",
				},
				Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
			})
			require.ErrorIs(t, runErr, sentinel)
			assert.Empty(t, mockLLM.plainCalls, "volatile fallback must never run on routing policy errors")
		})
	}
}

func TestEngine_RoutedVolatileRecordsModelRouteAndTerminalOnError(t *testing.T) {
	failMode := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if failMode {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":{"message":"unauthorized"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{
				Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "volatile-ok"},
			}},
		})
	}))
	defer srv.Close()

	cfg := config.Defaults()
	cfg.OpenAIBaseURL = srv.URL
	cfg.OpenAIModel = "qwen4-local"
	cfg.RouterMode = config.RouterModeOff
	primary := llm.NewClient(cfg, nil)
	router, err := llm.NewRouter(cfg, primary, nil)
	require.NoError(t, err)

	db, trajStore := newAgentTestTrajStore(t)
	eng, err := NewEngine(Dependencies{
		Config:          Config{DefaultModel: "qwen4-local", MaxIterations: 5},
		LLMClient:       router,
		FSMEngine:       errFSMEngine{err: errors.New("transient fsm crash")},
		Frontends:       map[string]agentapi.Frontend{"besedka": &mockFrontend{}},
		TrajectoryStore: trajStore,
	})
	require.NoError(t, err)
	defer func() { _ = eng.Close() }()

	res, err := eng.Run(context.Background(), agentapi.Turn{
		Run: agentapi.RunDescriptor{
			RunID:   "run_vol_route_ok",
			Session: agentapi.SessionRef{FrontendID: "besedka", SessionID: "townhall", ScopeID: "townhall"},
			Actor:   agentapi.Actor{ID: "alice"},
			Kind:    agentapi.Interactive,
			Model:   "qwen4-local",
		},
		Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
	})
	require.NoError(t, err)
	assert.Equal(t, "volatile-ok", res.Content)

	var routeCount, respCount int
	require.NoError(t, db.QueryRow(`SELECT count(*) FROM agent_trajectory_events WHERE run_id = ? AND event_type = ?`, "run_vol_route_ok", trajectory.EventTypeModelRoute).Scan(&routeCount))
	require.NoError(t, db.QueryRow(`SELECT count(*) FROM agent_trajectory_events WHERE run_id = ? AND event_type = ?`, "run_vol_route_ok", trajectory.EventTypeLLMResponse).Scan(&respCount))
	assert.Equal(t, 1, routeCount)
	assert.Equal(t, 1, respCount)

	// Tool-less volatile failure must emit turn_terminal.
	failMode = true
	_, err = eng.Run(context.Background(), agentapi.Turn{
		Run: agentapi.RunDescriptor{
			RunID:   "run_vol_toolless_fail",
			Session: agentapi.SessionRef{FrontendID: "besedka", SessionID: "townhall", ScopeID: "townhall"},
			Actor:   agentapi.Actor{ID: "alice"},
			Kind:    agentapi.Interactive,
			Model:   "qwen4-local",
		},
		Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
	})
	require.Error(t, err)
	var termCount int
	require.NoError(t, db.QueryRow(`SELECT count(*) FROM agent_trajectory_events WHERE run_id = ? AND event_type = ?`, "run_vol_toolless_fail", trajectory.EventTypeTurnTerminal).Scan(&termCount))
	assert.Equal(t, 1, termCount)
}

type seedingFailFSMEngine struct {
	store *trajectory.SQLiteStore
}

func (s seedingFailFSMEngine) RunToolLoop(ctx context.Context, req fsm.ToolLoopRequest) (*fsm.ToolLoopResult, error) {
	ev, err := trajectory.MakeModelRouteEvent(req.RunID, req.RunID, 1, 0, trajectory.ModelRoutePayload{
		DispatchSeq:  1,
		Phase:        "loop",
		Attempt:      1,
		FromTier:     "tier1",
		TargetTier:   "tier1",
		SelectedTier: "tier1",
		Model:        req.Model,
		Reason:       "default",
		Outcome:      "failed",
		ErrorClass:   "provider_error",
	})
	if err != nil {
		return nil, err
	}
	if err := s.store.RecordEvent(ctx, ev); err != nil {
		return nil, err
	}
	return nil, errors.New("fsm crashed after seq 1")
}

func TestEngine_VolatileFallbackContinuityAndMissingProvenance(t *testing.T) {
	var teacherHits int
	primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{
				Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "fallback-primary"},
			}},
		})
	}))
	defer primarySrv.Close()
	teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		teacherHits++
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{
				Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "teacher-should-not-run"},
			}},
		})
	}))
	defer teacherSrv.Close()

	cfg := config.Defaults()
	cfg.OpenAIBaseURL = primarySrv.URL
	cfg.OpenAIModel = "qwen4-local"
	cfg.TeacherBaseURL = teacherSrv.URL
	cfg.TeacherModel = "qwen4-teacher"
	cfg.RouterMode = config.RouterModeAuto
	cfg.RouterAllowPrivate = true
	primary := llm.NewClient(cfg, nil)
	teacher, _, err := llm.NewTeacherClient(cfg, nil)
	require.NoError(t, err)
	router, err := llm.NewRouter(cfg, primary, teacher)
	require.NoError(t, err)

	db, trajStore := newAgentTestTrajStore(t)
	eng, err := NewEngine(Dependencies{
		Config:          Config{DefaultModel: "qwen4-local", MaxIterations: 5},
		LLMClient:       router,
		FSMEngine:       seedingFailFSMEngine{store: trajStore},
		Frontends:       map[string]agentapi.Frontend{"besedka": &mockFrontend{}},
		TrajectoryStore: trajStore,
	})
	require.NoError(t, err)
	defer func() { _ = eng.Close() }()

	res, err := eng.Run(context.Background(), agentapi.Turn{
		Run: agentapi.RunDescriptor{
			RunID:         "run_fsm_to_vol_cont",
			Session:       agentapi.SessionRef{FrontendID: "", SessionID: "townhall", ScopeID: "townhall"},
			Actor:         agentapi.Actor{ID: "alice"},
			Kind:          agentapi.Interactive,
			Model:         "qwen4-local",
			RequestedTier: llm.TierTeacher,
		},
		Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
	})
	require.NoError(t, err)
	assert.Equal(t, "fallback-primary", res.Content)
	assert.Equal(t, 0, teacherHits, "volatile fallback after FSM failure must stay pinned to primary")

	require.NoError(t, trajStore.ReconcileTerminalRuns(context.Background()))
	traj, err := trajStore.Get(context.Background(), "run_fsm_to_vol_cont")
	require.NoError(t, err)
	require.NotNil(t, traj)
	require.Len(t, traj.RoutingHistory, 2)
	assert.Equal(t, 1, traj.RoutingHistory[0].DispatchSeq)
	assert.Equal(t, 2, traj.RoutingHistory[1].DispatchSeq)
	assert.Equal(t, "tier1", traj.RoutingHistory[1].SelectedTier)
	_ = db
}

func TestMetadataHasProtectedContext(t *testing.T) {
	assert.False(t, metadataHasProtectedContext(nil))
	assert.False(t, metadataHasProtectedContext(map[string]string{}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"has_attachments": "true"}))
	assert.False(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"ring_buffer":{"min_seq":1,"max_seq":2,"entry_count":2},"budgets":{"system_prompt_bytes":100},"usage":{"total_bytes":10}}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{not-json`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `null`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"usage":null}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"ring_buffer":{}}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"unexpected":true}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"memory_versions":["m1"]}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"skill_versions":["s1"]}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"episode_ids":["e1"]}`}))
	assert.True(t, metadataHasProtectedContext(map[string]string{"context_manifest": `{"chunk_ids":["c1"]}`}))
}
