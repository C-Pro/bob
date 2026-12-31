package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/fsm"
	"bob/internal/knowledge"
	"bob/internal/llm"
	"bob/internal/models"
	"bob/internal/sandbox"

	"github.com/fasthttp/websocket"
	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func TestGateway_FSMToolLoop_TownhallIterationCap(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		// Check if last message is synthesis prompt
		if len(req.Messages) > 0 {
			lastMsg := req.Messages[len(req.Messages)-1]
			if strings.Contains(lastMsg.Content, "tool execution limit") {
				resp := openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{
						{
							Message: openai.ChatCompletionMessage{
								Role:    openai.ChatMessageRoleAssistant,
								Content: fmt.Sprintf("Townhall synthesis reached after %d calls", count),
							},
						},
					},
				}
				_ = json.NewEncoder(w).Encode(resp)
				return
			}
		}

		// Otherwise return a mock search tool call
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role: openai.ChatMessageRoleAssistant,
						ToolCalls: []openai.ToolCall{
							{
								ID:   fmt.Sprintf("call_%d", count),
								Type: openai.ToolTypeFunction,
								Function: openai.FunctionCall{
									Name:      "web_search",
									Arguments: fmt.Sprintf(`{"query": "iteration %d"}`, count),
								},
							},
						},
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	sentMsgs := make(chan models.ClientMessage, 10)
	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot_1", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{{ID: "townhall"}})
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := NewMemoryStoreProvider(gw.MemoryManager(), cfg.DataDir)
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel))
	gw.SetFSMEngine(fsmEngine)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "townhall",
		UserID:    "u1",
		Content:   "@bot run search loop",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	// Townhall iteration cap is 10: 10 iterations + 1 synthesis call = 11 LLM calls
	assert.Equal(t, int32(11), atomic.LoadInt32(&llmCallCount))

	// Verify reply was sent over websocket
	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "Townhall synthesis reached after 11 calls")
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for bot response")
	}

	// Verify run was recorded in SQLite townhall.db
	var runID string
	var status, currentState string
	var iteration, maxIterations int
	activeDBs := gw.MemoryManager().ActiveDBs()
	require.Contains(t, activeDBs, "townhall.db")
	err = activeDBs["townhall.db"].QueryRowContext(ctx, "SELECT id, status, current_state, iteration, max_iterations FROM fsm_runs").Scan(&runID, &status, &currentState, &iteration, &maxIterations)
	require.NoError(t, err)
	assert.Equal(t, 10, maxIterations)
	assert.Equal(t, 10, iteration)
	assert.Equal(t, "COMPLETED", status)
	assert.Equal(t, "COMPLETED", currentState)
}

func TestGateway_FSMToolLoop_DMIterationCap(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if len(req.Messages) > 0 {
			lastMsg := req.Messages[len(req.Messages)-1]
			if strings.Contains(lastMsg.Content, "tool execution limit") {
				resp := openai.ChatCompletionResponse{
					Choices: []openai.ChatCompletionChoice{
						{
							Message: openai.ChatCompletionMessage{
								Role:    openai.ChatMessageRoleAssistant,
								Content: fmt.Sprintf("DM synthesis reached after %d calls", count),
							},
						},
					},
				}
				_ = json.NewEncoder(w).Encode(resp)
				return
			}
		}

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role: openai.ChatMessageRoleAssistant,
						ToolCalls: []openai.ToolCall{
							{
								ID:   fmt.Sprintf("call_%d", count),
								Type: openai.ToolTypeFunction,
								Function: openai.FunctionCall{
									Name:      "web_search",
									Arguments: fmt.Sprintf(`{"query": "dm iteration %d"}`, count),
								},
							},
						},
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	sentMsgs := make(chan models.ClientMessage, 10)
	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot_1", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{
				{ID: "user1", Type: "dm", IsDM: true, TargetUserID: "u1"},
				{ID: "dm_user1", Type: "dm", IsDM: true, TargetUserID: "u1"},
			})
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := NewMemoryStoreProvider(gw.MemoryManager(), cfg.DataDir)
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel))
	gw.SetFSMEngine(fsmEngine)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "user1",
		UserID:    "u1",
		Content:   "run dm search loop",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	// DM iteration cap is 20: 20 iterations + 1 synthesis call = 21 LLM calls
	assert.Equal(t, int32(21), atomic.LoadInt32(&llmCallCount))

	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "DM synthesis reached after 21 calls")
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for bot response")
	}

	// Verify run recorded in dm_user1.db
	var runID string
	var status, currentState string
	var iteration, maxIterations int
	activeDBs := gw.MemoryManager().ActiveDBs()
	require.Contains(t, activeDBs, "dm_user1.db")
	err = activeDBs["dm_user1.db"].QueryRowContext(ctx, "SELECT id, status, current_state, iteration, max_iterations FROM fsm_runs").Scan(&runID, &status, &currentState, &iteration, &maxIterations)
	require.NoError(t, err)
	assert.Equal(t, 20, maxIterations)
	assert.Equal(t, 20, iteration)
	assert.Equal(t, "COMPLETED", status)
	assert.Equal(t, "COMPLETED", currentState)
}

func TestGateway_RunMaintenance(t *testing.T) {
	tempDir := t.TempDir()
	cfg := &config.Config{
		DataDir:          tempDir,
		FSMRetentionDays: 7,
	}

	gw := NewGateway(cfg, nil)
	defer gw.Stop()

	ctx := context.Background()
	provider := NewMemoryStoreProvider(gw.MemoryManager(), tempDir)

	thStore, err := provider.GetStore(ctx, "townhall", false)
	require.NoError(t, err)
	dmStore, err := provider.GetStore(ctx, "alice", true)
	require.NoError(t, err)

	now := time.Now().Unix()
	tenDaysAgo := now - (10 * 86400)
	oneDayAgo := now - (1 * 86400)

	// In townhall.db: 1 expired completed run, 1 recent completed run, 1 active run
	expiredRun := &fsm.FSMRun{
		ID:            "run_expired_th",
		ChatID:        "townhall",
		UserID:        "user1",
		FSMType:       fsm.FSMTypeToolLoop,
		Status:        fsm.RunStatusCompleted,
		CurrentState:  fsm.StateCompleted,
		Iteration:     2,
		MaxIterations: 10,
		ContextJSON:   "[]",
		CreatedAt:     tenDaysAgo,
		UpdatedAt:     tenDaysAgo,
	}
	require.NoError(t, thStore.CreateRun(ctx, expiredRun))
	require.NoError(t, thStore.CreateSteps(ctx, []fsm.FSMStep{
		{
			ID:            "step_exp_1",
			RunID:         expiredRun.ID,
			Iteration:     1,
			StepIndex:     0,
			ToolName:      "web_search",
			ToolCallID:    "call_1",
			ArgsJSON:      "{}",
			ExecutionMode: fsm.ExecutionModeParallel,
			Status:        fsm.StepStatusCompleted,
		},
	}))

	recentRun := &fsm.FSMRun{
		ID:            "run_recent_th",
		ChatID:        "townhall",
		UserID:        "user1",
		FSMType:       fsm.FSMTypeToolLoop,
		Status:        fsm.RunStatusCompleted,
		CurrentState:  fsm.StateCompleted,
		Iteration:     1,
		MaxIterations: 10,
		ContextJSON:   "[]",
		CreatedAt:     oneDayAgo,
		UpdatedAt:     oneDayAgo,
	}
	require.NoError(t, thStore.CreateRun(ctx, recentRun))

	activeRun := &fsm.FSMRun{
		ID:            "run_active_th",
		ChatID:        "townhall",
		UserID:        "user1",
		FSMType:       fsm.FSMTypeToolLoop,
		Status:        fsm.RunStatusRunning,
		CurrentState:  fsm.StateExecuteSteps,
		Iteration:     1,
		MaxIterations: 10,
		ContextJSON:   "[]",
		CreatedAt:     tenDaysAgo,
		UpdatedAt:     tenDaysAgo,
	}
	require.NoError(t, thStore.CreateRun(ctx, activeRun))

	// In dm_alice.db: 1 expired failed run, 1 waiting run
	expiredFailedRun := &fsm.FSMRun{
		ID:            "run_expired_dm",
		ChatID:        "dm_alice",
		UserID:        "alice",
		FSMType:       fsm.FSMTypeToolLoop,
		Status:        fsm.RunStatusFailed,
		CurrentState:  fsm.StateFailed,
		Iteration:     3,
		MaxIterations: 20,
		ContextJSON:   "[]",
		CreatedAt:     tenDaysAgo,
		UpdatedAt:     tenDaysAgo,
	}
	require.NoError(t, dmStore.CreateRun(ctx, expiredFailedRun))

	waitingRun := &fsm.FSMRun{
		ID:            "run_waiting_dm",
		ChatID:        "dm_alice",
		UserID:        "alice",
		FSMType:       fsm.FSMTypeToolLoop,
		Status:        fsm.RunStatusWaiting,
		CurrentState:  fsm.StateWaiting,
		Iteration:     2,
		MaxIterations: 20,
		ContextJSON:   "[]",
		CreatedAt:     tenDaysAgo,
		UpdatedAt:     tenDaysAgo,
	}
	require.NoError(t, dmStore.CreateRun(ctx, waitingRun))

	// Run maintenance
	gw.RunMaintenance(ctx)

	// In townhall.db: expiredRun deleted, steps deleted, recentRun & activeRun preserved
	_, err = thStore.GetRun(ctx, expiredRun.ID)
	assert.ErrorIs(t, err, fsm.ErrRunNotFound)

	steps, err := thStore.GetStepsForIteration(ctx, expiredRun.ID, 1)
	require.NoError(t, err)
	assert.Empty(t, steps)

	gotRecent, err := thStore.GetRun(ctx, recentRun.ID)
	require.NoError(t, err)
	assert.NotNil(t, gotRecent)

	gotActive, err := thStore.GetRun(ctx, activeRun.ID)
	require.NoError(t, err)
	assert.NotNil(t, gotActive)

	// In dm_alice.db: expiredFailedRun deleted, waitingRun preserved
	_, err = dmStore.GetRun(ctx, expiredFailedRun.ID)
	assert.ErrorIs(t, err, fsm.ErrRunNotFound)

	gotWaiting, err := dmStore.GetRun(ctx, waitingRun.ID)
	require.NoError(t, err)
	assert.NotNil(t, gotWaiting)
}

type failingStoreProvider struct{}

func (f *failingStoreProvider) GetStore(ctx context.Context, chatID string, isDM bool) (*fsm.Store, error) {
	return nil, fmt.Errorf("simulated sqlite database failure")
}

func (f *failingStoreProvider) ActiveStores(ctx context.Context) ([]*fsm.Store, error) {
	return nil, nil
}

func TestGateway_FSMToolLoop_FallbackToVolatileOnFSMFailure(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if count == 1 {
			// First call from volatile loop: request a tool call
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_fallback",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "web_search",
										Arguments: `{"query":"test"}`,
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		// Second call from volatile loop: return final answer
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Volatile fallback successful reply.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	sentMsgs := make(chan models.ClientMessage, 10)
	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot_1", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{{ID: "townhall"}})
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	// Inject FSM Engine with failing store provider to trigger infrastructure error
	gw.SetFSMEngine(fsm.NewEngine(&failingStoreProvider{}, llmClient, gw.toolsRegistry, fsm.WithDefaultModel(cfg.OpenAIModel)))

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "townhall",
		UserID:    "u1",
		Content:   "@bot search test",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "Volatile fallback successful reply.")
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for fallback bot response")
	}
}

func TestGateway_FSMToolLoop_SandboxUploadAttachment_Integration(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32
	var uploadFileCalled int32

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if count == 1 {
			// First call: model decides to upload report.txt from sandbox
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_upload_1",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "sandbox_upload_attachment",
										Arguments: `{"source_path": "report.txt", "name": "final_report.txt"}`,
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		// Second call: after tool result delivered, model produces final response
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "I have uploaded the final report for you.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	sentMsgs := make(chan models.ClientMessage, 10)
	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot_1", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{{ID: "townhall"}, {ID: "dm1", IsDM: true, TargetUserID: "u1"}})
		case "/api/upload/file":
			atomic.AddInt32(&uploadFileCalled, 1)
			_ = json.NewEncoder(w).Encode(map[string]string{"id": "file_upl_123", "fileId": "file_upl_123"})
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
		MaxAttachmentSizeBytes:    25 * 1024 * 1024,
		SandboxEnabled:            true,
		SandboxDrivers:            []string{"bwrap"},
		SandboxMaxLifetime:        30 * time.Minute,
		SandboxDefaultExecTimeout: 1 * time.Minute,
		SandboxMaxExecTimeout:     10 * time.Minute,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := NewMemoryStoreProvider(gw.MemoryManager(), cfg.DataDir)
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel))
	gw.SetFSMEngine(fsmEngine)

	mockDriver := &mockGatewaySandboxDriver{}
	sbxMgr := sandbox.NewManager(cfg.SandboxConfig(), []sandbox.Driver{mockDriver})
	defer func() { _ = sbxMgr.Close() }()
	gw.SetSandboxManager(sbxMgr)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	// Create running sandbox for user "u1"
	_, err = sbxMgr.RequestSandbox(ctx, "u1", "dm1", sandbox.RequestParams{
		Driver:      sandbox.DriverBwrap,
		NetworkMode: sandbox.NetworkNone,
	})
	require.NoError(t, err)
	_, err = sbxMgr.ApproveSandbox(ctx, "u1")
	require.NoError(t, err)

	wsDir, err := sbxMgr.UserWorkspaceDir("u1")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(wsDir, "report.txt"), []byte("Generated report content inside sandbox"), 0644))

	// Send DM message to bot
	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "dm1",
		UserID:    "u1",
		Content:   "Please upload report.txt",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "I have uploaded the final report for you.")
		require.Len(t, reply.Attachments, 1)
		assert.Equal(t, "file_upl_123", reply.Attachments[0].FileID)
		assert.Equal(t, "final_report.txt", reply.Attachments[0].Name)
		assert.Equal(t, models.AttachmentTypeFile, reply.Attachments[0].Type)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for bot response with attachments")
	}

	assert.Equal(t, int32(1), atomic.LoadInt32(&uploadFileCalled))

	// Verify chatcontext entry includes the staged attachment descriptor
	entries := gw.contextManager.GetOrCreate("dm1").Entries()
	require.NotEmpty(t, entries)
	assert.Contains(t, entries[len(entries)-1].Content, "final_report.txt")
	assert.Contains(t, entries[len(entries)-1].Content, "file_upl_123")
}

func TestGateway_FSMToolLoop_SandboxDownloadAttachment_Integration(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32
	var downloadFileCalled int32

	fileContent := "sample data,column1,column2\n1,alpha,100\n2,beta,200\n"

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if count == 1 {
			// First call: verify attachment was discoverable in LLM prompt/context messages
			var discoveredFileID string
			for _, m := range req.Messages {
				if strings.Contains(m.Content, "[Attachment: input.csv (id: file_dl_42, type: text/csv)]") {
					discoveredFileID = "file_dl_42"
					break
				}
			}
			if discoveredFileID == "" {
				http.Error(w, "attachment descriptor not found in LLM prompt context", http.StatusBadRequest)
				return
			}

			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_download_1",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "sandbox_download_attachment",
										Arguments: fmt.Sprintf(`{"file_id": %q, "destination_path": "data/input.csv"}`, discoveredFileID),
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		// Second call: final answer
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Downloaded input.csv to data/input.csv in sandbox workspace.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	sentMsgs := make(chan models.ClientMessage, 10)
	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot_1", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{{ID: "townhall"}, {ID: "dm1", IsDM: true, TargetUserID: "u1"}})
		case "/api/files/file_dl_42":
			atomic.AddInt32(&downloadFileCalled, 1)
			w.Header().Set("Content-Type", "text/csv")
			_, _ = w.Write([]byte(fileContent))
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
		MaxAttachmentSizeBytes:    25 * 1024 * 1024,
		SandboxEnabled:            true,
		SandboxDrivers:            []string{"bwrap"},
		SandboxMaxLifetime:        30 * time.Minute,
		SandboxDefaultExecTimeout: 1 * time.Minute,
		SandboxMaxExecTimeout:     10 * time.Minute,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := NewMemoryStoreProvider(gw.MemoryManager(), cfg.DataDir)
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel))
	gw.SetFSMEngine(fsmEngine)

	mockDriver := &mockGatewaySandboxDriver{}
	sbxMgr := sandbox.NewManager(cfg.SandboxConfig(), []sandbox.Driver{mockDriver})
	defer func() { _ = sbxMgr.Close() }()
	gw.SetSandboxManager(sbxMgr)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	// Create running sandbox for user "u1"
	_, err = sbxMgr.RequestSandbox(ctx, "u1", "dm1", sandbox.RequestParams{
		Driver:      sandbox.DriverBwrap,
		NetworkMode: sandbox.NetworkNone,
	})
	require.NoError(t, err)
	_, err = sbxMgr.ApproveSandbox(ctx, "u1")
	require.NoError(t, err)

	wsDir, err := sbxMgr.UserWorkspaceDir("u1")
	require.NoError(t, err)

	// User sends message with attachment
	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "dm1",
		UserID:    "u1",
		Content:   "Please analyze this data file",
		Timestamp: time.Now().Unix(),
		Attachments: []models.Attachment{
			{
				Type:     models.AttachmentTypeFile,
				Name:     "input.csv",
				MimeType: "text/csv",
				FileID:   "file_dl_42",
			},
		},
	})
	require.NoError(t, err)

	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "Downloaded input.csv to data/input.csv")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for bot response")
	}

	assert.Equal(t, int32(2), atomic.LoadInt32(&llmCallCount))
	assert.GreaterOrEqual(t, atomic.LoadInt32(&downloadFileCalled), int32(1))

	// Verify file was written inside sandbox workspace
	savedContent, err := os.ReadFile(filepath.Join(wsDir, "data", "input.csv"))
	require.NoError(t, err)
	assert.Equal(t, fileContent, string(savedContent))

	// Verify attachment descriptor in chatcontext
	entries := gw.contextManager.GetOrCreate("dm1").Entries()
	require.NotEmpty(t, entries)
	assert.Contains(t, entries[0].Content, "file_dl_42")
	assert.Contains(t, entries[0].Content, "[Attachment: input.csv (id: file_dl_42, type: text/csv)]")
}

func TestGateway_InteractiveSession_ConfiguredKnowledgeBudgetLimits(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32
	var secondLoadErrorSeen int32

	var mem1ID, mem2ID string

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if count == 1 {
			// First call: call load_memory for mem1ID
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_load_1",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "load_memory",
										Arguments: fmt.Sprintf(`{"memory_id":%q}`, mem1ID),
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		if count == 2 {
			// Verify first tool result succeeded
			for _, m := range req.Messages {
				if m.Role == openai.ChatMessageRoleTool && m.ToolCallID == "call_load_1" {
					if !strings.Contains(m.Content, "First memory content") {
						t.Errorf("expected first tool output to contain memory content, got %s", m.Content)
					}
				}
			}

			// Call load_memory for mem2ID
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_load_2",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "load_memory",
										Arguments: fmt.Sprintf(`{"memory_id":%q}`, mem2ID),
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		// Third call: check tool output for second tool call
		for _, m := range req.Messages {
			if m.Role == openai.ChatMessageRoleTool && m.ToolCallID == "call_load_2" {
				if strings.Contains(m.Content, "budget exceeded") || strings.Contains(m.Content, "limit 1 reached") {
					atomic.StoreInt32(&secondLoadErrorSeen, 1)
				}
			}
		}

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Finished testing configured memory budget limits.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	upgrader := websocket.Upgrader{}
	sentMsgs := make(chan models.ClientMessage, 10)

	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{
				ID:       "bot",
				UserName: "bot",
			})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{
				{ID: "bot", UserName: "bot"},
				{ID: "u1", UserName: "alice"},
			})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{
				{ID: "dm_custom_budget", IsDM: true, TargetUserID: "u1"},
			})
		case "/api/chat":
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                 besedkaServer.URL,
		BesedkaAPIKey:              "test-key",
		OpenAIAPIKey:               "test-key",
		OpenAIBaseURL:              llmServer.URL,
		OpenAIModel:                "test-model",
		BotHandle:                  "@bot",
		DataDir:                    tempDir,
		TownhallToolMaxIterations:  10,
		DMToolMaxIterations:        20,
		TownhallMaxParagraphs:      5,
		DMMaxParagraphs:            10,
		MsgRingBufferSize:          10,
		KnowledgeMaxLoadedMemories: 1, // Configured non-default limit: 1 memory only!
		KnowledgeMaxDiscoveryLimit: 15,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := gw.StoreProvider()
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel), fsm.WithKnowledgeBudgetLimits(gw.ToolsRegistry().KnowledgeLimits()))
	gw.SetFSMEngine(fsmEngine)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	// Pre-seed two memories in dm_custom_budget directly via KnowledgeStore
	kStore, err := storeProv.GetKnowledgeStore(ctx, "dm_custom_budget", true)
	require.NoError(t, err)

	seq := int64(10)
	item1, ver1, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_custom_budget",
		UserID: "u1",
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "First memory content",
		Confidence: 1.0,
		Provenance: knowledge.Provenance{ChatID: "dm_custom_budget", UserID: "u1", SourceMessageSeq: &seq, FSMRunID: "run_init"},
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, ver1.ID, "u1"))
	mem1ID = item1.ID

	item2, ver2, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: "dm_custom_budget",
		UserID: "u1",
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "Second memory content",
		Confidence: 1.0,
		Provenance: knowledge.Provenance{ChatID: "dm_custom_budget", UserID: "u1", SourceMessageSeq: &seq, FSMRunID: "run_init"},
	})
	require.NoError(t, err)
	require.NoError(t, kStore.ApproveVersion(ctx, ver2.ID, "u1"))
	mem2ID = item2.ID

	// Trigger interactive message in DM
	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "dm_custom_budget",
		UserID:    "u1",
		Content:   "load memories for me",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "Finished testing configured memory budget limits")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for bot response")
	}

	assert.Equal(t, int32(3), atomic.LoadInt32(&llmCallCount))
	assert.Equal(t, int32(1), atomic.LoadInt32(&secondLoadErrorSeen), "second load_memory must fail with budget exceeded in interactive session")
}

func TestGateway_FSMToolLoop_SandboxDestroyAndRequestNew(t *testing.T) {
	tempDir := t.TempDir()
	sentMsgs := make(chan models.ClientMessage, 20)
	var llmCallCount int32
	var turn1SawDestroy bool
	var turn1SawRequest bool
	var turn2SawDestroy bool
	var turn2SawRequest bool

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if count == 1 {
			// Turn 1: user had running sandbox, so sandbox_request should be absent and sandbox_destroy should be present
			for _, tool := range req.Tools {
				if tool.Function.Name == "sandbox_destroy" {
					turn1SawDestroy = true
				}
				if tool.Function.Name == "sandbox_request" {
					turn1SawRequest = true
				}
			}
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_destroy_old",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "sandbox_destroy",
										Arguments: "{}",
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		if count == 2 {
			// Turn 2: old sandbox was destroyed in turn 1, so tool definitions should be dynamically refreshed:
			// sandbox_request should now be available!
			for _, tool := range req.Tools {
				if tool.Function.Name == "sandbox_destroy" {
					turn2SawDestroy = true
				}
				if tool.Function.Name == "sandbox_request" {
					turn2SawRequest = true
				}
			}
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_request_new",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "sandbox_request",
										Arguments: `{"driver":"bwrap","network":"none","reason":"Go calculation"}`,
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		// Turn 3: LLM receives result of sandbox_request and finishes
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Sandbox request submitted.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot-id", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{{ID: "townhall"}, {ID: "dm_bot-id_u1", IsDM: true}})
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
		SandboxEnabled:            true,
		SandboxDrivers:            []string{"bwrap"},
		SandboxMaxLifetime:        30 * time.Minute,
		SandboxDefaultExecTimeout: 1 * time.Minute,
		SandboxMaxExecTimeout:     10 * time.Minute,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := NewMemoryStoreProvider(gw.MemoryManager(), cfg.DataDir)
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel))
	gw.SetFSMEngine(fsmEngine)

	mockDriver := &mockGatewaySandboxDriver{}
	sbxMgr := sandbox.NewManager(cfg.SandboxConfig(), []sandbox.Driver{mockDriver})
	defer func() { _ = sbxMgr.Close() }()
	gw.SetSandboxManager(sbxMgr)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	// User "u1" already has a running sandbox
	_, err = sbxMgr.RequestSandbox(ctx, "u1", "dm_bot-id_u1", sandbox.RequestParams{
		Driver:      sandbox.DriverBwrap,
		NetworkMode: sandbox.NetworkNone,
		Reason:      "initial python sandbox",
	})
	require.NoError(t, err)
	_, err = sbxMgr.ApproveSandbox(ctx, "u1")
	require.NoError(t, err)

	sbxStatus, ok := sbxMgr.GetStatus("u1")
	require.True(t, ok)
	require.Equal(t, sandbox.StatusRunning, sbxStatus.Status)

	// User sends message asking to destroy and request a new go sandbox
	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "dm_bot-id_u1",
		UserID:    "u1",
		Content:   "destroy current sandbox and create a go sandbox",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	// The bot should have sent the approval card via websocket
	select {
	case cardMsg := <-sentMsgs:
		assert.Contains(t, cardMsg.Content, "Sandbox Approval Requested")
		assert.Contains(t, cardMsg.Content, "/sandbox approve")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for sandbox approval card")
	}

	// Verify tool definitions exposed in turn 1 vs turn 2
	assert.True(t, turn1SawDestroy, "turn 1 should expose sandbox_destroy")
	assert.False(t, turn1SawRequest, "turn 1 should NOT expose sandbox_request while sandbox is running")
	assert.False(t, turn2SawDestroy, "turn 2 should NOT expose sandbox_destroy after old sandbox was destroyed")
	assert.True(t, turn2SawRequest, "turn 2 should expose sandbox_request after old sandbox was destroyed")

	// Verify pending sandbox request was created in sandbox manager
	pending, ok := sbxMgr.GetStatus("u1")
	require.True(t, ok, "pending sandbox request must exist in sandbox manager")
	assert.Equal(t, sandbox.StatusPendingApproval, pending.Status)
	assert.Equal(t, "Go calculation", pending.Reason)

	// Now user sends /sandbox approve
	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "dm_bot-id_u1",
		UserID:    "u1",
		Content:   "/sandbox approve",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	// Bot should confirm sandbox approval
	select {
	case approveReply := <-sentMsgs:
		assert.Contains(t, approveReply.Content, "Sandbox created successfully")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for approval confirmation message")
	}

	// Verify user now has the new approved running sandbox
	newStatus, ok := sbxMgr.GetStatus("u1")
	require.True(t, ok)
	assert.Equal(t, sandbox.StatusRunning, newStatus.Status)
	assert.Equal(t, "Go calculation", newStatus.Reason)
}

func TestGateway_FSMToolLoop_KnowledgeProposalProvenance_Integration(t *testing.T) {
	tempDir := t.TempDir()
	var llmCallCount int32

	llmServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&llmCallCount, 1)

		var req openai.ChatCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if count == 1 {
			// Model calls propose_memory
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_prop_1",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "propose_memory",
										Arguments: `{"type":"preference","content":"User prefers Go over Python"}`,
									},
								},
							},
						},
					},
				},
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}

		// Second turn: final response
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "I have proposed saving your preference.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer llmServer.Close()

	sentMsgs := make(chan models.ClientMessage, 10)
	besedkaServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			_ = json.NewEncoder(w).Encode(models.User{ID: "bot_1", DisplayName: "Bob", UserName: "bot"})
		case "/api/users":
			_ = json.NewEncoder(w).Encode([]models.User{{ID: "u1", DisplayName: "Alice"}})
		case "/api/chats":
			_ = json.NewEncoder(w).Encode([]models.Chat{{ID: "townhall"}, {ID: "dm_bot_1_u1", IsDM: true, TargetUserID: "u1"}})
		case "/api/chat":
			upgrader := websocket.Upgrader{}
			c, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			for {
				var cm models.ClientMessage
				if err := c.ReadJSON(&cm); err != nil {
					return
				}
				sentMsgs <- cm
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer besedkaServer.Close()

	cfg := &config.Config{
		BesedkaURL:                besedkaServer.URL,
		BesedkaAPIKey:             "test-key",
		OpenAIAPIKey:              "test-key",
		OpenAIBaseURL:             llmServer.URL,
		OpenAIModel:               "test-model",
		BotHandle:                 "@bot",
		DataDir:                   tempDir,
		TownhallToolMaxIterations: 10,
		DMToolMaxIterations:       20,
		TownhallMaxParagraphs:     5,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         10,
	}

	llmClient := llm.NewClient(cfg, llmServer.Client())
	gw := NewGateway(cfg, llmClient)
	defer gw.Stop()
	gw.httpClient = besedkaServer.Client()

	storeProv := NewMemoryStoreProvider(gw.MemoryManager(), cfg.DataDir)
	fsmEngine := fsm.NewEngine(storeProv, llmClient, gw.ToolsRegistry(), fsm.WithDefaultModel(cfg.OpenAIModel))
	gw.SetFSMEngine(fsmEngine)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, gw.DialWebSocket(ctx))
	_, err := gw.FetchBotUser(ctx)
	require.NoError(t, err)

	err = gw.ProcessMessage(ctx, models.Message{
		ChatID:    "dm_bot_1_u1",
		UserID:    "u1",
		Seq:       42,
		Content:   "Remember that I prefer Go",
		Timestamp: time.Now().Unix(),
	})
	require.NoError(t, err)

	select {
	case reply := <-sentMsgs:
		assert.Contains(t, reply.Content, "I have proposed saving your preference.")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for bot response with memory proposal")
	}

	// Verify proposal exists in knowledge store and has correct provenance (SourceMessageSeq: 42, non-empty FSMRunID)
	kStore, err := storeProv.GetKnowledgeStore(ctx, "dm_bot_1_u1", true)
	require.NoError(t, err)
	items, err := kStore.ListItems(ctx, "dm_bot_1_u1", knowledge.KindMemory, "pending")
	require.NoError(t, err)
	require.Len(t, items, 1)
	vers, err := kStore.ListMemoryVersions(ctx, items[0].ID)
	require.NoError(t, err)
	require.Len(t, vers, 1)
	memVer := vers[0]
	require.NotNil(t, memVer.Provenance.SourceMessageSeq)
	assert.Equal(t, int64(42), *memVer.Provenance.SourceMessageSeq)
	assert.NotEmpty(t, memVer.Provenance.FSMRunID)
}
