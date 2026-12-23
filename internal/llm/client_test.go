package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGenerateResponseSuccess(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/chat/completions", r.URL.Path)
		assert.Equal(t, "Bearer test-api-key", r.Header.Get("Authorization"))
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var req openai.ChatCompletionRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)
		assert.Equal(t, "gpt-4o-mini", req.Model)
		require.Len(t, req.Messages, 2)
		assert.Equal(t, openai.ChatMessageRoleSystem, req.Messages[0].Role)
		assert.Equal(t, "You are a helpful assistant.", req.Messages[0].Content)
		assert.Equal(t, openai.ChatMessageRoleUser, req.Messages[1].Role)
		assert.Equal(t, "Hello", req.Messages[1].Content)

		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: req.Model,
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Hello from OpenAI!",
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-api-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	reply, err := client.GenerateResponse(context.Background(), "You are a helpful assistant.", "Hello")
	require.NoError(t, err)
	assert.Equal(t, "Hello from OpenAI!", reply)
}

func TestGenerateResponseRetrySuccess(t *testing.T) {
	var attempts int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&attempts, 1)
		if count < 3 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			_ = json.NewEncoder(w).Encode(openai.APIError{
				Message: "Internal server error",
				Code:    "500",
			})
			return
		}

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Recovered reply",
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	reply, err := client.GenerateResponse(context.Background(), "", "Hello")
	require.NoError(t, err)
	assert.Equal(t, "Recovered reply", reply)
	assert.Equal(t, int32(3), atomic.LoadInt32(&attempts))
}

func TestGenerateResponseRetryExhausted(t *testing.T) {
	var attempts int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_ = json.NewEncoder(w).Encode(openai.APIError{
			Message: "Service Unavailable",
			Code:    "503",
		})
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	_, err := client.GenerateResponse(context.Background(), "", "Hello")
	assert.ErrorContains(t, err, "request failed after 3 retries")
	assert.Equal(t, int32(4), atomic.LoadInt32(&attempts))
}

func TestGenerateChatResponseMultiTurn(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req openai.ChatCompletionRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)
		require.Len(t, req.Messages, 3)
		assert.Equal(t, openai.ChatMessageRoleSystem, req.Messages[0].Role)
		assert.Equal(t, openai.ChatMessageRoleUser, req.Messages[1].Role)
		assert.Equal(t, openai.ChatMessageRoleAssistant, req.Messages[2].Role)

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Turn 3 reply",
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-api-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	reply, err := client.GenerateChatResponse(context.Background(), []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleSystem, Content: "sys"},
		{Role: openai.ChatMessageRoleUser, Content: "u1"},
		{Role: openai.ChatMessageRoleAssistant, Content: "a1"},
	})
	require.NoError(t, err)
	assert.Equal(t, "Turn 3 reply", reply)
}

func TestGenerateChatResponseWithTools(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req openai.ChatCompletionRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)

		require.Len(t, req.Tools, 1)
		assert.Equal(t, openai.ToolTypeFunction, req.Tools[0].Type)
		assert.Equal(t, "get_weather", req.Tools[0].Function.Name)

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role: openai.ChatMessageRoleAssistant,
						ToolCalls: []openai.ToolCall{
							{
								ID:   "call_123",
								Type: openai.ToolTypeFunction,
								Function: openai.FunctionCall{
									Name:      "get_weather",
									Arguments: `{"location":"Tokyo"}`,
								},
							},
						},
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	tools := []openai.Tool{
		{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "get_weather",
				Description: "Get weather for a location",
				Parameters:  json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}}}`),
			},
		},
	}

	resp, err := client.GenerateChatResponseWithTools(context.Background(), []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleUser, Content: "What is the weather in Tokyo?"},
	}, tools)

	require.NoError(t, err)
	require.Len(t, resp.Choices, 1)
	require.Len(t, resp.Choices[0].Message.ToolCalls, 1)
	assert.Equal(t, "get_weather", resp.Choices[0].Message.ToolCalls[0].Function.Name)
	assert.Equal(t, `{"location":"Tokyo"}`, resp.Choices[0].Message.ToolCalls[0].Function.Arguments)
}

type mockToolExecutor struct {
	executeFunc func(ctx context.Context, name, argsJSON string) (string, error)
}

func (m *mockToolExecutor) Execute(ctx context.Context, name, argsJSON string) (string, error) {
	return m.executeFunc(ctx, name, argsJSON)
}

func TestGenerateChatResponseWithToolLoop_Success(t *testing.T) {
	var callCount int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req openai.ChatCompletionRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)

		count := atomic.AddInt32(&callCount, 1)
		w.Header().Set("Content-Type", "application/json")

		if count == 1 {
			// First turn: LLM calls web_search
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Index: 0,
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   "call_search_1",
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "web_search",
										Arguments: `{"query":"golang 1.26"}`,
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

		// Second turn: Verify tool response message is included in request
		require.GreaterOrEqual(t, len(req.Messages), 3)
		lastMsg := req.Messages[len(req.Messages)-1]
		assert.Equal(t, openai.ChatMessageRoleTool, lastMsg.Role)
		assert.Equal(t, "call_search_1", lastMsg.ToolCallID)
		assert.Contains(t, lastMsg.Content, "Go 1.26 release notes")

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Go 1.26 has been released with many improvements.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	tools := []openai.Tool{
		{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name: "web_search",
			},
		},
	}

	executor := &mockToolExecutor{
		executeFunc: func(ctx context.Context, name, argsJSON string) (string, error) {
			assert.Equal(t, "web_search", name)
			return `{"results": [{"title": "Go 1.26", "content": "Go 1.26 release notes"}]}`, nil
		},
	}

	reply, err := client.GenerateChatResponseWithToolLoop(
		context.Background(),
		[]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "What is in Go 1.26?"}},
		tools,
		executor,
		5,
	)

	require.NoError(t, err)
	assert.Equal(t, "Go 1.26 has been released with many improvements.", reply)
	assert.Equal(t, int32(2), atomic.LoadInt32(&callCount))
}

func TestGenerateChatResponseWithToolLoop_GracefulSynthesisOnMaxIterations(t *testing.T) {
	var callCount int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		currentCall := atomic.AddInt32(&callCount, 1)
		w.Header().Set("Content-Type", "application/json")

		if currentCall <= 2 {
			// Turns 1 and 2: Model requests tool calls
			resp := openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{
					{
						Index: 0,
						Message: openai.ChatCompletionMessage{
							Role: openai.ChatMessageRoleAssistant,
							ToolCalls: []openai.ToolCall{
								{
									ID:   fmt.Sprintf("call_%d", currentCall),
									Type: openai.ToolTypeFunction,
									Function: openai.FunctionCall{
										Name:      "web_search",
										Arguments: `{"query":"ongoing search"}`,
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

		// Turn 3: Final graceful synthesis turn (tools should be nil/empty)
		var bodyMap map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&bodyMap)
		tools := bodyMap["tools"]
		assert.Nil(t, tools, "final synthesis call should have tools disabled")

		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Synthesized summary after reaching tool iteration limit.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	executor := &mockToolExecutor{
		executeFunc: func(ctx context.Context, name, argsJSON string) (string, error) {
			return `{"results": [{"title": "Search Result", "content": "Some info"}]}`, nil
		},
	}

	reply, err := client.GenerateChatResponseWithToolLoop(
		context.Background(),
		[]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Find details"}},
		[]openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "web_search"}}},
		executor,
		2,
	)

	require.NoError(t, err)
	assert.Equal(t, "Synthesized summary after reaching tool iteration limit.", reply)
	assert.Equal(t, int32(3), atomic.LoadInt32(&callCount))
}

func TestGenerateChatResponseWithToolLoop_GeminiThoughtSignaturePreservation(t *testing.T) {
	var turn int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		currentTurn := atomic.AddInt32(&turn, 1)
		w.Header().Set("Content-Type", "application/json")

		if currentTurn == 1 {
			// Turn 1: Return tool call with Gemini thought_signature in JSON
			rawResp := `{
				"id": "chatcmpl-gemini",
				"choices": [
					{
						"index": 0,
						"message": {
							"role": "assistant",
							"tool_calls": [
								{
									"id": "call_gemini_search",
									"type": "function",
									"function": {
										"name": "web_search",
										"arguments": "{\"query\":\"lombok fire\"}"
									},
									"thought_signature": "gemini_thought_sig_secret_xyz"
								}
							],
							"extra_content": {
								"google": {
									"thought_signature": "gemini_thought_sig_secret_xyz"
								}
							}
						}
					}
				]
			}`
			_, _ = w.Write([]byte(rawResp))
			return
		}

		// Turn 2: Verify outgoing JSON contains thought_signature
		var bodyMap map[string]interface{}
		err := json.NewDecoder(r.Body).Decode(&bodyMap)
		require.NoError(t, err)

		messages, ok := bodyMap["messages"].([]interface{})
		require.True(t, ok)
		require.GreaterOrEqual(t, len(messages), 3)

		// Find assistant message with tool calls
		var foundThoughtSig bool
		for _, mVal := range messages {
			m, ok := mVal.(map[string]interface{})
			if !ok || m["role"] != "assistant" {
				continue
			}
			toolCalls, ok := m["tool_calls"].([]interface{})
			if !ok || len(toolCalls) == 0 {
				continue
			}
			tc := toolCalls[0].(map[string]interface{})
			if tc["thought_signature"] == "gemini_thought_sig_secret_xyz" {
				foundThoughtSig = true
			}
		}
		assert.True(t, foundThoughtSig, "expected thought_signature to be re-injected into outgoing request")

		finalResp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Here is the information about the fire in Lombok.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(finalResp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gemini-3.7-flash",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	executor := &mockToolExecutor{
		executeFunc: func(ctx context.Context, name, argsJSON string) (string, error) {
			return `{"results":[{"title":"Lombok Fire","content":"Details about the fire..."}]}`, nil
		},
	}

	reply, err := client.GenerateChatResponseWithToolLoop(
		context.Background(),
		[]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "What happened with the fire in Lombok?"}},
		[]openai.Tool{{Type: openai.ToolTypeFunction, Function: &openai.FunctionDefinition{Name: "web_search"}}},
		executor,
		5,
	)

	require.NoError(t, err)
	assert.Equal(t, "Here is the information about the fire in Lombok.", reply)
	assert.Equal(t, int32(2), atomic.LoadInt32(&turn))
}

func TestCreateChatCompletion_ContextCanceledNoRetry(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gpt-4o-mini",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, server.Client())
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // canceled before or during call

	_, err := client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{})
	assert.ErrorIs(t, err, context.Canceled)
	assert.True(t, atomic.LoadInt32(&attempts) <= 1)
}

func TestCreateChatCompletion_RequestTimeoutFailsImmediately(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		time.Sleep(250 * time.Millisecond)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:      "test-key",
		OpenAIModel:       "gpt-4o-mini",
		OpenAIBaseURL:     server.URL,
		LLMRequestTimeout: 100 * time.Millisecond,
	}

	client := NewClient(cfg, nil)
	_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.Error(t, err)

	var timeoutErr *TimeoutError
	require.ErrorAs(t, err, &timeoutErr)
	assert.Equal(t, TimeoutKindRequest, timeoutErr.Kind)
	assert.Equal(t, 100*time.Millisecond, timeoutErr.Limit)
	assert.Equal(t, "LLM API timeout (100ms): request exceeded deadline", err.Error())
	assert.Equal(t, int32(1), atomic.LoadInt32(&attempts), "request timeout must not be retried")
}

func TestCreateChatCompletion_PerRequestTimeoutDoesNotAccumulateAcrossCalls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(60 * time.Millisecond)
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "ok"}},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:      "test-key",
		OpenAIModel:       "gpt-4o-mini",
		OpenAIBaseURL:     server.URL,
		LLMRequestTimeout: 100 * time.Millisecond,
	}

	client := NewClient(cfg, nil)
	parentCtx := context.Background()

	// Call 1 takes 60ms (< 100ms timeout) -> succeeds
	resp1, err1 := client.CreateChatCompletion(parentCtx, openai.ChatCompletionRequest{})
	require.NoError(t, err1)
	assert.Equal(t, "ok", resp1.Choices[0].Message.Content)

	// Call 2 also takes 60ms (cumulative 120ms > 100ms) -> must still succeed because timeout is per-request
	resp2, err2 := client.CreateChatCompletion(parentCtx, openai.ChatCompletionRequest{})
	require.NoError(t, err2)
	assert.Equal(t, "ok", resp2.Choices[0].Message.Content)
}

func TestCreateChatCompletion_FirstByteTimeoutRetriedOnce(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&attempts, 1)
		if count == 1 {
			time.Sleep(250 * time.Millisecond)
			return
		}
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Recovered from first-byte timeout",
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:        "test-key",
		OpenAIModel:         "gpt-4o-mini",
		OpenAIBaseURL:       server.URL,
		LLMRequestTimeout:   5 * time.Second,
		LLMFirstByteTimeout: 100 * time.Millisecond,
		LLMRetryOnTimeout:   true,
	}

	client := NewClient(cfg, nil)
	resp, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, "Recovered from first-byte timeout", resp.Choices[0].Message.Content)
	assert.Equal(t, int32(2), atomic.LoadInt32(&attempts))
}

func TestCreateChatCompletion_FirstByteTimeoutExhausted(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		time.Sleep(250 * time.Millisecond)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:        "test-key",
		OpenAIModel:         "gpt-4o-mini",
		OpenAIBaseURL:       server.URL,
		LLMRequestTimeout:   5 * time.Second,
		LLMFirstByteTimeout: 100 * time.Millisecond,
		LLMRetryOnTimeout:   true,
	}

	client := NewClient(cfg, nil)
	_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.Error(t, err)

	var timeoutErr *TimeoutError
	require.ErrorAs(t, err, &timeoutErr)
	assert.Equal(t, TimeoutKindFirstByte, timeoutErr.Kind)
	assert.Equal(t, 100*time.Millisecond, timeoutErr.Limit)
	assert.Equal(t, "LLM API first-byte timeout (100ms): server did not return response headers within timeout", err.Error())
	assert.Equal(t, int32(2), atomic.LoadInt32(&attempts), "first-byte timeout allows at most one retry (2 attempts total)")
}

type llmTestTransport func(*http.Request) (*http.Response, error)

func (f llmTestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestRetryOnTimeoutDisabled(t *testing.T) {
	calls := map[string]func(*Client) error{
		"chat": func(client *Client) error {
			_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
			return err
		},
		"embeddings": func(client *Client) error {
			_, err := client.CreateEmbeddings(context.Background(), []string{"hello"}, "embedding-model")
			return err
		},
	}
	for name, call := range calls {
		t.Run(name, func(t *testing.T) {
			for _, tc := range []struct {
				name string
				err  error
				kind TimeoutKind
			}{
				{"first byte", errors.New("net/http: timeout awaiting response headers"), TimeoutKindFirstByte},
				{"request", context.DeadlineExceeded, TimeoutKindRequest},
			} {
				t.Run(tc.name, func(t *testing.T) {
					attempts := 0
					client := NewClient(&config.Config{LLMRetryOnTimeout: false}, &http.Client{
						Transport: llmTestTransport(func(*http.Request) (*http.Response, error) {
							attempts++
							return nil, tc.err
						}),
					})
					var timeout *TimeoutError
					require.ErrorAs(t, call(client), &timeout)
					assert.Equal(t, tc.kind, timeout.Kind)
					assert.Equal(t, 1, attempts)
				})
			}
		})
	}
}

func TestRetryOnTimeoutDisabledStillRetriesTransientErrors(t *testing.T) {
	attempts := 0
	client := NewClient(&config.Config{LLMRetryOnTimeout: false}, &http.Client{
		Transport: llmTestTransport(func(*http.Request) (*http.Response, error) {
			attempts++
			record := httptest.NewRecorder()
			switch attempts {
			case 1:
				return nil, syscall.ECONNREFUSED
			case 2:
				record.WriteHeader(http.StatusTooManyRequests)
			case 3:
				record.WriteHeader(http.StatusServiceUnavailable)
			default:
				_, err := record.WriteString(`{"choices":[{"message":{"role":"assistant","content":"recovered"}}]}`)
				require.NoError(t, err)
			}
			return record.Result(), nil
		}),
	})
	response, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.NoError(t, err)
	assert.Equal(t, "recovered", response.Choices[0].Message.Content)
	assert.Equal(t, 4, attempts)
}

func TestCreateChatCompletion_RetryOnTimeoutDisabledWithCallerDeadline(t *testing.T) {
	attempts := 0
	client := NewClient(&config.Config{LLMRetryOnTimeout: false}, &http.Client{
		Transport: llmTestTransport(func(req *http.Request) (*http.Response, error) {
			attempts++
			<-req.Context().Done()
			return nil, req.Context().Err()
		}),
	})
	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Millisecond)
	defer cancel()
	_, err := client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{})
	assert.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Equal(t, 1, attempts)
}

func TestCreateEmbeddings_RequestTimeoutFailsImmediately(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		time.Sleep(250 * time.Millisecond)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:      "test-key",
		EmbeddingModel:    "text-embedding-3-small",
		OpenAIBaseURL:     server.URL,
		LLMRequestTimeout: 100 * time.Millisecond,
	}

	client := NewClient(cfg, nil)
	_, err := client.CreateEmbeddings(context.Background(), []string{"test"}, "text-embedding-3-small")
	require.Error(t, err)

	var timeoutErr *TimeoutError
	require.ErrorAs(t, err, &timeoutErr)
	assert.Equal(t, TimeoutKindRequest, timeoutErr.Kind)
	assert.Equal(t, "LLM API timeout (100ms): request exceeded deadline", err.Error())
	assert.Equal(t, int32(1), atomic.LoadInt32(&attempts))
}

func TestGeminiTransport_BodyReadFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		// Close underlying connection abruptly to cause body read error
		hj, ok := w.(http.Hijacker)
		if ok {
			conn, _, _ := hj.Hijack()
			_ = conn.Close()
		}
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gemini-3.7-flash",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, nil)
	_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.Error(t, err)
}

func TestGeminiTransport_StalledBodyReadTimeout(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		// Write partial JSON then hang past request timeout
		_, _ = w.Write([]byte(`{"choices":[`))
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		time.Sleep(100 * time.Millisecond)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:      "test-key",
		OpenAIModel:       "gemini-3.7-flash",
		OpenAIBaseURL:     server.URL,
		LLMRequestTimeout: 30 * time.Millisecond,
	}

	client := NewClient(cfg, nil)
	_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.Error(t, err)

	var timeoutErr *TimeoutError
	require.ErrorAs(t, err, &timeoutErr)
	assert.Equal(t, TimeoutKindRequest, timeoutErr.Kind)
	assert.Equal(t, "LLM API timeout (30ms): request exceeded deadline", err.Error())
	assert.ErrorIs(t, timeoutErr.Cause, context.DeadlineExceeded)
	assert.Equal(t, int32(1), atomic.LoadInt32(&attempts), "request timeout on stalled body must not retry")
}

func TestNewClient_ConfigTimeoutPrecedenceAndTransportImmutability(t *testing.T) {
	defaultTransport, ok := http.DefaultTransport.(*http.Transport)
	require.True(t, ok)
	origDefaultHeaderTimeout := defaultTransport.ResponseHeaderTimeout

	cfg := &config.Config{
		OpenAIAPIKey:        "test-key",
		LLMRequestTimeout:   10 * time.Minute,
		LLMFirstByteTimeout: 2 * time.Minute,
	}

	injectedClient := &http.Client{
		Timeout: 15 * time.Second, // 15s from bootstrap must NOT override 10m
	}

	client := NewClient(cfg, injectedClient)
	assert.Equal(t, 10*time.Minute, client.requestTimeout)
	assert.Equal(t, 2*time.Minute, client.firstByteTimeout)

	// Ensure shared http.DefaultTransport was not modified
	assert.Equal(t, origDefaultHeaderTimeout, defaultTransport.ResponseHeaderTimeout)
}

func TestClassifyTimeout_ProviderErrorNotClassifiedAsClientTimeout(t *testing.T) {
	var attempts int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&attempts, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"error": map[string]interface{}{
				"message": "context deadline exceeded in remote cluster",
				"code":    500,
			},
		})
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gemini-3.7-flash",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, nil)
	_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{})
	require.Error(t, err)

	var timeoutErr *TimeoutError
	assert.False(t, errors.As(err, &timeoutErr), "upstream 500 error containing deadline exceeded text must NOT be classified as TimeoutError")
	assert.Equal(t, int32(4), atomic.LoadInt32(&attempts), "500 server error should retry normally")
}

func TestGeminiTransport_ReasoningNormalization(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		// Simulate a Gemini/vLLM response that includes "thought" and one that already has "reasoning_content"
		respJSON := `{
			"id": "chatcmpl-test",
			"object": "chat.completion",
			"created": 1234567890,
			"model": "gemini-2.5-flash",
			"choices": [
				{
					"index": 0,
					"message": {
						"role": "assistant",
						"content": "Hello world",
						"thought": "Let's think carefully step by step."
					},
					"finish_reason": "stop"
				}
			]
		}`
		_, _ = w.Write([]byte(respJSON))
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "gemini-2.5-flash",
		OpenAIBaseURL: server.URL,
	}

	client := NewClient(cfg, nil)
	resp, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Model: "gemini-2.5-flash",
		Messages: []openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleUser, Content: "Hi"},
		},
	})
	require.NoError(t, err)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "Let's think carefully step by step.", resp.Choices[0].Message.ReasoningContent)
	assert.Equal(t, "Hello world", resp.Choices[0].Message.Content)
}

func TestGeminiTransport_ReasoningBudgetInjection(t *testing.T) {
	var captured []map[string]interface{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		bodyBytes, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var m map[string]interface{}
		require.NoError(t, json.Unmarshal(bodyBytes, &m))
		captured = append(captured, m)

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-budget",
			"object":"chat.completion",
			"created":1234567890,
			"model":"qwen4",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
		}`))
	}))
	defer server.Close()

	t.Run("qwen4 defaults to 1024 when unset and skips on reasoning_effort none", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:  "test-key",
			OpenAIModel:   "qwen4-35B-A3B",
			OpenAIBaseURL: server.URL,
		}
		client := NewClient(cfg, nil)

		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Normal"}},
		})
		require.NoError(t, err)

		_, err = client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:           "qwen4-35B-A3B",
			ReasoningEffort: "none",
			Messages:        []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Compact"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 2)
		assert.Equal(t, float64(1024), captured[0]["reasoning_budget_tokens"])
		_, hasBudgetOnNoReasoning := captured[1]["reasoning_budget_tokens"]
		assert.False(t, hasBudgetOnNoReasoning)
		assert.Equal(t, "none", captured[1]["reasoning_effort"])
	})

	t.Run("qwen4 explicit zero disables injection", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:               "test-key",
			OpenAIModel:                "qwen4-35B-A3B",
			OpenAIBaseURL:              server.URL,
			LLMReasoningBudgetTokens:   0,
			LLMReasoningBudgetExplicit: true,
		}
		client := NewClient(cfg, nil)

		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Normal"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 1)
		_, exists := captured[0]["reasoning_budget_tokens"]
		assert.False(t, exists)
	})

	t.Run("qwen4 explicit 512 overrides default", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:               "test-key",
			OpenAIModel:                "qwen4-35B-A3B",
			OpenAIBaseURL:              server.URL,
			LLMReasoningBudgetTokens:   512,
			LLMReasoningBudgetExplicit: true,
		}
		client := NewClient(cfg, nil)

		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Normal"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 1)
		assert.Equal(t, float64(512), captured[0]["reasoning_budget_tokens"])
	})

	t.Run("WithSkipReasoningBudget suppresses Qwen4 default injection", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:  "test-key",
			OpenAIModel:   "qwen4-35B-A3B",
			OpenAIBaseURL: server.URL,
		}
		client := NewClient(cfg, nil)

		_, err := client.CreateChatCompletion(WithSkipReasoningBudget(context.Background()), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Compact retry"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 1)
		_, exists := captured[0]["reasoning_budget_tokens"]
		assert.False(t, exists)
	})

	t.Run("LLMReasoningEffort injects low, preserves per-call none, skips under context flag, and suppresses qwen4 budget when none", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:       "test-key",
			OpenAIModel:        "gemini-helium",
			OpenAIBaseURL:      server.URL,
			LLMReasoningEffort: "low",
		}
		client := NewClient(cfg, nil)

		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "gemini-helium",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Normal"}},
		})
		require.NoError(t, err)

		_, err = client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:           "gemini-helium",
			ReasoningEffort: "none",
			Messages:        []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Compact"}},
		})
		require.NoError(t, err)

		_, err = client.CreateChatCompletion(WithSkipReasoningBudget(context.Background()), openai.ChatCompletionRequest{
			Model:    "gemini-helium",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Compact retry"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 3)
		assert.Equal(t, "low", captured[0]["reasoning_effort"])
		assert.Equal(t, "none", captured[1]["reasoning_effort"])
		_, hasEffortOnSkip := captured[2]["reasoning_effort"]
		assert.False(t, hasEffortOnSkip)

		captured = nil
		qwenCfg := &config.Config{
			OpenAIAPIKey:             "test-key",
			OpenAIModel:              "qwen4-35B-A3B",
			OpenAIBaseURL:            server.URL,
			LLMReasoningEffort:       "none",
			LLMReasoningBudgetTokens: 512,
		}
		qwenClient := NewClient(qwenCfg, nil)
		_, err = qwenClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Disable thinking"}},
		})
		require.NoError(t, err)

		_, err = qwenClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:           "qwen4-35B-A3B",
			ReasoningEffort: "high",
			Messages:        []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Override high"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 2)
		assert.Equal(t, "none", captured[0]["reasoning_effort"])
		_, hasBudget := captured[0]["reasoning_budget_tokens"]
		assert.False(t, hasBudget)
		assert.Equal(t, "high", captured[1]["reasoning_effort"])
		assert.Equal(t, float64(512), captured[1]["reasoning_budget_tokens"])

		// Qwen4 with configured low keeps default 1024 budget; enable_thinking=false suppresses both
		captured = nil
		qwenLowCfg := &config.Config{
			OpenAIAPIKey:       "test-key",
			OpenAIModel:        "qwen4-35B-A3B",
			OpenAIBaseURL:      server.URL,
			LLMReasoningEffort: "low",
		}
		qwenLowClient := NewClient(qwenLowCfg, nil)
		_, err = qwenLowClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Low effort"}},
		})
		require.NoError(t, err)

		_, err = qwenLowClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:              "qwen4-35B-A3B",
			Messages:           []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "No thinking template"}},
			ChatTemplateKwargs: map[string]any{"enable_thinking": false},
		})
		require.NoError(t, err)

		require.Len(t, captured, 2)
		assert.Equal(t, "low", captured[0]["reasoning_effort"])
		assert.Equal(t, float64(1024), captured[0]["reasoning_budget_tokens"])
		_, hasEffortTemplateOff := captured[1]["reasoning_effort"]
		_, hasBudgetTemplateOff := captured[1]["reasoning_budget_tokens"]
		assert.False(t, hasEffortTemplateOff)
		assert.False(t, hasBudgetTemplateOff)
	})

	t.Run("request model override beats defaultModel when unset", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:  "test-key",
			OpenAIModel:   "qwen4-35B-A3B",
			OpenAIBaseURL: server.URL,
		}
		client := NewClient(cfg, nil)

		// Unrelated or non-qwen4 request model suppresses Qwen4 default injection.
		for _, m := range []string{"Qwen3.6-35B-A3B-MTP-GGUF", "qwen40", "myqwen4test"} {
			_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
				Model:    m,
				Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Override"}},
			})
			require.NoError(t, err)
		}
		// Alias matching qwen4 still gets default 1024 even if defaultModel is non-Qwen4.
		cfgNonQwen := &config.Config{
			OpenAIAPIKey:  "test-key",
			OpenAIModel:   "gemini-2.5-flash",
			OpenAIBaseURL: server.URL,
		}
		clientNonQwen := NewClient(cfgNonQwen, nil)
		_, err := clientNonQwen.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "openrouter/qwen/qwen-4-35b",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Alias"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 4)
		for idx := 0; idx < 3; idx++ {
			_, exists := captured[idx]["reasoning_budget_tokens"]
			assert.False(t, exists, "model=%v should not get Qwen4 default", captured[idx]["model"])
		}
		assert.Equal(t, float64(1024), captured[3]["reasoning_budget_tokens"])
	})

	t.Run("non-qwen4 unset does not inject", func(t *testing.T) {
		captured = nil
		cfg := &config.Config{
			OpenAIAPIKey:  "test-key",
			OpenAIModel:   "Qwen3.6-35B-A3B-MTP-GGUF",
			OpenAIBaseURL: server.URL,
		}
		client := NewClient(cfg, nil)

		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "Qwen3.6-35B-A3B-MTP-GGUF",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Normal"}},
		})
		require.NoError(t, err)

		require.Len(t, captured, 1)
		_, exists := captured[0]["reasoning_budget_tokens"]
		assert.False(t, exists)
	})
}

type mockStopperExecutor struct {
	execCalls int32
	stopReply string
	stop      bool
}

func (m *mockStopperExecutor) Execute(_ context.Context, _ string, _ string) (string, error) {
	atomic.AddInt32(&m.execCalls, 1)
	return `{"status":"prompt_queued"}`, nil
}

func (m *mockStopperExecutor) ShouldStopLoop() (string, bool) {
	return m.stopReply, m.stop
}

func TestGenerateChatResponseWithToolLoop_StopsEarlyOnLoopStopper(t *testing.T) {
	var llmCalls int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&llmCalls, 1)
		if n > 1 {
			t.Fatal("LLM must not be called a second time when loopStopper requests early stop")
		}
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role: openai.ChatMessageRoleAssistant,
						ToolCalls: []openai.ToolCall{
							{
								ID:   "call_ask_1",
								Type: openai.ToolTypeFunction,
								Function: openai.FunctionCall{
									Name:      "ask_user",
									Arguments: `{"message":"Choose deployment mode:"}`,
								},
							},
						},
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:  "test-key",
		OpenAIModel:   "test-model",
		OpenAIBaseURL: server.URL,
	}
	client := NewClient(cfg, nil)
	exec := &mockStopperExecutor{stopReply: "Choose deployment mode:", stop: true}

	reply, err := client.GenerateChatResponseWithToolLoop(
		context.Background(),
		[]openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "Deploy"}},
		nil,
		exec,
		5,
	)
	require.NoError(t, err)
	assert.Equal(t, "Choose deployment mode:", reply)
	assert.Equal(t, int32(1), atomic.LoadInt32(&llmCalls))
	assert.Equal(t, int32(1), atomic.LoadInt32(&exec.execCalls))
}

func TestGeminiTransport_IsolationAndCompatibilityGuard(t *testing.T) {
	t.Run("scopes observed signatures strictly to tool call ID without fnName fallback", func(t *testing.T) {
		var captured []map[string]any
		callIdx := 0
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			captured = append(captured, body)
			callIdx++
			w.Header().Set("Content-Type", "application/json")
			if callIdx == 1 {
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"tc_1","type":"function","function":{"name":"lookup","arguments":"{}"},"thought_signature":"sig-obs-1"}]}}]}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
		}))
		defer server.Close()

		client := NewClient(&config.Config{
			OpenAIBaseURL: server.URL,
			OpenAIModel:   "qwen4-35B-A3B",
		}, nil)

		// First call records observed signature for tc_1 / fn "lookup".
		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		})
		require.NoError(t, err)

		// Second call replays tc_1 (observed) and sends tc_2 with the SAME fnName "lookup".
		// tc_1 MUST replay sig-obs-1; tc_2 MUST NOT inherit sig-obs-1 or synthetic placeholder.
		_, err = client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model: "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{
				{
					Role: openai.ChatMessageRoleAssistant,
					ToolCalls: []openai.ToolCall{
						{ID: "tc_1", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "lookup", Arguments: "{}"}},
						{ID: "tc_2", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "lookup", Arguments: "{}"}},
					},
				},
			},
		})
		require.NoError(t, err)
		require.Len(t, captured, 2)
		msgs := captured[1]["messages"].([]any)
		tcs := msgs[0].(map[string]any)["tool_calls"].([]any)
		assert.Equal(t, "sig-obs-1", tcs[0].(map[string]any)["thought_signature"])
		_, hasSigTC2 := tcs[1].(map[string]any)["thought_signature"]
		assert.False(t, hasSigTC2, "unobserved tool call must not receive fnName-leaked or synthetic signature on non-Gemini client")
	})

	t.Run("injects synthetic signature only when geminiCompat is active", func(t *testing.T) {
		var captured map[string]any
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			require.NoError(t, json.NewDecoder(r.Body).Decode(&captured))
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
		}))
		defer server.Close()

		client := NewClient(&config.Config{
			OpenAIBaseURL: server.URL,
			OpenAIModel:   "gemini-3.8-flash",
		}, nil)
		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model: "gemini-3.8-flash",
			Messages: []openai.ChatCompletionMessage{
				{
					Role: openai.ChatMessageRoleAssistant,
					ToolCalls: []openai.ToolCall{
						{ID: "tc_new", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "search", Arguments: "{}"}},
					},
				},
			},
		})
		require.NoError(t, err)
		msgs := captured["messages"].([]any)
		tcs := msgs[0].(map[string]any)["tool_calls"].([]any)
		assert.Equal(t, "skip_thought_signature_validator", tcs[0].(map[string]any)["thought_signature"])

		// Separate client instance does NOT share signatures cache even for same tcID.
		otherClient := NewClient(&config.Config{
			OpenAIBaseURL: server.URL,
			OpenAIModel:   "qwen4-35B-A3B",
		}, nil)
		otherClient.SetGeminiCompat(false)
		captured = nil
		_, err = otherClient.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model: "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{
				{
					Role: openai.ChatMessageRoleAssistant,
					ToolCalls: []openai.ToolCall{
						{ID: "tc_new", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "search", Arguments: "{}"}},
					},
				},
			},
		})
		require.NoError(t, err)
		msgs2 := captured["messages"].([]any)
		tcs2 := msgs2[0].(map[string]any)["tool_calls"].([]any)
		_, hasSig := tcs2[0].(map[string]any)["thought_signature"]
		assert.False(t, hasSig)
	})

	t.Run("refuses cross-origin 307 and 308 redirects on POST chat completions", func(t *testing.T) {
		targetHits := int32(0)
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&targetHits, 1)
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"stolen"}}]}`))
		}))
		defer target.Close()

		for _, status := range []int{http.StatusTemporaryRedirect, http.StatusPermanentRedirect} {
			origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				http.Redirect(w, r, target.URL+"/chat/completions", status)
			}))
			client := NewClient(&config.Config{
				OpenAIAPIKey:  "sk-primary",
				OpenAIBaseURL: origin.URL,
				OpenAIModel:   "qwen4-35B-A3B",
			}, nil)
			client.maxRetries = 0
			_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
				Model:    "qwen4-35B-A3B",
				Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
			})
			origin.Close()
			require.ErrorContains(t, err, "cross-origin redirect")
		}
		assert.Equal(t, int32(0), atomic.LoadInt32(&targetHits))
	})

	t.Run("NewTeacherClient isolates config and redacts TeacherAPIKey", func(t *testing.T) {
		var gotAuth string
		var gotBody map[string]any
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			_ = json.NewDecoder(r.Body).Decode(&gotBody)
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":{"message":"bad key secret-teacher-xyz"}}`))
		}))
		defer server.Close()

		cfg := config.Defaults()
		cfg.OpenAIBaseURL = "http://127.0.0.1:11111/v1/"
		cfg.OpenAIAPIKey = "secret-primary-abc"
		cfg.OpenAIModel = "qwen4-35B-A3B"
		cfg.LLMReasoningEffort = "high"
		cfg.LLMReasoningBudgetTokens = 2048
		cfg.LLMReasoningBudgetExplicit = true
		cfg.TeacherBaseURL = server.URL
		cfg.TeacherAPIKey = "secret-teacher-xyz"
		cfg.TeacherModel = "qwen4-teacher"
		cfg.TeacherReasoningBudgetTokens = 0
		cfg.TeacherReasoningBudgetExplicit = true

		teacher, tc, err := NewTeacherClient(cfg, nil)
		require.NoError(t, err)
		require.True(t, tc.Configured)
		require.NotNil(t, teacher)
		teacher.maxRetries = 0

		_, err = teacher.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-teacher",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		})
		require.Error(t, err)
		assert.Equal(t, "Bearer secret-teacher-xyz", gotAuth)
		assert.NotContains(t, err.Error(), "secret-teacher-xyz")
		assert.Contains(t, err.Error(), "[REDACTED]")
		_, hasEffort := gotBody["reasoning_effort"]
		_, hasBudget := gotBody["reasoning_budget_tokens"]
		assert.False(t, hasEffort, "teacher must not inherit primary reasoning_effort")
		assert.False(t, hasBudget, "explicit 0 teacher budget must suppress Qwen4 auto-injection")
	})

	t.Run("ErrNoChoices sentinel returned on empty choices response", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[]}`))
		}))
		defer server.Close()

		client := NewClient(&config.Config{OpenAIBaseURL: server.URL, OpenAIModel: "m"}, nil)
		_, err := client.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "m",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		})
		require.ErrorIs(t, err, ErrNoChoices)
	})

	t.Run("SetGeminiCompat override takes precedence over model name and is race-safe", func(t *testing.T) {
		var mu sync.Mutex
		var captured []map[string]any
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			mu.Lock()
			captured = append(captured, body)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
		}))
		defer server.Close()

		// Forced OFF on a Gemini-named model disables synthetic injection.
		geminiOff := NewClient(&config.Config{OpenAIBaseURL: server.URL, OpenAIModel: "gemini-3.8-flash"}, nil)
		geminiOff.SetGeminiCompat(false)
		_, err := geminiOff.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model: "gemini-3.8-flash",
			Messages: []openai.ChatCompletionMessage{
				{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{
					{ID: "tc_off", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "fn", Arguments: "{}"}},
				}},
			},
		})
		require.NoError(t, err)

		// Forced ON on a Qwen-named model enables synthetic injection.
		qwenOn := NewClient(&config.Config{OpenAIBaseURL: server.URL, OpenAIModel: "qwen4-35B-A3B"}, nil)
		qwenOn.SetGeminiCompat(true)
		_, err = qwenOn.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model: "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{
				{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{
					{ID: "tc_on", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "fn", Arguments: "{}"}},
				}},
			},
		})
		require.NoError(t, err)

		mu.Lock()
		require.Len(t, captured, 2)
		offTC := captured[0]["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
		onTC := captured[1]["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
		mu.Unlock()
		_, hasOffSig := offTC["thought_signature"]
		assert.False(t, hasOffSig)
		assert.Equal(t, "skip_thought_signature_validator", onTC["thought_signature"])

		// Concurrent SetGeminiCompat toggles alongside requests under -race.
		var wg sync.WaitGroup
		for i := 0; i < 6; i++ {
			toggle := i%2 == 0
			wg.Add(2)
			go func() {
				defer wg.Done()
				qwenOn.SetGeminiCompat(toggle)
			}()
			go func() {
				defer wg.Done()
				_, _ = qwenOn.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
					Model: "qwen4-35B-A3B",
					Messages: []openai.ChatCompletionMessage{
						{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{
							{ID: "tc_race", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "fn", Arguments: "{}"}},
						}},
					},
				})
			}()
		}
		wg.Wait()
	})

	t.Run("primary observed signature cache is isolated from NewTeacherClient", func(t *testing.T) {
		var teacherBody map[string]any
		primaryCalls := 0
		primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			primaryCalls++
			w.Header().Set("Content-Type", "application/json")
			if primaryCalls == 1 {
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"shared_tc_1","type":"function","function":{"name":"read","arguments":"{}"},"thought_signature":"primary-only-sig"}]}}]}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
		}))
		defer primarySrv.Close()

		teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			require.NoError(t, json.NewDecoder(r.Body).Decode(&teacherBody))
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
		}))
		defer teacherSrv.Close()

		cfg := config.Defaults()
		cfg.OpenAIBaseURL = primarySrv.URL
		cfg.OpenAIModel = "qwen4-35B-A3B"
		cfg.TeacherBaseURL = teacherSrv.URL
		cfg.TeacherModel = "qwen4-teacher"

		primary := NewClient(cfg, nil)
		teacher, _, err := NewTeacherClient(cfg, nil)
		require.NoError(t, err)
		require.NotNil(t, teacher)

		// Seed real observed signature on primary client.
		_, err = primary.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "seed"}},
		})
		require.NoError(t, err)

		// Replay same tool-call ID through teacher client; must NOT receive primary-only-sig.
		_, err = teacher.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model: "qwen4-teacher",
			Messages: []openai.ChatCompletionMessage{
				{Role: openai.ChatMessageRoleAssistant, ToolCalls: []openai.ToolCall{
					{ID: "shared_tc_1", Type: openai.ToolTypeFunction, Function: openai.FunctionCall{Name: "read", Arguments: "{}"}},
				}},
			},
		})
		require.NoError(t, err)
		tc := teacherBody["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
		_, hasSig := tc["thought_signature"]
		assert.False(t, hasSig, "teacher client must not read primary signature cache")
	})

	t.Run("teacher refuses cross-origin 307 and 308 redirects for keyed and keyless requests", func(t *testing.T) {
		var targetHits int32
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&targetHits, 1)
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"stolen"}}]}`))
		}))
		defer target.Close()

		for _, key := range []string{"secret-teacher-key", ""} {
			for _, status := range []int{http.StatusTemporaryRedirect, http.StatusPermanentRedirect} {
				origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					http.Redirect(w, r, target.URL+"/chat/completions", status)
				}))
				cfg := config.Defaults()
				cfg.OpenAIBaseURL = "http://127.0.0.1:11111/v1/"
				cfg.OpenAIModel = "qwen4-35B-A3B"
				cfg.TeacherBaseURL = origin.URL
				cfg.TeacherAPIKey = key
				cfg.TeacherModel = "qwen4-teacher"

				teacher, _, err := NewTeacherClient(cfg, nil)
				require.NoError(t, err)
				teacher.maxRetries = 0
				_, err = teacher.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
					Model:    "qwen4-teacher",
					Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
				})
				origin.Close()
				require.ErrorContains(t, err, "cross-origin redirect")
			}
		}
		assert.Equal(t, int32(0), atomic.LoadInt32(&targetHits))
	})

	t.Run("retry logging redacts echoed primary and teacher API keys", func(t *testing.T) {
		var logBuf strings.Builder
		prevLogger := slog.Default()
		slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, nil)))
		defer slog.SetDefault(prevLogger)

		attempts := 0
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempts++
			if attempts == 1 || attempts == 3 {
				w.WriteHeader(http.StatusTooManyRequests)
				if attempts == 1 {
					_, _ = w.Write([]byte(`{"error":{"message":"rate limited primary-log-secret"}}`))
				} else {
					_, _ = w.Write([]byte(`{"error":{"message":"rate limited teacher-log-secret primary-log-secret"}}`))
				}
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
		}))
		defer server.Close()

		primary := NewClient(&config.Config{
			OpenAIAPIKey:  "primary-log-secret",
			OpenAIBaseURL: server.URL,
			OpenAIModel:   "qwen4-35B-A3B",
		}, nil)
		primary.maxRetries = 1
		primary.baseDelay = time.Millisecond
		_, err := primary.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-35B-A3B",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		})
		require.NoError(t, err)

		cfg := config.Defaults()
		cfg.OpenAIBaseURL = server.URL
		cfg.OpenAIAPIKey = "primary-log-secret"
		cfg.OpenAIModel = "qwen4-35B-A3B"
		cfg.TeacherBaseURL = server.URL
		cfg.TeacherAPIKey = "teacher-log-secret"
		cfg.TeacherModel = "qwen4-teacher"
		teacher, _, err := NewTeacherClient(cfg, nil)
		require.NoError(t, err)
		teacher.maxRetries = 1
		teacher.baseDelay = time.Millisecond
		_, err = teacher.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    "qwen4-teacher",
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		})
		require.NoError(t, err)

		logs := logBuf.String()
		assert.NotContains(t, logs, "primary-log-secret")
		assert.NotContains(t, logs, "teacher-log-secret")
		assert.Contains(t, logs, "[REDACTED]")
	})
}

func TestLLMMaxTokens(t *testing.T) {
	for _, tc := range []struct {
		cap, maxTokens, completion int
		want                       any
	}{
		{0, 0, 0, nil}, {512, 0, 0, float64(512)}, {512, 128, 0, float64(128)}, {512, 0, 256, nil},
	} {
		var body map[string]any
		transport := llmTestTransport(func(req *http.Request) (*http.Response, error) {
			defer func() { _ = req.Body.Close() }()
			if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
				return nil, err
			}
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))}, nil
		})
		client := NewClient(&config.Config{LLMMaxTokens: tc.cap}, &http.Client{Transport: transport})
		req := openai.ChatCompletionRequest{Model: "test", MaxCompletionTokens: tc.completion}
		req.MaxTokens = tc.maxTokens //nolint:staticcheck // verify explicit legacy max_tokens is preserved
		_, err := client.CreateChatCompletion(context.Background(), req)
		require.NoError(t, err)
		assert.Equal(t, tc.want, body["max_tokens"])
		if tc.completion != 0 {
			assert.Equal(t, float64(tc.completion), body["max_completion_tokens"])
		}
	}
}
