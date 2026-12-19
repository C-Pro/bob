package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCreateEmbeddings_Success(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/embeddings", r.URL.Path)
		assert.Equal(t, "Bearer test-key", r.Header.Get("Authorization"))

		var req openai.EmbeddingRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)
		assert.Equal(t, openai.EmbeddingModel("gemini-embedding-2"), req.Model)

		resp := openai.EmbeddingResponse{
			Object: "list",
			Data: []openai.Embedding{
				{
					Index:     0,
					Embedding: []float32{0.1, 0.2, 0.3},
				},
				{
					Index:     1,
					Embedding: []float32{0.4, 0.5, 0.6},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:   "test-key",
		OpenAIBaseURL:  server.URL,
		EmbeddingModel: "gemini-embedding-2",
	}

	client := NewClient(cfg, server.Client())
	vecs, err := client.CreateEmbeddings(context.Background(), []string{"hello", "world"}, "")
	require.NoError(t, err)
	require.Len(t, vecs, 2)
	assert.Equal(t, []float32{0.1, 0.2, 0.3}, vecs[0])
	assert.Equal(t, []float32{0.4, 0.5, 0.6}, vecs[1])
}

func TestCreateEmbeddings_RetrySuccess(t *testing.T) {
	var attempts int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count := atomic.AddInt32(&attempts, 1)
		if count < 2 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			_ = json.NewEncoder(w).Encode(openai.APIError{
				Message: "Rate limit exceeded",
				Code:    "429",
			})
			return
		}

		resp := openai.EmbeddingResponse{
			Object: "list",
			Data: []openai.Embedding{
				{
					Index:     0,
					Embedding: []float32{0.7, 0.8, 0.9},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:   "test-key",
		OpenAIBaseURL:  server.URL,
		EmbeddingModel: "gemini-embedding-2",
	}

	client := NewClient(cfg, server.Client())
	vecs, err := client.CreateEmbeddings(context.Background(), []string{"test"}, "")
	require.NoError(t, err)
	require.Len(t, vecs, 1)
	assert.Equal(t, []float32{0.7, 0.8, 0.9}, vecs[0])
	assert.Equal(t, int32(2), atomic.LoadInt32(&attempts))
}

func TestCreateEmbeddings_NoModelConfigured(t *testing.T) {
	cfg := &config.Config{
		OpenAIAPIKey: "test-key",
	}
	client := NewClient(cfg, nil)
	vecs, err := client.CreateEmbeddings(context.Background(), []string{"test"}, "")
	assert.ErrorContains(t, err, "embedding model is not configured")
	assert.Nil(t, vecs)
}

func TestEmbedder_EmbedAndDim(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := openai.EmbeddingResponse{
			Object: "list",
			Data: []openai.Embedding{
				{
					Index:     0,
					Embedding: []float32{0.1, 0.2, 0.3, 0.4},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfg := &config.Config{
		OpenAIAPIKey:   "test-key",
		OpenAIBaseURL:  server.URL,
		EmbeddingModel: "gemini-embedding-2",
	}

	client := NewClient(cfg, server.Client())
	embedder := NewEmbedder(client, "")
	assert.Equal(t, "gemini-embedding-2", embedder.Model())
	assert.Equal(t, 0, embedder.Dim())

	// Test empty text
	_, err := embedder.Embed(context.Background(), "")
	assert.ErrorContains(t, err, "empty text provided")

	// Test single embed
	vec, err := embedder.Embed(context.Background(), "sample query")
	require.NoError(t, err)
	assert.Equal(t, []float32{0.1, 0.2, 0.3, 0.4}, vec)
	assert.Equal(t, 4, embedder.Dim())
}

func TestNewEmbeddingClient_ReuseAndIsolation(t *testing.T) {
	t.Run("reuses mainClient when url ignoring trailing slash and key match", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIAPIKey:     "sk-main",
			OpenAIBaseURL:    "https://api.example.com/v1/",
			EmbeddingBaseURL: "https://api.example.com/v1",
			EmbeddingModel:   "text-embedding-3-small",
		}
		mainClient := NewClient(cfg, nil)
		got, err := NewEmbeddingClient(cfg, nil, mainClient)
		require.NoError(t, err)
		assert.Same(t, mainClient, got)
	})

	t.Run("creates dedicated reasoning-free client when key differs", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIAPIKey:               "sk-main",
			OpenAIBaseURL:              "https://api.example.com/v1/",
			EmbeddingAPIKey:            "sk-embed",
			EmbeddingModel:             "text-embedding-3-small",
			LLMReasoningEffort:         "high",
			LLMReasoningBudgetTokens:   2048,
			LLMReasoningBudgetExplicit: true,
		}
		mainClient := NewClient(cfg, nil)
		got, err := NewEmbeddingClient(cfg, nil, mainClient)
		require.NoError(t, err)
		require.NotNil(t, got)
		assert.NotSame(t, mainClient, got)
		assert.Empty(t, got.cfg.LLMReasoningEffort)
		assert.Equal(t, 0, got.cfg.LLMReasoningBudgetTokens)
		assert.False(t, got.cfg.LLMReasoningBudgetExplicit)
		assert.Equal(t, "sk-embed", got.cfg.OpenAIAPIKey)
	})

	t.Run("routes chat and embeddings to separate servers with zero key leakage", func(t *testing.T) {
		var chatAuth, embAuth string
		var chatHits, embHits int32

		chatServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&chatHits, 1)
			chatAuth = r.Header.Get("Authorization")
			assert.Equal(t, "/v1/chat/completions", r.URL.Path)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{
					Message: openai.ChatCompletionMessage{Role: openai.ChatMessageRoleAssistant, Content: "ok"},
				}},
			})
		}))
		defer chatServer.Close()

		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&embHits, 1)
			embAuth = r.Header.Get("Authorization")
			assert.Equal(t, "/v1beta/openai/embeddings", r.URL.Path)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{1, 2, 3}}},
			})
		}))
		defer embServer.Close()

		cfg := &config.Config{
			OpenAIAPIKey:     "openrouter-secret",
			OpenAIBaseURL:    chatServer.URL + "/v1",
			OpenAIModel:      "qwen/qwen4-35b-a3b",
			EmbeddingAPIKey:  "gemini-secret",
			EmbeddingBaseURL: embServer.URL + "/v1beta/openai",
			EmbeddingModel:   "gemini-embedding-2",
		}
		mainClient := NewClient(cfg, chatServer.Client())
		embClient, err := NewEmbeddingClient(cfg, embServer.Client(), mainClient)
		require.NoError(t, err)
		require.NotNil(t, embClient)
		assert.NotSame(t, mainClient, embClient)

		_, err = mainClient.OpenAIClient().CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
			Model:    cfg.OpenAIModel,
			Messages: []openai.ChatCompletionMessage{{Role: openai.ChatMessageRoleUser, Content: "hi"}},
		})
		require.NoError(t, err)

		vecs, err := embClient.CreateEmbeddings(context.Background(), []string{"hello"}, cfg.EmbeddingModel)
		require.NoError(t, err)
		require.Len(t, vecs, 1)
		assert.Equal(t, int32(1), atomic.LoadInt32(&chatHits))
		assert.Equal(t, int32(1), atomic.LoadInt32(&embHits))
		assert.Equal(t, "Bearer openrouter-secret", chatAuth)
		assert.Equal(t, "Bearer gemini-secret", embAuth)
	})

	t.Run("loopback distinct origin without key sends no Authorization header", func(t *testing.T) {
		gotAuth := "sentinel"
		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.5}}},
			})
		}))
		defer embServer.Close()

		cfg := &config.Config{
			OpenAIAPIKey:     "openrouter-secret",
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			EmbeddingBaseURL: embServer.URL,
			EmbeddingModel:   "nomic-embed-text",
		}
		embClient, err := NewEmbeddingClient(cfg, embServer.Client(), nil)
		require.NoError(t, err)
		require.NotNil(t, embClient)

		vecs, err := embClient.CreateEmbeddings(context.Background(), []string{"hi"}, cfg.EmbeddingModel)
		require.NoError(t, err)
		require.Len(t, vecs, 1)
		assert.Empty(t, gotAuth)
	})

	t.Run("cross-origin remote host without key fails closed", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIAPIKey:     "openrouter-secret",
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			EmbeddingBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
			EmbeddingModel:   "gemini-embedding-2",
		}
		embClient, err := NewEmbeddingClient(cfg, nil, nil)
		require.ErrorContains(t, err, "EMBEDDING_API_KEY is required")
		assert.Nil(t, embClient)
	})

	t.Run("inherited unkeyed loopback endpoint returns nil client", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIAPIKey:   "",
			OpenAIBaseURL:  "http://127.0.0.1:8080/v1",
			EmbeddingModel: "text-embedding-3-small",
		}
		embClient, err := NewEmbeddingClient(cfg, nil, nil)
		require.NoError(t, err)
		assert.Nil(t, embClient)
	})

	t.Run("mismatched injected mainClient is not reused", func(t *testing.T) {
		otherCfg := &config.Config{
			OpenAIAPIKey:  "other-key",
			OpenAIBaseURL: "https://other.example.com/v1/",
		}
		otherClient := NewClient(otherCfg, nil)

		cfg := &config.Config{
			OpenAIAPIKey:   "sk-main",
			OpenAIBaseURL:  "https://api.example.com/v1/",
			EmbeddingModel: "text-embedding-3-small",
		}
		got, err := NewEmbeddingClient(cfg, nil, otherClient)
		require.NoError(t, err)
		require.NotNil(t, got)
		assert.NotSame(t, otherClient, got)
		assert.Equal(t, "sk-main", got.apiKey)
		assert.Equal(t, "https://api.example.com/v1", got.baseURL)
	})

	t.Run("gemini-only legacy config reuses matching mainClient", func(t *testing.T) {
		cfg := &config.Config{
			GeminiAPIKey:   "gm-only-key",
			GeminiBaseURL:  "https://generativelanguage.googleapis.com/v1beta/openai/",
			EmbeddingModel: "gemini-embedding-2",
		}
		mainClient := NewClient(cfg, nil)
		got, err := NewEmbeddingClient(cfg, nil, mainClient)
		require.NoError(t, err)
		assert.Same(t, mainClient, got)
		assert.Equal(t, "gm-only-key", mainClient.apiKey)
	})

	t.Run("blocks same-host different-port 307 redirect", func(t *testing.T) {
		var targetHits int32
		var targetAuth string
		targetServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&targetHits, 1)
			targetAuth = r.Header.Get("Authorization")
			w.WriteHeader(http.StatusOK)
		}))
		defer targetServer.Close()

		redirectServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, targetServer.URL+"/embeddings", http.StatusTemporaryRedirect)
		}))
		defer redirectServer.Close()

		cfg := &config.Config{
			OpenAIAPIKey:     "openrouter-secret",
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			EmbeddingAPIKey:  "gemini-emb-secret",
			EmbeddingBaseURL: redirectServer.URL,
			EmbeddingModel:   "gemini-embedding-2",
		}
		embClient, err := NewEmbeddingClient(cfg, redirectServer.Client(), nil)
		require.NoError(t, err)

		_, err = embClient.CreateEmbeddings(context.Background(), []string{"sensitive"}, cfg.EmbeddingModel)
		require.ErrorContains(t, err, "cross-origin redirect")
		assert.Equal(t, int32(0), atomic.LoadInt32(&targetHits))
		assert.Empty(t, targetAuth)
	})

	t.Run("redacts submitted API key from provider error responses", func(t *testing.T) {
		const secretKey = "sk-ultra-secret-embedding-key-12345"

		jsonServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{
					"message": "Incorrect API key provided: " + secretKey,
					"type":    "invalid_request_error",
				},
			})
		}))
		defer jsonServer.Close()

		cfg := &config.Config{
			OpenAIAPIKey:     "main-key",
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			EmbeddingAPIKey:  secretKey,
			EmbeddingBaseURL: jsonServer.URL,
			EmbeddingModel:   "gemini-embedding-2",
		}
		embClient, err := NewEmbeddingClient(cfg, jsonServer.Client(), nil)
		require.NoError(t, err)

		_, err = embClient.CreateEmbeddings(context.Background(), []string{"hello"}, cfg.EmbeddingModel)
		require.Error(t, err)
		assert.NotContains(t, err.Error(), secretKey)
		assert.Contains(t, err.Error(), "[REDACTED]")

		textServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte("unauthorized key: " + secretKey))
		}))
		defer textServer.Close()

		cfg.EmbeddingBaseURL = textServer.URL
		embClientText, err := NewEmbeddingClient(cfg, textServer.Client(), nil)
		require.NoError(t, err)

		_, err = embClientText.CreateEmbeddings(context.Background(), []string{"hello"}, cfg.EmbeddingModel)
		require.Error(t, err)
		assert.NotContains(t, err.Error(), secretKey)
		assert.Contains(t, err.Error(), "[REDACTED]")
	})

	t.Run("bounds oversized embedding error response body", func(t *testing.T) {
		oversized := strings.Repeat("x", maxEmbeddingErrorBodyBytes*3)
		errServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(oversized))
		}))
		defer errServer.Close()

		cfg := &config.Config{
			OpenAIAPIKey:     "main-key",
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			EmbeddingAPIKey:  "emb-key",
			EmbeddingBaseURL: errServer.URL,
			EmbeddingModel:   "gemini-embedding-2",
		}
		embClient, err := NewEmbeddingClient(cfg, errServer.Client(), nil)
		require.NoError(t, err)

		_, err = embClient.CreateEmbeddings(context.Background(), []string{"hello"}, cfg.EmbeddingModel)
		require.Error(t, err)
		assert.Less(t, len(err.Error()), maxEmbeddingErrorBodyBytes+512)
	})
}
