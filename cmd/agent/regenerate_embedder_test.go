package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"bob/internal/config"
	"bob/internal/llm"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestResolveRegenerateEmbedder_Precedence(t *testing.T) {
	t.Run("none returns error", func(t *testing.T) {
		cfg := &config.Config{
			EmbeddingModel:             "none",
			SystemOneBaseURL:           "http://127.0.0.1:8090",
			SystemOneEmbeddingsEnabled: true,
		}
		_, _, cleanup, err := resolveRegenerateEmbedder(cfg, nil)
		defer cleanup()
		require.Error(t, err)
	})

	t.Run("explicit embedding_model overrides system1", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIAPIKey:               "test-key",
			EmbeddingModel:             "text-embedding-3-large",
			SystemOneBaseURL:           "http://127.0.0.1:8090",
			SystemOneEmbeddingsEnabled: true,
		}
		emb, name, cleanup, err := resolveRegenerateEmbedder(cfg, nil)
		defer cleanup()
		require.NoError(t, err)
		assert.Equal(t, "text-embedding-3-large", name)
		_, ok := emb.(*llm.Embedder)
		assert.True(t, ok)
	})

	t.Run("system1 enabled selects SystemOneEmbedder when embedding_model empty", func(t *testing.T) {
		cfg := &config.Config{
			SystemOneBaseURL:           "http://127.0.0.1:8090",
			SystemOneModel:             "bob-s1-0.8b",
			SystemOneEmbeddingDims:     128,
			SystemOneEmbeddingsEnabled: true,
		}
		emb, name, cleanup, err := resolveRegenerateEmbedder(cfg, nil)
		defer cleanup()
		require.NoError(t, err)
		assert.Equal(t, "bob-s1-0.8b", name)
		sysEmb, ok := emb.(*llm.SystemOneEmbedder)
		require.True(t, ok)
		assert.Equal(t, 128, sysEmb.Dim())
	})

	t.Run("separate embedding endpoint routes with EMBEDDING_API_KEY only", func(t *testing.T) {
		var gotAuth string
		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			assert.Equal(t, "/embeddings", r.URL.Path)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.9, 0.8}}},
			})
		}))
		defer embServer.Close()

		cfg := &config.Config{
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			OpenAIAPIKey:     "openrouter-secret",
			EmbeddingBaseURL: embServer.URL,
			EmbeddingAPIKey:  "gemini-secret",
			EmbeddingModel:   "gemini-embedding-2",
		}
		emb, name, cleanup, err := resolveRegenerateEmbedder(cfg, embServer.Client())
		defer cleanup()
		require.NoError(t, err)
		assert.Equal(t, "gemini-embedding-2", name)

		vec, err := emb.Embed(context.Background(), "hello")
		require.NoError(t, err)
		assert.Equal(t, []float32{0.9, 0.8}, vec)
		assert.Equal(t, "Bearer gemini-secret", gotAuth)
	})

	t.Run("cross-origin remote endpoint without EMBEDDING_API_KEY fails closed", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			OpenAIAPIKey:     "openrouter-secret",
			EmbeddingBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
			EmbeddingModel:   "gemini-embedding-2",
		}
		_, _, cleanup, err := resolveRegenerateEmbedder(cfg, nil)
		defer cleanup()
		require.ErrorContains(t, err, "EMBEDDING_API_KEY is required")
	})

	t.Run("loopback endpoint without key sends no Authorization header", func(t *testing.T) {
		gotAuth := "sentinel"
		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.4}}},
			})
		}))
		defer embServer.Close()

		cfg := &config.Config{
			OpenAIBaseURL:    "https://openrouter.ai/api/v1",
			OpenAIAPIKey:     "openrouter-secret",
			EmbeddingBaseURL: embServer.URL,
			EmbeddingModel:   "nomic-embed-text",
		}
		emb, _, cleanup, err := resolveRegenerateEmbedder(cfg, embServer.Client())
		defer cleanup()
		require.NoError(t, err)

		_, err = emb.Embed(context.Background(), "hello")
		require.NoError(t, err)
		assert.Empty(t, gotAuth)
	})

	t.Run("missing credentials for remote embedding_model returns error mentioning EMBEDDING_API_KEY", func(t *testing.T) {
		cfg := &config.Config{
			OpenAIBaseURL:  "https://generativelanguage.googleapis.com/v1beta/openai/",
			EmbeddingModel: "gemini-embedding-2",
		}
		_, _, cleanup, err := resolveRegenerateEmbedder(cfg, nil)
		defer cleanup()
		require.ErrorContains(t, err, "EMBEDDING_API_KEY")
	})

	t.Run("inherited unauthenticated loopback endpoint works for regeneration", func(t *testing.T) {
		gotAuth := "sentinel"
		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.7}}},
			})
		}))
		defer embServer.Close()

		cfg := &config.Config{
			OpenAIBaseURL:  embServer.URL,
			EmbeddingModel: "nomic-embed-text",
		}
		emb, _, cleanup, err := resolveRegenerateEmbedder(cfg, embServer.Client())
		defer cleanup()
		require.NoError(t, err)

		_, err = emb.Embed(context.Background(), "hello")
		require.NoError(t, err)
		assert.Empty(t, gotAuth)
	})
}
