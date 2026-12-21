package bootstrap

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"bob/internal/agentapi"
	"bob/internal/config"
	"bob/internal/llm"
	"bob/internal/sleep"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type dummyFrontend struct{}

func (d *dummyFrontend) Bind(ctx context.Context, run agentapi.RunDescriptor) (agentapi.Bindings, error) {
	return agentapi.Bindings{}, nil
}

func (d *dummyFrontend) Deliver(ctx context.Context, c agentapi.Completion) error {
	return nil
}

func testConfig(t *testing.T) *config.Config {
	t.Helper()
	tempDir := t.TempDir()
	cfg := &config.Config{
		DataDir:                        tempDir,
		OpenAIModel:                    "test-model",
		OpenAIAPIKey:                   "test-key",
		TownhallToolMaxIterations:      10,
		DMToolMaxIterations:            20,
		KnowledgeMaxLoadedMemories:     5,
		KnowledgeMaxLoadedMemoryBytes:  1024,
		KnowledgeMaxLoadedSkills:       2,
		KnowledgeMaxLoadedSkillBytes:   2048,
		KnowledgeDefaultDiscoveryLimit: 3,
		KnowledgeMaxDiscoveryLimit:     5,
		SandboxEnabled:                 false,
		EmbeddingModel:                 "none",
	}
	return cfg
}

func TestNew_WithDefaults(t *testing.T) {
	cfg := testConfig(t)
	rt, err := New(cfg, Options{})
	require.NoError(t, err)
	require.NotNil(t, rt)

	assert.NotNil(t, rt.LLMClient)
	assert.NotNil(t, rt.MemoryManager)
	assert.NotNil(t, rt.StoreProvider)
	assert.NotNil(t, rt.ToolsRegistry)
	assert.Nil(t, rt.SandboxManager)
	assert.NotNil(t, rt.FSMEngine)
	assert.NotNil(t, rt.AgentEngine)
	assert.NotNil(t, rt.SessionLocker)

	require.NoError(t, rt.Close())
}

func TestNew_SandboxEnablement(t *testing.T) {
	t.Run("explicitly disabled via options", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.SandboxEnabled = true
		f := false
		rt, err := New(cfg, Options{EnableSandbox: &f})
		require.NoError(t, err)
		assert.Nil(t, rt.SandboxManager)
		require.NoError(t, rt.Close())
	})

	t.Run("explicitly enabled via options", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.SandboxEnabled = false
		tr := true
		rt, err := New(cfg, Options{EnableSandbox: &tr})
		require.NoError(t, err)
		assert.NotNil(t, rt.SandboxManager)
		require.NoError(t, rt.Close())
	})
}

func TestNew_EmbeddingModelSelection(t *testing.T) {
	t.Run("none produces nil embedder", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.EmbeddingModel = "none"
		rt, err := New(cfg, Options{})
		require.NoError(t, err)
		assert.Nil(t, rt.MemoryManager.Embedder())
		require.NoError(t, rt.Close())
	})

	t.Run("empty string produces lazy local embedder", func(t *testing.T) {
		t.Setenv("BOB_MODELS_DIR", t.TempDir())
		cfg := testConfig(t)
		cfg.EmbeddingModel = ""
		rt, err := New(cfg, Options{})
		require.NoError(t, err)

		emb := rt.MemoryManager.Embedder()
		require.NotNil(t, emb)
		lazy, ok := emb.(*llm.LazyLocalEmbedder)
		require.True(t, ok)
		assert.False(t, lazy.IsInitialized(), "local embedder must not be initialized eagerly")
		assert.Equal(t, 384, lazy.Dim())

		require.NoError(t, rt.Close())
	})

	t.Run("system1 configured and embeddings enabled selects SystemOneEmbedder when embedding_model empty", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.EmbeddingModel = ""
		cfg.SystemOneBaseURL = "http://127.0.0.1:8090"
		cfg.SystemOneEmbeddingDims = 256
		cfg.SystemOneEmbeddingsEnabled = true

		rt, err := New(cfg, Options{})
		require.NoError(t, err)
		require.NotNil(t, rt.SystemOneClient)

		emb := rt.MemoryManager.Embedder()
		sysEmb, ok := emb.(*llm.SystemOneEmbedder)
		require.True(t, ok)
		assert.Equal(t, 256, sysEmb.Dim())

		require.NoError(t, rt.Close())
	})

	t.Run("embedding_model none overrides system1", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.EmbeddingModel = "none"
		cfg.SystemOneBaseURL = "http://127.0.0.1:8090"
		cfg.SystemOneEmbeddingsEnabled = true

		rt, err := New(cfg, Options{})
		require.NoError(t, err)
		require.NotNil(t, rt.SystemOneClient)
		assert.Nil(t, rt.MemoryManager.Embedder())

		require.NoError(t, rt.Close())
	})

	t.Run("explicit embedding_model overrides system1", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.EmbeddingModel = "text-embedding-3-small"
		cfg.SystemOneBaseURL = "http://127.0.0.1:8090"
		cfg.SystemOneEmbeddingsEnabled = true

		rt, err := New(cfg, Options{})
		require.NoError(t, err)
		require.NotNil(t, rt.SystemOneClient)

		emb, ok := rt.MemoryManager.Embedder().(*llm.Embedder)
		require.True(t, ok)
		assert.Equal(t, "text-embedding-3-small", emb.Model())

		require.NoError(t, rt.Close())
	})

	t.Run("system1 embeddings disabled falls back to LazyLocalEmbedder", func(t *testing.T) {
		t.Setenv("BOB_MODELS_DIR", t.TempDir())
		cfg := testConfig(t)
		cfg.EmbeddingModel = ""
		cfg.SystemOneBaseURL = "http://127.0.0.1:8090"
		cfg.SystemOneEmbeddingsEnabled = false

		rt, err := New(cfg, Options{})
		require.NoError(t, err)
		require.NotNil(t, rt.SystemOneClient)

		_, ok := rt.MemoryManager.Embedder().(*llm.LazyLocalEmbedder)
		require.True(t, ok)

		require.NoError(t, rt.Close())
	})

	t.Run("system1 config wires SystemOneClient into FSMEngine", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.SystemOneBaseURL = "http://127.0.0.1:8090"
		cfg.SystemOneCompactionEnabled = true
		cfg.SystemOneLoopGuardMode = "hybrid"

		rt, err := New(cfg, Options{})
		require.NoError(t, err)
		require.NotNil(t, rt.SystemOneClient)
		require.NotNil(t, rt.FSMEngine)

		require.NoError(t, rt.Close())
	})
}

func TestRegisterFrontend(t *testing.T) {
	cfg := testConfig(t)
	rt, err := New(cfg, Options{})
	require.NoError(t, err)

	fe := &dummyFrontend{}
	err = rt.RegisterFrontend("test-fe", fe)
	require.NoError(t, err)

	// Duplicate or re-registration is allowed and safe
	err = rt.RegisterFrontend("test-fe", fe)
	require.NoError(t, err)

	// Empty ID or nil frontend rejected
	assert.Error(t, rt.RegisterFrontend("", fe))
	assert.Error(t, rt.RegisterFrontend("valid", nil))

	require.NoError(t, rt.Close())
}

func TestClose_Idempotent(t *testing.T) {
	cfg := testConfig(t)
	tr := true
	rt, err := New(cfg, Options{EnableSandbox: &tr})
	require.NoError(t, err)

	err = rt.Close()
	require.NoError(t, err)

	// Second close must be safe and idempotent
	err = rt.Close()
	require.NoError(t, err)
}

func TestNew_ValidationErrors(t *testing.T) {
	_, err := New(nil, Options{})
	assert.Error(t, err)
}

func TestNew_CreatesRequiredDirectories(t *testing.T) {
	cfg := testConfig(t)
	dataDir := filepath.Join(cfg.DataDir, "subdata")
	cfg.DataDir = dataDir

	rt, err := New(cfg, Options{})
	require.NoError(t, err)
	require.NotNil(t, rt)

	_, err = os.Stat(dataDir)
	assert.NoError(t, err)

	require.NoError(t, rt.Close())
}

func TestBuildWebSearchService_ProviderSelectionAndOrder(t *testing.T) {
	t.Run("default_chain_skips_unconfigured_providers", func(t *testing.T) {
		cfg := config.Defaults()
		svc := buildWebSearchService(cfg, nil, nil)
		assert.Equal(t, []string{"wikipedia"}, svc.ProviderNames())
	})

	t.Run("default_chain_with_exa_tavily_parallel_configured", func(t *testing.T) {
		cfg := config.Defaults()
		cfg.DataDir = t.TempDir()
		cfg.OpenAIAPIKey = "test-key"
		cfg.EmbeddingModel = "none"
		cfg.SandboxEnabled = false
		cfg.ExaAPIKey = "exa-key"
		cfg.TavilyAPIKey = "tvly-key"
		cfg.ParallelAPIKey = "par-key"

		rt, err := New(cfg, Options{EnableSandbox: new(bool)})
		require.NoError(t, err)
		defer func() { _ = rt.Close() }()
		assert.Equal(t, []string{"exa", "tavily", "parallel", "wikipedia"}, rt.WebSearchService.ProviderNames())
	})

	t.Run("preserves_configured_order_with_searxng_and_tavily", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.TavilyAPIKey = "tvly-key"
		cfg.SearXNGURL = "http://127.0.0.1:8088"
		cfg.WebSearchProviders = []string{"searxng", "tavily", "wikipedia"}

		rt, err := New(cfg, Options{EnableSandbox: new(bool)})
		require.NoError(t, err)
		defer func() { _ = rt.Close() }()
		assert.Equal(t, []string{"searxng", "tavily", "wikipedia"}, rt.WebSearchService.ProviderNames())
	})

	t.Run("uninitialized_nil_providers_omits_public_wikipedia", func(t *testing.T) {
		cfg := &config.Config{}
		svc := buildWebSearchService(cfg, nil, nil)
		assert.Empty(t, svc.ProviderNames())
	})
}

func TestResolveEmbedder_DedicatedEndpointAndCredentials(t *testing.T) {
	t.Run("routes embeddings to separate endpoint without leaking OpenAI key", func(t *testing.T) {
		var gotAuth string
		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			assert.Equal(t, "/embeddings", r.URL.Path)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.1, 0.2}}},
			})
		}))
		defer embServer.Close()

		cfg := testConfig(t)
		cfg.OpenAIBaseURL = "https://openrouter.ai/api/v1"
		cfg.OpenAIAPIKey = "openrouter-secret"
		cfg.EmbeddingBaseURL = embServer.URL
		cfg.EmbeddingAPIKey = "gemini-secret"
		cfg.EmbeddingModel = "gemini-embedding-2"

		emb, err := ResolveEmbedder(cfg, embServer.Client(), nil, nil)
		require.NoError(t, err)
		require.NotNil(t, emb)

		vec, err := emb.Embed(context.Background(), "hello")
		require.NoError(t, err)
		assert.Equal(t, []float32{0.1, 0.2}, vec)
		assert.Equal(t, "Bearer gemini-secret", gotAuth)
	})

	t.Run("loopback unauthenticated endpoint works without OpenAI key", func(t *testing.T) {
		gotAuth := "sentinel"
		embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.3}}},
			})
		}))
		defer embServer.Close()

		cfg := testConfig(t)
		cfg.OpenAIAPIKey = ""
		cfg.OpenAIBaseURL = "https://openrouter.ai/api/v1"
		cfg.EmbeddingBaseURL = embServer.URL
		cfg.EmbeddingAPIKey = ""
		cfg.EmbeddingModel = "local-nomic"

		emb, err := ResolveEmbedder(cfg, embServer.Client(), nil, nil)
		require.NoError(t, err)
		require.NotNil(t, emb)

		_, err = emb.Embed(context.Background(), "hello")
		require.NoError(t, err)
		assert.Empty(t, gotAuth)
	})

	t.Run("cross-origin remote endpoint without EMBEDDING_API_KEY fails closed", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.OpenAIBaseURL = "https://openrouter.ai/api/v1"
		cfg.OpenAIAPIKey = "openrouter-secret"
		cfg.EmbeddingBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		cfg.EmbeddingModel = "gemini-embedding-2"

		emb, err := ResolveEmbedder(cfg, nil, nil, nil)
		require.ErrorContains(t, err, "EMBEDDING_API_KEY is required")
		assert.Nil(t, emb)
	})

	t.Run("ResolveManagementEmbedder error references EMBEDDING_API_KEY", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.OpenAIAPIKey = ""
		cfg.GeminiAPIKey = ""
		cfg.OpenAIBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		cfg.EmbeddingModel = "gemini-embedding-2"

		emb, err := ResolveManagementEmbedder(cfg, nil)
		require.ErrorContains(t, err, "EMBEDDING_API_KEY")
		assert.Nil(t, emb)
	})

	t.Run("ResolveManagementEmbedder succeeds with only EMBEDDING_API_KEY", func(t *testing.T) {
		cfg := testConfig(t)
		cfg.OpenAIAPIKey = ""
		cfg.GeminiAPIKey = ""
		cfg.OpenAIBaseURL = "https://openrouter.ai/api/v1"
		cfg.EmbeddingBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		cfg.EmbeddingAPIKey = "emb-only-key"
		cfg.EmbeddingModel = "gemini-embedding-2"

		emb, err := ResolveManagementEmbedder(cfg, nil)
		require.NoError(t, err)
		require.NotNil(t, emb)
	})
}

func TestNew_KeylessLoopbackPrimaryAndSleepIndependence(t *testing.T) {
	var gotAuth string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
	}))
	defer server.Close()

	cfg := testConfig(t)
	cfg.OpenAIAPIKey = ""
	cfg.GeminiAPIKey = ""
	cfg.OpenAIBaseURL = server.URL
	cfg.GeminiBaseURL = server.URL
	cfg.OpenAIModel = "qwen4-35B-A3B"
	cfg.SleepEnabled = false
	cfg.SleepProposerBaseURL = server.URL
	cfg.SleepProposerAPIKey = ""
	cfg.SleepProposerAllowUnauthenticated = false

	rt, err := New(cfg, Options{EnableSandbox: new(bool), HTTPClient: server.Client()})
	require.NoError(t, err)
	defer func() { _ = rt.Close() }()
	require.NotNil(t, rt.LLMClient)
	require.NotNil(t, rt.FSMEngine)
	require.NotNil(t, rt.AgentEngine)

	reply, err := rt.LLMClient.GenerateChatResponse(context.Background(), []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleUser, Content: "ping"},
	})
	require.NoError(t, err)
	assert.Equal(t, "ok", reply)
	assert.Empty(t, gotAuth, "keyless loopback primary must not send Authorization header")

	// Sleep proposer must still reject keyless same-origin when sleep.proposer_allow_unauthenticated is false.
	cfg.SleepEnabled = true
	_, err = New(cfg, Options{EnableSandbox: new(bool), HTTPClient: server.Client()})
	require.ErrorContains(t, err, "sleep proposer")
}

func TestResolveEmbedder_KeylessLoopbackPrimaryReusesClient(t *testing.T) {
	var gotAuth string
	embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
			Object: "list",
			Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.5, 0.25}}},
		})
	}))
	defer embServer.Close()

	cfg := testConfig(t)
	cfg.OpenAIAPIKey = ""
	cfg.GeminiAPIKey = ""
	cfg.OpenAIBaseURL = embServer.URL
	cfg.GeminiBaseURL = embServer.URL
	cfg.EmbeddingBaseURL = ""
	cfg.EmbeddingAPIKey = ""
	cfg.EmbeddingModel = "local-embed"

	emb, err := ResolveEmbedder(cfg, embServer.Client(), nil, nil)
	require.NoError(t, err)
	require.NotNil(t, emb)

	vec, err := emb.Embed(context.Background(), "hello")
	require.NoError(t, err)
	assert.Equal(t, []float32{0.5, 0.25}, vec)
	assert.Empty(t, gotAuth)
}

func TestNew_WiresLLMRouterAndIsolatesTeacherFromEmbedderAndSleep(t *testing.T) {
	var primaryHits, teacherHits, embedHits int
	primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/embeddings") {
			embedHits++
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Object: "list",
				Data:   []openai.Embedding{{Index: 0, Embedding: []float32{0.1, 0.2}}},
			})
			return
		}
		primaryHits++
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"from-primary"}}]}`))
	}))
	defer primarySrv.Close()

	teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		teacherHits++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"from-teacher"}}]}`))
	}))
	defer teacherSrv.Close()

	cfg := testConfig(t)
	cfg.OpenAIAPIKey = ""
	cfg.GeminiAPIKey = ""
	cfg.OpenAIBaseURL = primarySrv.URL
	cfg.GeminiBaseURL = primarySrv.URL
	cfg.OpenAIModel = "qwen4-local"
	cfg.EmbeddingModel = "local-embed"
	cfg.TeacherBaseURL = teacherSrv.URL
	cfg.TeacherModel = "qwen4-teacher"
	cfg.RouterMode = config.RouterModeExplicit
	cfg.SleepEnabled = false
	cfg.SleepProposerBaseURL = primarySrv.URL
	cfg.SleepProposerAllowUnauthenticated = false

	rt, err := New(cfg, Options{EnableSandbox: new(bool)})
	require.NoError(t, err)
	defer func() { _ = rt.Close() }()

	require.NotNil(t, rt.LLMClient)
	require.NotNil(t, rt.LLMRouter)
	assert.Equal(t, config.RouterModeExplicit, rt.LLMRouter.Mode())
	assert.True(t, rt.LLMRouter.TeacherConfigured())
	assert.Equal(t, "qwen4-teacher", rt.LLMRouter.TeacherModel())

	// Unrouted router call uses primary only.
	reply, err := rt.LLMRouter.GenerateChatResponse(context.Background(), []openai.ChatCompletionMessage{
		{Role: openai.ChatMessageRoleUser, Content: "ping"},
	})
	require.NoError(t, err)
	assert.Equal(t, "from-primary", reply)

	// Embedding requests stay on primary/embedding origin, never hitting teacher.
	emb, err := ResolveEmbedder(cfg, primarySrv.Client(), rt.LLMClient, nil)
	require.NoError(t, err)
	require.NotNil(t, emb)
	_, err = emb.Embed(context.Background(), "hello")
	require.NoError(t, err)

	// Sleep proposer remains independent and does not inherit teacher credentials or origin.
	sleepCfg := *cfg
	sleepCfg.SleepProposerBaseURL = teacherSrv.URL
	sleepCfg.SleepProposerModel = "sleep-model"
	sleepCfg.SleepProposerAPIKey = ""
	sleepCfg.SleepProposerAllowUnauthenticated = true
	prop, propErr := sleep.NewLLMProposer(&sleepCfg, teacherSrv.Client())
	require.NoError(t, propErr)
	require.NotNil(t, prop)
	assert.Equal(t, 1, primaryHits)
	assert.Equal(t, 1, embedHits)
	assert.Equal(t, 0, teacherHits)
}
