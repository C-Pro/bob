package adapters

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestVLLMBackend_LoadVerifyActivateObserveRetire(t *testing.T) {
	ctx := context.Background()
	var mu sync.Mutex
	models := map[string]bool{"Qwen/Qwen4-35B-A3B": true}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
			mu.Lock()
			var data []map[string]string
			for id := range models {
				data = append(data, map[string]string{"id": id})
			}
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/load_lora_adapter":
			var req map[string]string
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			models[req["lora_name"]] = true
			mu.Unlock()
			_, _ = w.Write([]byte(`{"status":"loaded"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/v1/unload_lora_adapter":
			var req map[string]string
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			delete(models, req["lora_name"])
			mu.Unlock()
			_, _ = w.Write([]byte(`{"status":"unloaded"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			m, _ := body["model"].(string)
			mu.Lock()
			ok := models[m]
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "OK"}}},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	peftDir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(peftDir, "adapter_config.json"), []byte(`{}`), 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(peftDir, "adapter_model.safetensors"), []byte("weights"), 0o600))

	inv := &ServingInventory{
		BackendKind:     "vllm",
		InstanceID:      "vllm-1",
		Endpoint:        srv.URL + "/v1",
		ExecutableBuild: "vllm-0.8.0",
		BaseModel:       "Qwen/Qwen4-35B-A3B",
		HFModelID:       "Qwen/Qwen4-35B-A3B",
		HFRevision:      strings.Repeat("a", 40),
	}
	vllm, err := NewVLLMBackend(inv, "", 5*time.Second)
	require.NoError(t, err)

	st, err := vllm.Inspect(ctx)
	require.NoError(t, err)
	assert.Equal(t, "peft", st.Capabilities.ArtifactFormat)
	assert.True(t, st.Capabilities.PerRequestSelect)
	assert.True(t, st.Capabilities.ConcurrentResidency)

	manSHA := strings.Repeat("b", 64)
	binding, err := vllm.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-vllm-1",
		ArtifactSHA256: manSHA,
		PEFTDir:        peftDir,
	})
	require.NoError(t, err)
	assert.Equal(t, "peso_lora_"+manSHA[:16], binding.RequestModel)
	require.NoError(t, vllm.Verify(ctx, binding))
	require.NoError(t, vllm.Activate(ctx, binding))

	obs, err := vllm.Observe(ctx)
	require.NoError(t, err)
	assert.False(t, obs.ActiveIsBase)
	assert.Equal(t, manSHA, obs.ActiveArtifactSHA)
	assert.Equal(t, "peso_lora_"+manSHA[:16], obs.ActiveRequestModel)

	// Simulate server restart losing loaded LoRA: Observe must report mismatch (never claim active adapter still resident).
	mu.Lock()
	delete(models, binding.RequestModel)
	mu.Unlock()
	obsAfterRestart, err := vllm.Observe(ctx)
	require.NoError(t, err)
	assert.True(t, obsAfterRestart.ActiveIsBase)

	// Reintroducing the vanished name externally must NOT inherit evicted provenance in Prepare, Observe, or Verify.
	mu.Lock()
	models[binding.RequestModel] = true
	mu.Unlock()
	obsReintro, err := vllm.Observe(ctx)
	require.NoError(t, err)
	assert.True(t, obsReintro.Ambiguous, "reintroduced active model name without provenance must be ambiguous")
	assert.False(t, obsReintro.Healthy)
	assert.Empty(t, obsReintro.ActiveArtifactSHA)
	err = vllm.Verify(ctx, binding)
	require.ErrorIs(t, err, ErrBackendAmbiguous)
	_, err = vllm.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-vllm-reintroduced",
		ArtifactSHA256: manSHA,
		PEFTDir:        peftDir,
	})
	require.ErrorIs(t, err, ErrBackendAmbiguous)

	// Clean up external entry, then re-load and Retire cleanly.
	mu.Lock()
	delete(models, binding.RequestModel)
	mu.Unlock()
	binding2, err := vllm.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-vllm-2",
		ArtifactSHA256: manSHA,
		PEFTDir:        peftDir,
	})
	require.NoError(t, err)
	require.NoError(t, vllm.Retire(ctx, binding2))
	mu.Lock()
	assert.False(t, models[binding2.RequestModel])
	mu.Unlock()

	// Pre-existing untracked peso_lora_* model name in /v1/models must be rejected (never adopted).
	untrackedSHA := strings.Repeat("c", 64)
	mu.Lock()
	models[vllmLoRAModelName(untrackedSHA)] = true
	mu.Unlock()
	_, err = vllm.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-vllm-untracked",
		ArtifactSHA256: untrackedSHA,
		PEFTDir:        peftDir,
	})
	require.ErrorIs(t, err, ErrBackendAmbiguous)

	// Invalid artifact SHA-256 must fail closed.
	_, err = vllm.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-vllm-badsha",
		ArtifactSHA256: "short",
		PEFTDir:        peftDir,
	})
	require.Error(t, err)
}

func TestVLLM_RejectsGGUFOnlyCompatibilityManifest(t *testing.T) {
	manifestPath, manifestSHA, _, trust := loadValidV2ParityFixture(t)
	bundle, err := VerifyBundle(manifestPath, VerifyOptions{})
	require.NoError(t, err)
	// Valid GGUF parity fixture must be rejected when targeted at vllm.
	err = CheckPromotionEligibility(bundle, PromotionCheckRequest{
		ExpectedManifestSHA256: manifestSHA,
		Target: ServingTarget{
			Backend:      "vllm",
			HFModelID:    "Qwen/Qwen2.5-7B-Instruct",
			HFRevision:   strings.Repeat("a", 40),
			RuntimeBuild: "vllm-0.8.0",
		},
		TrustPolicy: &trust,
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "target backend mismatch")
}
