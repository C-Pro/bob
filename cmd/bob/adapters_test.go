package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"bob/internal/adapters"
	"bob/internal/bootstrap"
	"bob/internal/config"
	"bob/internal/llm"
	"bob/internal/sandbox"
	"bob/internal/tools"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type cliFakeBackend struct {
	serverID string
	obs      adapters.ObservedState
}

func (b *cliFakeBackend) Inspect(_ context.Context) (adapters.ServerState, error) {
	return adapters.ServerState{
		BackendKind:    "llama-server-gguf",
		ServerIdentity: b.serverID,
		BaseModel:      "Qwen4-35B-A3B",
		Capabilities:   adapters.ServerCapabilities{DynamicLoad: true, ConcurrentResidency: true, ServerIdentity: b.serverID},
		Healthy:        true,
	}, nil
}

func (b *cliFakeBackend) Prepare(_ context.Context, spec adapters.DeploymentSpec) (adapters.BackendBinding, error) {
	return adapters.BackendBinding{
		DeploymentID: spec.DeploymentID, ArtifactSHA256: spec.ArtifactSHA256, IsBase: spec.IsBase,
		BackendKind: "llama-server-gguf", ServerIdentity: b.serverID, RequestModel: spec.RequestModel, BaseModel: spec.BaseModel,
	}, nil
}

func (b *cliFakeBackend) Verify(_ context.Context, _ adapters.BackendBinding) error { return nil }

func (b *cliFakeBackend) Activate(_ context.Context, binding adapters.BackendBinding) error {
	b.obs = adapters.ObservedState{
		ServerIdentity: b.serverID, BaseModel: binding.BaseModel, ActiveDeploymentID: binding.DeploymentID,
		ActiveArtifactSHA: binding.ArtifactSHA256, ActiveIsBase: binding.IsBase, ActiveRequestModel: binding.RequestModel, Healthy: true,
	}
	return nil
}

func (b *cliFakeBackend) Observe(_ context.Context) (adapters.ObservedState, error) { return b.obs, nil }
func (b *cliFakeBackend) Retire(_ context.Context, _ adapters.BackendBinding) error { return nil }

func TestAdaptersCLI_DispatchesWithoutRuntimeAndEnforcesSecurityBoundary(t *testing.T) {
	ctx := context.Background()
	dataDir := t.TempDir()
	sockDir := filepath.Join(t.TempDir(), "sock")
	require.NoError(t, os.MkdirAll(sockDir, 0o700))
	sockPath := filepath.Join(sockDir, "adapters.sock")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "ok"}}},
		})
	}))
	defer srv.Close()

	cli := llm.NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srv.URL + "/v1", OpenAIModel: "Qwen4-35B-A3B"}, srv.Client())
	router, err := llm.NewRouter(&config.Config{OpenAIModel: "Qwen4-35B-A3B", RouterMode: config.RouterModeOff}, cli, nil)
	require.NoError(t, err)

	reg, err := adapters.OpenRegistry(ctx, dataDir)
	require.NoError(t, err)
	defer func() { _ = reg.Close() }()
	stg, err := adapters.NewStagingStore(dataDir)
	require.NoError(t, err)
	backend := &cliFakeBackend{
		serverID: "cli-srv",
		obs:      adapters.ObservedState{ServerIdentity: "cli-srv", BaseModel: "Qwen4-35B-A3B", ActiveIsBase: true, ActiveRequestModel: "Qwen4-35B-A3B", Healthy: true},
	}
	mgr, err := adapters.NewLifecycleManager(adapters.LifecycleConfig{
		DataDir: dataDir, Backend: backend, Registry: reg, Staging: stg, Router: router,
	})
	require.NoError(t, err)
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	ipc, err := adapters.NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	require.NoError(t, ipc.Start())
	defer func() { _ = ipc.Stop(context.Background()) }()

	factoryCalled := false
	neverFactory := func(_ *config.Config, _ bootstrap.Options) (*bootstrap.Runtime, error) {
		factoryCalled = true
		return nil, assert.AnError
	}

	// status
	var out, errBuf bytes.Buffer
	code := runWithFactory([]string{"adapters", "status", "--socket", sockPath}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 0, code, errBuf.String())
	assert.False(t, factoryCalled)
	assert.Contains(t, out.String(), `"active_is_base": true`)

	// history
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "history", "--socket", sockPath}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 0, code, errBuf.String())
	assert.False(t, factoryCalled)
	assert.Contains(t, out.String(), `"audit_log"`)

	// verify (valid structure passes verify; prod eligibility fails closed because test v2 digest is not in ProductionTrustPolicy)
	fixtureManifest := filepath.Join("..", "..", "eval", "peso", "tests", "fixtures", "adapter_parity_v1", "valid_v2_continual_pass", "adapter_manifest.json")
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "verify", fixtureManifest}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 0, code, errBuf.String())
	assert.Contains(t, out.String(), `"verified": true`)

	bundle, vErr := adapters.VerifyBundle(fixtureManifest, adapters.VerifyOptions{})
	require.NoError(t, vErr)
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "verify", "--expected-sha256", bundle.ManifestSHA256, "--backend", "llama-server-gguf", fixtureManifest}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 1, code)
	assert.Contains(t, out.String(), `"promotion_eligible": false`)

	// promote rejects ineligible bundle against ProductionTrustPolicy (zero bypass flags).
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "promote", "--socket", sockPath, "--manifest", fixtureManifest, "--expected-generation", "1", bundle.ManifestSHA256}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 1, code)
	assert.Contains(t, errBuf.String(), "not eligible")

	// Documented positional-first syntax: `bob adapters promote <sha> --expected-generation <n> --socket ...`
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "promote", bundle.ManifestSHA256, "--expected-generation", "1", "--manifest", fixtureManifest, "--socket", sockPath}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 1, code)
	assert.Contains(t, errBuf.String(), "not eligible")

	// Documented positional-first verify syntax.
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "verify", fixtureManifest, "--expected-sha256", bundle.ManifestSHA256, "--backend", "llama-server-gguf"}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 1, code)
	assert.Contains(t, out.String(), `"promotion_eligible": false`)

	// rollback with no previous deployment fails cleanly.
	out.Reset()
	errBuf.Reset()
	code = runWithFactory([]string{"adapters", "rollback", "--socket", sockPath, "--expected-generation", "1"}, nil, &out, &errBuf, neverFactory)
	assert.Equal(t, 1, code)
	assert.False(t, factoryCalled)

	// Verify zero adapter mutation tools exist in internal/tools or internal/commands.
	regTools := tools.NewRegistry(nil, nil, nil)
	for _, def := range regTools.ToolDefinitions() {
		name := strings.ToLower(def.Function.Name)
		assert.NotContains(t, name, "promote_adapter")
		assert.NotContains(t, name, "rollback_adapter")
		assert.NotContains(t, name, "adapter_promote")
		assert.NotContains(t, name, "adapter_rollback")
	}
	cmdEntries, err := os.ReadDir(filepath.Join("..", "..", "internal", "commands"))
	require.NoError(t, err)
	for _, ent := range cmdEntries {
		name := strings.ToLower(ent.Name())
		assert.NotContains(t, name, "adapter")
		assert.NotContains(t, name, "promote")
		assert.NotContains(t, name, "rollback")
	}

	// Verify sandbox mount policy excludes $XDG_RUNTIME_DIR/bob and <data_dir>/adapters.
	t.Setenv("XDG_RUNTIME_DIR", sockDir)
	protected := append(sandbox.DefaultSensitivePaths(), filepath.Join(dataDir, "adapters"), sockPath, filepath.Dir(sockPath))
	adapterDir := filepath.Join(dataDir, "adapters")
	require.NoError(t, os.MkdirAll(adapterDir, 0o700))
	_, err = sandbox.ValidateWorkspaceDir(adapterDir, "", protected)
	require.Error(t, err)
	xdgBob := filepath.Join(sockDir, "bob")
	require.NoError(t, os.MkdirAll(xdgBob, 0o700))
	_, err = sandbox.ValidateWorkspaceDir(xdgBob, "", protected)
	require.Error(t, err)
}
