package adapters

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/llm"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func buildSyntheticBundleForRealGGUF(t *testing.T, realAdapterGGUF, realBaseGGUFSHA string) (manifestPath, manifestSHA, policyDigest string) {
	t.Helper()
	fixturesDir := parityFixturesDir(t)
	srcDir := filepath.Join(fixturesDir, "valid_v2_continual_pass")
	bundleDir := filepath.Join(t.TempDir(), "real_bundle")
	copyDir(t, srcDir, bundleDir)

	// Copy real adapter.gguf into bundleDir/gguf/adapter.gguf.
	dstGGUF := filepath.Join(bundleDir, "gguf", "adapter.gguf")
	in, err := os.ReadFile(realAdapterGGUF)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(dstGGUF, in, 0o600))
	ggufSum := sha256.Sum256(in)
	ggufSHA := hex.EncodeToString(ggufSum[:])
	ggufBytes := int64(len(in))

	// Patch manifest base/compatibility/artifacts to match the real server & adapter bytes.
	manPath := filepath.Join(bundleDir, "adapter_manifest.json")
	rawMan, err := os.ReadFile(manPath)
	require.NoError(t, err)
	var man map[string]any
	require.NoError(t, json.Unmarshal(rawMan, &man))

	baseMap := man["base"].(map[string]any)
	baseMap["serving_gguf_sha256"] = realBaseGGUFSHA
	compMap := man["compatibility"].(map[string]any)
	compMap["backend"] = "llama-server"
	compMap["tested_base_gguf_sha256"] = realBaseGGUFSHA
	compMap["runtime_build"] = "vulkan-unsloth-b13146"
	artsMap := man["artifacts"].(map[string]any)
	ggufMap := artsMap["gguf"].(map[string]any)
	ggufMap["sha256"] = ggufSHA
	ggufMap["bytes"] = ggufBytes

	evMap := man["evaluation"].(map[string]any)
	policyDigest = evMap["gate_policy_digest"].(string)

	// Update report's artifact digests too so semantic cross-check passes.
	repPath := filepath.Join(bundleDir, "offline_gate_report.json")
	rawRep, err := os.ReadFile(repPath)
	require.NoError(t, err)
	var rep map[string]any
	require.NoError(t, json.Unmarshal(rawRep, &rep))
	if rArts, ok := rep["artifacts"].(map[string]any); ok {
		if rg, ok := rArts["gguf"].(map[string]any); ok {
			rg["sha256"] = ggufSHA
			rg["bytes"] = ggufBytes
		}
	}
	if rAd, ok := rep["artifact_digests"].(map[string]any); ok {
		rAd["gguf"] = ggufSHA
	}
	newRepBytes, err := json.MarshalIndent(rep, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(repPath, newRepBytes, 0o600))
	repSum := sha256.Sum256(newRepBytes)
	evMap["report_sha256"] = hex.EncodeToString(repSum[:])

	newManBytes, err := json.MarshalIndent(man, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(manPath, newManBytes, 0o600))
	manSum := sha256.Sum256(newManBytes)
	manifestSHA = hex.EncodeToString(manSum[:])
	require.NoError(t, os.WriteFile(manPath+".sha256", []byte(fmt.Sprintf("%s  adapter_manifest.json\n", manifestSHA)), 0o600))

	return manPath, manifestSHA, policyDigest
}

// TestRealLlamaServer_PreloadedPromoteAndRollback exercises a real local llama-server binary
// end-to-end with an isolated test-only trust root (unreachable from production CLI/flags).
// Run explicitly with:
//
//	BOB_REAL_LLAMA_INTEGRATION=1 GOEXPERIMENT=simd go test -v -run TestRealLlamaServer_PreloadedPromoteAndRollback ./internal/adapters
func TestRealLlamaServer_PreloadedPromoteAndRollback(t *testing.T) {
	if os.Getenv("BOB_REAL_LLAMA_INTEGRATION") != "1" {
		t.Skip("set BOB_REAL_LLAMA_INTEGRATION=1 to run isolated real llama-server test")
	}

	home, err := os.UserHomeDir()
	require.NoError(t, err)
	serverBin := filepath.Join(home, ".cache/lemonade/bin/llamacpp/vulkan-unsloth-b13146/llama-server")
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	require.NoError(t, err)
	baseGGUF := filepath.Join(repoRoot, "eval/peso/runs/qwen2.5-7b-instruct-q8_0.gguf")
	adapterGGUF := filepath.Join(repoRoot, "eval/peso/runs/conclusive_v3_qwen7b/alignment_v1/candidates/cycle_a_lr1em04_s35_l5p0/adapter.gguf")

	for _, p := range []string{serverBin, baseGGUF, adapterGGUF} {
		require.FileExists(t, p)
	}

	baseGGUFSHA, err := fileSHA256Hex(baseGGUF)
	require.NoError(t, err)
	adapterGGUFSHA, err := fileSHA256Hex(adapterGGUF)
	require.NoError(t, err)

	manifestPath, manifestSHA, policyDigest := buildSyntheticBundleForRealGGUF(t, adapterGGUF, baseGGUFSHA)
	// Validate bundle using exact production verifier before launching server.
	_, err = VerifyBundle(manifestPath, VerifyOptions{})
	require.NoError(t, err)

	// Pick an ephemeral free loopback port.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	port := ln.Addr().(*net.TCPAddr).Port
	require.NoError(t, ln.Close())
	endpoint := fmt.Sprintf("http://127.0.0.1:%d", port)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	cmd := exec.CommandContext(ctx, serverBin,
		"-m", baseGGUF,
		"--alias", "qwen2.5-7b-instruct",
		"--host", "127.0.0.1",
		"--port", fmt.Sprintf("%d", port),
		"-c", "2048",
		"-n", "32",
		"--temp", "0.0",
		"--no-warmup",
		"--lora-init-without-apply",
		"--lora", adapterGGUF,
	)
	cmd.Env = append(os.Environ(), fmt.Sprintf("LD_LIBRARY_PATH=%s", filepath.Dir(serverBin)))
	logFile, err := os.Create(filepath.Join(t.TempDir(), "llama.log"))
	require.NoError(t, err)
	defer func() { _ = logFile.Close() }()
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	require.NoError(t, cmd.Start())
	defer func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
	}()

	// Wait for /health == ok.
	hc := &http.Client{Timeout: 2 * time.Second}
	require.Eventually(t, func() bool {
		resp, gErr := hc.Get(endpoint + "/health")
		if gErr != nil {
			return false
		}
		_ = resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, 90*time.Second, 500*time.Millisecond)

	inv := &ServingInventory{
		BackendKind:      "llama-server",
		InstanceID:       "real-b13146-test",
		Endpoint:         endpoint,
		ExecutableBuild:  "vulkan-unsloth-b13146",
		BaseModel:        "qwen2.5-7b-instruct",
		BaseDigestSHA256: baseGGUFSHA,
		PreloadedSlots: []PreloadedSlotRecord{
			{SlotID: 0, Path: adapterGGUF, GGUFSHA256: adapterGGUFSHA, ManifestSHA256: manifestSHA, AdapterID: "cycle-a-real-test"},
		},
	}
	backend, err := NewLlamaPreloadedBackend(inv, "", 30*time.Second)
	require.NoError(t, err)

	// Explicitly log whether b13146 applied scale=1.0 despite --lora-init-without-apply, then normalize to bare base.
	rawObs, err := backend.Observe(ctx)
	require.NoError(t, err)
	t.Logf("Initial llama-server Observe: active_is_base=%v ambiguous=%v slots=%+v", rawObs.ActiveIsBase, rawObs.Ambiguous, rawObs.Slots)
	require.NoError(t, backend.InitializeToBase(ctx))

	dataDir := t.TempDir()
	reg, err := OpenRegistry(ctx, dataDir)
	require.NoError(t, err)
	defer func() { _ = reg.Close() }()
	stg, err := NewStagingStore(dataDir)
	require.NoError(t, err)

	llmCli := llm.NewClient(&config.Config{OpenAIAPIKey: "local", OpenAIBaseURL: endpoint + "/v1", OpenAIModel: "qwen2.5-7b-instruct"}, nil)
	router, err := llm.NewRouter(&config.Config{OpenAIModel: "qwen2.5-7b-instruct", RouterMode: config.RouterModeOff}, llmCli, nil)
	require.NoError(t, err)

	mgr, err := NewLifecycleManager(LifecycleConfig{
		DataDir:          dataDir,
		Backend:          backend,
		Registry:         reg,
		Staging:          stg,
		Router:           router,
		DrainTimeout:     10 * time.Second,
		OperationTimeout: 60 * time.Second,
		ServingTarget: ServingTarget{
			Backend:               "llama-server",
			ServingBaseGGUFSHA256: baseGGUFSHA,
			RuntimeBuild:          "vulkan-unsloth-b13146",
		},
	})
	require.NoError(t, err)
	defer func() { _ = mgr.Close() }()
	// Test-only trust root unreachable from production promotion flags.
	mgr.trustPolicy = newTrustPolicyForTest(policyDigest)
	mgr.trustOverride = true

	require.NoError(t, mgr.ReconcileStartup(ctx))

	sockDir := filepath.Join(t.TempDir(), "rt")
	require.NoError(t, os.MkdirAll(sockDir, 0o700))
	sockPath := filepath.Join(sockDir, "adapters.sock")
	ipcSrv, err := NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	require.NoError(t, ipcSrv.Start())
	defer func() { _ = ipcSrv.Stop(context.Background()) }()
	ipcCli, err := NewIPCClient(sockPath)
	require.NoError(t, err)

	// 1. Live bare base traffic (gen 1).
	_, dec1, err := router.CreateRoutedChatCompletion(ctx, openai.ChatCompletionRequest{
		MaxCompletionTokens: 8,
		Messages:            []openai.ChatCompletionMessage{{Role: "user", Content: "Reply with OK."}},
	}, llm.RouteRequest{RequestedTier: llm.TierPrimary})
	require.NoError(t, err)
	assert.Equal(t, uint64(1), dec1.Generation)

	// 2. Promote adapter via IPC (gen 1 -> 2).
	promOp, err := ipcCli.Promote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	doneProm, err := ipcCli.WaitOperation(ctx, promOp.OperationID, 100*time.Millisecond)
	require.NoError(t, err)
	require.Equal(t, OpStateCommitted, doneProm.State, doneProm.ErrorText)

	_, dec2, err := router.CreateRoutedChatCompletion(ctx, openai.ChatCompletionRequest{
		MaxCompletionTokens: 8,
		Messages:            []openai.ChatCompletionMessage{{Role: "user", Content: "Reply with OK."}},
	}, llm.RouteRequest{RequestedTier: llm.TierPrimary})
	require.NoError(t, err)
	assert.Equal(t, uint64(2), dec2.Generation)
	assert.Equal(t, manifestSHA, dec2.ManifestSHA256)

	// 3. One-command rollback via IPC (gen 2 -> 3).
	rbOp, err := ipcCli.Rollback(ctx, RollbackRequest{ExpectedGeneration: 2})
	require.NoError(t, err)
	doneRB, err := ipcCli.WaitOperation(ctx, rbOp.OperationID, 100*time.Millisecond)
	require.NoError(t, err)
	require.Equal(t, OpStateCommitted, doneRB.State, doneRB.ErrorText)

	_, dec3, err := router.CreateRoutedChatCompletion(ctx, openai.ChatCompletionRequest{
		MaxCompletionTokens: 8,
		Messages:            []openai.ChatCompletionMessage{{Role: "user", Content: "Reply with OK."}},
	}, llm.RouteRequest{RequestedTier: llm.TierPrimary})
	require.NoError(t, err)
	assert.Equal(t, uint64(3), dec3.Generation)
	assert.Empty(t, dec3.ManifestSHA256)
}
