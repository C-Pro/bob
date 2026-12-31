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

type mockLlamaServer struct {
	mu              sync.Mutex
	srv             *httptest.Server
	adapters        []llamaAdapterEntry
	ignoreZeroOnID  int
	lastPostPayload []llamaScaleUpdate
}

func newMockLlamaServer(t *testing.T, adapters []llamaAdapterEntry) *mockLlamaServer {
	t.Helper()
	m := &mockLlamaServer{adapters: adapters, ignoreZeroOnID: -1}
	m.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/health":
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/lora-adapters":
			m.mu.Lock()
			data, _ := json.Marshal(m.adapters)
			m.mu.Unlock()
			_, _ = w.Write(data)
		case r.Method == http.MethodPost && r.URL.Path == "/lora-adapters":
			var upd []llamaScaleUpdate
			if err := json.NewDecoder(r.Body).Decode(&upd); err != nil {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			m.mu.Lock()
			m.lastPostPayload = upd
			for _, u := range upd {
				for i := range m.adapters {
					if m.adapters[i].ID == u.ID {
						if m.ignoreZeroOnID == u.ID && u.Scale == 0.0 {
							continue
						}
						m.adapters[i].Scale = u.Scale
					}
				}
			}
			m.mu.Unlock()
			_, _ = w.Write([]byte(`{"success":true}`))
		case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
			_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
				Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "OK"}}},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(m.srv.Close)
	return m
}

func TestLlamaPreloadedBackend_FullVectorZeroingAndReadback(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	a0 := filepath.Join(tmp, "a0.gguf")
	a1 := filepath.Join(tmp, "a1.gguf")
	require.NoError(t, os.WriteFile(a0, []byte("gguf0"), 0o600))
	require.NoError(t, os.WriteFile(a1, []byte("gguf1"), 0o600))
	sha0, err := fileSHA256Hex(a0)
	require.NoError(t, err)
	sha1, err := fileSHA256Hex(a1)
	require.NoError(t, err)

	// Simulate vulkan-unsloth-b13146 quirk: both slots report scale=1.0 on startup.
	mock := newMockLlamaServer(t, []llamaAdapterEntry{
		{ID: 0, Path: a0, Scale: 1.0},
		{ID: 1, Path: a1, Scale: 1.0},
	})
	inv := &ServingInventory{
		BackendKind:      "llama-server",
		InstanceID:       "inst-preloaded",
		Endpoint:         mock.srv.URL,
		ExecutableBuild:  "b13146",
		BaseModel:        "Qwen4-35B-A3B",
		BaseDigestSHA256: strings.Repeat("a", 64),
		PreloadedSlots: []PreloadedSlotRecord{
			{SlotID: 0, Path: a0, GGUFSHA256: sha0, ManifestSHA256: strings.Repeat("1", 64)},
			{SlotID: 1, Path: a1, GGUFSHA256: sha1, ManifestSHA256: strings.Repeat("2", 64)},
		},
	}
	backend, err := NewLlamaPreloadedBackend(inv, "", 5*time.Second)
	require.NoError(t, err)

	// Ambiguous startup state detected.
	obs, err := backend.Observe(ctx)
	require.NoError(t, err)
	assert.True(t, obs.Ambiguous)

	// InitializeToBase explicitly zeroes ALL slots and verifies readback.
	require.NoError(t, backend.InitializeToBase(ctx))
	obs, err = backend.Observe(ctx)
	require.NoError(t, err)
	assert.False(t, obs.Ambiguous)
	assert.True(t, obs.ActiveIsBase)

	// Activate slot 1 must send full vector zeroing slot 0.
	binding1, err := backend.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-1",
		ArtifactSHA256: strings.Repeat("2", 64),
		GGUFPath:       a1,
	})
	require.NoError(t, err)
	require.NoError(t, backend.Activate(ctx, binding1))
	assert.Len(t, mock.lastPostPayload, 2)
	for _, u := range mock.lastPostPayload {
		if u.ID == 0 {
			assert.Equal(t, 0.0, u.Scale)
		} else {
			assert.Equal(t, 1.0, u.Scale)
		}
	}
	require.NoError(t, backend.Verify(ctx, binding1))

	// Unstaged adapter returns ErrRequiresStaging.
	_, err = backend.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-x",
		ArtifactSHA256: strings.Repeat("9", 64),
	})
	require.ErrorIs(t, err, ErrRequiresStaging)

	// Readback mismatch fails closed.
	mock.ignoreZeroOnID = 1
	err = backend.InitializeToBase(ctx)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "readback scale")

	// Conflicting manifest SHA must be rejected even when GGUF SHA matches.
	_, err = backend.Prepare(ctx, DeploymentSpec{
		DeploymentID:   "dep-conflict",
		ArtifactSHA256: strings.Repeat("8", 64),
		GGUFPath:       a1,
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "manifest digest mismatch")
}

func TestLlamaPreloadedBackend_RejectsMissingDuplicateAndEmptySlots(t *testing.T) {
	tmp := t.TempDir()
	a0 := filepath.Join(tmp, "a0.gguf")
	a1 := filepath.Join(tmp, "a1.gguf")
	require.NoError(t, os.WriteFile(a0, []byte("gguf0"), 0o600))
	require.NoError(t, os.WriteFile(a1, []byte("gguf1"), 0o600))
	sha0, err := fileSHA256Hex(a0)
	require.NoError(t, err)
	sha1, err := fileSHA256Hex(a1)
	require.NoError(t, err)

	inv := &ServingInventory{
		BackendKind:      "llama-server",
		InstanceID:       "inst-strict",
		Endpoint:         "http://127.0.0.1:19991",
		ExecutableBuild:  "b13146",
		BaseModel:        "Qwen4-35B-A3B",
		BaseDigestSHA256: strings.Repeat("a", 64),
		PreloadedSlots: []PreloadedSlotRecord{
			{SlotID: 0, Path: a0, GGUFSHA256: sha0, ManifestSHA256: strings.Repeat("1", 64)},
			{SlotID: 1, Path: a1, GGUFSHA256: sha1, ManifestSHA256: strings.Repeat("2", 64)},
		},
	}

	// Empty server response when PreloadedSlots is non-empty must fail.
	_, _, err = bindLlamaSlots(nil, inv)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "missing from server response")

	// Missing slot 1 must fail.
	_, _, err = bindLlamaSlots([]llamaAdapterEntry{{ID: 0, Path: a0, Scale: 0.0}}, inv)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "missing from server response")

	// Duplicate slot ID must fail.
	_, _, err = bindLlamaSlots([]llamaAdapterEntry{
		{ID: 0, Path: a0, Scale: 0.0},
		{ID: 0, Path: a0, Scale: 0.0},
		{ID: 1, Path: a1, Scale: 0.0},
	}, inv)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "duplicate preloaded lora slot id")
}

func TestLlamaBlueGreenBackend_SwapAndRequiresStaging(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	a0 := filepath.Join(tmp, "a0.gguf")
	require.NoError(t, os.WriteFile(a0, []byte("gguf0"), 0o600))
	sha0, err := fileSHA256Hex(a0)
	require.NoError(t, err)
	manSHA := strings.Repeat("f", 64)

	blueSrv := newMockLlamaServer(t, nil)
	greenSrv := newMockLlamaServer(t, []llamaAdapterEntry{{ID: 0, Path: a0, Scale: 1.0}})

	blueInv := &ServingInventory{
		BackendKind: "llama-server", InstanceID: "blue", Endpoint: blueSrv.srv.URL,
		ExecutableBuild: "b13146", BaseModel: "Qwen4-35B-A3B", BaseDigestSHA256: strings.Repeat("a", 64),
	}
	greenInv := &ServingInventory{
		BackendKind: "llama-server", InstanceID: "green", Endpoint: greenSrv.srv.URL,
		ExecutableBuild: "b13146", BaseModel: "Qwen4-35B-A3B", BaseDigestSHA256: strings.Repeat("a", 64),
		PreloadedSlots: []PreloadedSlotRecord{{SlotID: 0, Path: a0, GGUFSHA256: sha0, ManifestSHA256: manSHA}},
	}
	bg, err := NewLlamaBlueGreenBackend(blueInv, greenInv, "", 5*time.Second)
	require.NoError(t, err)

	st, err := bg.Inspect(ctx)
	require.NoError(t, err)
	assert.True(t, st.Capabilities.ConcurrentResidency)
	assert.False(t, st.Capabilities.GlobalScaleSwitch)

	// Missing candidate returns ErrRequiresStaging.
	_, err = bg.Prepare(ctx, DeploymentSpec{DeploymentID: "dep-miss", ArtifactSHA256: strings.Repeat("e", 64)})
	require.ErrorIs(t, err, ErrRequiresStaging)

	binding, err := bg.Prepare(ctx, DeploymentSpec{DeploymentID: "dep-green", ArtifactSHA256: manSHA})
	require.NoError(t, err)
	assert.Equal(t, greenSrv.srv.URL, binding.Endpoint)
	require.NoError(t, bg.Verify(ctx, binding))
	require.NoError(t, bg.Activate(ctx, binding))

	obs, err := bg.Observe(ctx)
	require.NoError(t, err)
	assert.Equal(t, manSHA, obs.ActiveArtifactSHA)
	assert.NotEmpty(t, obs.Slots, "standby instance must be reported for startup reconciliation")

	// Unknown endpoint in Verify must fail instead of falling back to active instance.
	err = bg.Verify(ctx, BackendBinding{Endpoint: "http://127.0.0.1:1"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unknown blue/green endpoint")
}

func TestLlamaBlueGreenBackend_RejectsInvalidPairs(t *testing.T) {
	base := &ServingInventory{
		BackendKind: "llama-server", InstanceID: "blue", Endpoint: "http://127.0.0.1:15432",
		ExecutableBuild: "b13146", BaseModel: "Qwen4-35B-A3B", BaseDigestSHA256: strings.Repeat("a", 64),
	}

	// Same InstanceID rejected.
	sameID := *base
	sameID.Endpoint = "http://127.0.0.1:15433"
	_, err := NewLlamaBlueGreenBackend(base, &sameID, "", time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "distinct instance_id")

	// Same Endpoint rejected.
	sameEP := *base
	sameEP.InstanceID = "green"
	sameEP.Endpoint = "http://127.0.0.1:15432/v1"
	_, err = NewLlamaBlueGreenBackend(base, &sameEP, "", time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "distinct endpoints")

	// Equivalent origin (case + default port) rejected.
	equivBase := *base
	equivBase.Endpoint = "http://localhost"
	equivEP := equivBase
	equivEP.InstanceID = "green"
	equivEP.Endpoint = "http://LOCALHOST:80"
	_, err = NewLlamaBlueGreenBackend(&equivBase, &equivEP, "", time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "distinct endpoints")

	// Mismatched base digest rejected.
	diffBase := *base
	diffBase.InstanceID = "green"
	diffBase.Endpoint = "http://127.0.0.1:15433"
	diffBase.BaseDigestSHA256 = strings.Repeat("b", 64)
	_, err = NewLlamaBlueGreenBackend(base, &diffBase, "", time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "base_digest_sha256 mismatch")

	// Mismatched executable build rejected.
	diffBuild := *base
	diffBuild.InstanceID = "green"
	diffBuild.Endpoint = "http://127.0.0.1:15433"
	diffBuild.ExecutableBuild = "b99999"
	_, err = NewLlamaBlueGreenBackend(base, &diffBuild, "", time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "executable_build mismatch")
}

func TestServingInventory_ValidationAndSecureLoad(t *testing.T) {
	base := ServingInventory{
		BackendKind: "llama-server", InstanceID: "inv-1", Endpoint: "http://127.0.0.1:15432",
		ExecutableBuild: "b13146", BaseModel: "Qwen4", BaseDigestSHA256: strings.Repeat("a", 64),
	}
	for _, badEP := range []string{
		"ftp://127.0.0.1:15432",
		"http://user:pass@127.0.0.1:15432",
		"http://127.0.0.1:15432?token=secret",
		"http://127.0.0.1:15432#frag",
		"http://127.0.0.1:15432#",
		"http://127.0.0.1:/",
		"127.0.0.1:15432",
		"http://127.0.0.1:99999",
	} {
		inv := base
		inv.Endpoint = badEP
		require.Error(t, ValidateServingInventory(&inv), "expected error for endpoint %q", badEP)
	}

	tmp := t.TempDir()
	goodPath := filepath.Join(tmp, "inv.json")
	raw, err := json.Marshal(base)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(goodPath, raw, 0o600))
	loaded, err := LoadServingInventory(goodPath)
	require.NoError(t, err)
	assert.Equal(t, "inv-1", loaded.InstanceID)

	// Group/other readable file must fail closed.
	loosePath := filepath.Join(tmp, "loose.json")
	require.NoError(t, os.WriteFile(loosePath, raw, 0o644))
	_, err = LoadServingInventory(loosePath)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unsafe permissions")

	// Symlink must fail closed via O_NOFOLLOW.
	linkPath := filepath.Join(tmp, "link.json")
	require.NoError(t, os.Symlink(goodPath, linkPath))
	_, err = LoadServingInventory(linkPath)
	require.Error(t, err)
}

type fakeSupervisor struct {
	mu          sync.Mutex
	running     bool
	instanceID  string
	nextID      string
	nextInvID   string
	stopCalls   int
	startSpecs  []LaunchSpec
	inv         *ServingInventory
	currentSpec LaunchSpec
}

func (f *fakeSupervisor) Status(_ context.Context) (SupervisorStatus, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var invCopy *ServingInventory
	if f.inv != nil {
		cp := *f.inv
		invCopy = &cp
	}
	return SupervisorStatus{Running: f.running, InstanceID: f.instanceID, LaunchSpec: cloneLaunchSpec(f.currentSpec), Inventory: invCopy}, nil
}

func (f *fakeSupervisor) Stop(_ context.Context) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stopCalls++
	f.running = false
	return nil
}

func (f *fakeSupervisor) Start(_ context.Context, spec LaunchSpec) (SupervisorStatus, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.startSpecs = append(f.startSpecs, cloneLaunchSpec(spec))
	f.running = true
	f.instanceID = f.nextID
	f.currentSpec = cloneLaunchSpec(spec)
	var invCopy *ServingInventory
	if f.inv != nil {
		cp := *f.inv
		if f.nextInvID != "" {
			cp.InstanceID = f.nextInvID
		}
		f.inv = &cp
		cp2 := cp
		invCopy = &cp2
	}
	return SupervisorStatus{Running: true, InstanceID: f.instanceID, LaunchSpec: cloneLaunchSpec(spec), Inventory: invCopy}, nil
}

func TestLlamaSupervisedRecycleBackend_FreshInstanceRollbackAndDrainAbort(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	gguf := filepath.Join(tmp, "cand.gguf")
	require.NoError(t, os.WriteFile(gguf, []byte("gguf"), 0o600))
	manSHA := strings.Repeat("5", 64)

	inv := &ServingInventory{
		BackendKind: "llama-server", InstanceID: "sup-1", Endpoint: "http://127.0.0.1:19999",
		ExecutableBuild: "b13146", BaseModel: "Qwen4-35B-A3B", BaseDigestSHA256: strings.Repeat("a", 64),
	}
	baseLaunch := LaunchSpec{
		BaseModel: "Qwen4-35B-A3B", BaseGGUFPath: "/models/base.gguf",
		BaseDigestSHA256: strings.Repeat("a", 64), ExecutableBuild: "b13146",
		ExtraArgs: []string{"--ctx-size", "4096"},
	}
	sup := &fakeSupervisor{
		running:     true,
		instanceID:  "pid-1",
		nextID:      "pid-1", // stale ID should be rejected
		nextInvID:   "sup-1",
		inv:         inv,
		currentSpec: baseLaunch,
	}
	backend, err := NewLlamaSupervisedRecycleBackend(sup, "", 5*time.Second)
	require.NoError(t, err)

	st, err := backend.Inspect(ctx)
	require.NoError(t, err)
	assert.False(t, st.Capabilities.ConcurrentResidency)
	assert.True(t, st.Capabilities.GlobalScaleSwitch)

	binding, err := backend.Prepare(ctx, DeploymentSpec{DeploymentID: "dep-r1", ArtifactSHA256: manSHA, GGUFPath: gguf})
	require.NoError(t, err)

	// Stale instance ID after restart fails closed and taints Observe so LifecycleManager cannot override it.
	err = backend.Activate(ctx, binding)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "fresh instance ID")
	obsStale, err := backend.Observe(ctx)
	require.NoError(t, err)
	assert.True(t, obsStale.Ambiguous, "rejected stale-ID restart must mark Observe ambiguous")

	// Fresh process ID with stale inventory instance_id must also fail closed.
	sup.nextID = "pid-2"
	sup.nextInvID = "sup-1"
	err = backend.Activate(ctx, binding)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "fresh instance_id")
	obsStaleInv, err := backend.Observe(ctx)
	require.NoError(t, err)
	assert.True(t, obsStaleInv.Ambiguous, "rejected stale-inventory restart must mark Observe ambiguous")

	// Fresh process ID AND fresh inventory instance_id succeed and reconcile cleanly.
	sup.nextID = "pid-3"
	sup.nextInvID = "sup-2"
	require.NoError(t, backend.Activate(ctx, binding))
	require.NoError(t, backend.Verify(ctx, binding))
	obsAfter, err := backend.Observe(ctx)
	require.NoError(t, err)
	assert.False(t, obsAfter.Ambiguous)
	assert.Equal(t, st.ServerIdentity, obsAfter.ServerIdentity, "logical server identity remains stable across legitimate recycle")

	// Unexpected external instance_id drift must report Ambiguous.
	sup.mu.Lock()
	sup.inv.InstanceID = "sup-999"
	sup.mu.Unlock()
	obsDrift, err := backend.Observe(ctx)
	require.NoError(t, err)
	assert.True(t, obsDrift.Ambiguous)
	sup.mu.Lock()
	sup.inv.InstanceID = "sup-2"
	sup.mu.Unlock()

	// Rollback under LifecycleManager must replay exact prior base LaunchSpec and abort on drain timeout BEFORE Stop.
	dataDir := t.TempDir()
	router, closeSrv := newTestRouter(t)
	defer closeSrv()
	manifestPath, fixtureSHA, target, trust := loadValidV2ParityFixture(t)
	sup2 := &fakeSupervisor{
		running:     true,
		instanceID:  "pid-10",
		nextID:      "pid-11",
		nextInvID:   "sup-11",
		inv:         &ServingInventory{BackendKind: target.Backend, InstanceID: "sup-10", Endpoint: "http://127.0.0.1:19999", ExecutableBuild: target.RuntimeBuild, BaseModel: "Qwen4-35B-A3B", BaseDigestSHA256: target.ServingBaseGGUFSHA256},
		currentSpec: LaunchSpec{BaseModel: "Qwen4-35B-A3B", BaseGGUFPath: "/models/base.gguf", BaseDigestSHA256: target.ServingBaseGGUFSHA256, ExecutableBuild: target.RuntimeBuild, ExtraArgs: []string{"--ctx-size", "8192"}},
	}
	b2, err := NewLlamaSupervisedRecycleBackend(sup2, "", 5*time.Second)
	require.NoError(t, err)
	mgr, reg, _ := newTestLifecycle(t, dataDir, b2, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	// Promote fixture candidate (gen 1 -> 2).
	op, err := mgr.StartPromote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     fixtureSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	done, err := mgr.WaitOperation(ctx, op.OperationID)
	require.NoError(t, err)
	require.Equal(t, OpStateCommitted, done.State, "error=%s", done.ErrorText)

	// Drain timeout during rollback must abort BEFORE calling supervisor.Stop.
	lease, err := router.AcquirePrimaryLease(ctx, "")
	require.NoError(t, err)
	stopsBefore := sup2.stopCalls
	rbOp, err := mgr.StartRollback(ctx, RollbackRequest{ExpectedGeneration: 2})
	require.NoError(t, err)
	rbDone, err := mgr.WaitOperation(ctx, rbOp.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateAborted, rbDone.State)
	assert.Contains(t, rbDone.ErrorText, ErrDrainTimeout.Error())
	assert.Equal(t, stopsBefore, sup2.stopCalls)
	lease.Release()

	// After lease drains, rollback succeeds with fresh instance ID and replays exact prior LaunchSpec.
	sup2.nextID = "pid-12"
	sup2.nextInvID = "sup-12"
	rbOp2, err := mgr.StartRollback(ctx, RollbackRequest{ExpectedGeneration: 2})
	require.NoError(t, err)
	rbDone2, err := mgr.WaitOperation(ctx, rbOp2.OperationID)
	require.NoError(t, err)
	require.Equal(t, OpStateCommitted, rbDone2.State, "error=%s", rbDone2.ErrorText)
	replayed := sup2.startSpecs[len(sup2.startSpecs)-1]
	assert.Empty(t, replayed.AdapterGGUFPath)
	assert.Empty(t, replayed.ManifestSHA256)
	assert.Equal(t, []string{"--ctx-size", "8192"}, replayed.ExtraArgs)
}
