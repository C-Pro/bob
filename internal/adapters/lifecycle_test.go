package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/llm"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type fakeAdapterBackend struct {
	mu                   sync.Mutex
	state                ServerState
	obs                  ObservedState
	prepared             map[string]BackendBinding
	activateErr          error
	activateApplyFirst   bool
	verifyErr            error
	verifyFailDepID      string
	inspectErr           error
	observeErr           error
	activateCalls        []string
	retireCalls          []string
	failOnSecondActivate bool
}

func newFakeBackend(serverID string, concurrent bool) *fakeAdapterBackend {
	return &fakeAdapterBackend{
		state: ServerState{
			BackendKind:    "llama-server-gguf",
			ServerIdentity: serverID,
			BaseModel:      "Qwen4-35B-A3B",
			Capabilities: ServerCapabilities{
				ArtifactFormat:      "gguf",
				DynamicLoad:         true,
				ConcurrentResidency: concurrent,
				ServerIdentity:      serverID,
			},
			Healthy: true,
		},
		obs: ObservedState{
			ServerIdentity:     serverID,
			BaseModel:          "Qwen4-35B-A3B",
			ActiveIsBase:       true,
			ActiveRequestModel: "Qwen4-35B-A3B",
			Healthy:            true,
		},
		prepared: make(map[string]BackendBinding),
	}
}

func (f *fakeAdapterBackend) Inspect(ctx context.Context) (ServerState, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.inspectErr != nil {
		return ServerState{}, f.inspectErr
	}
	return f.state, nil
}

func (f *fakeAdapterBackend) Prepare(ctx context.Context, spec DeploymentSpec) (BackendBinding, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	b := BackendBinding{
		DeploymentID:   spec.DeploymentID,
		ArtifactSHA256: spec.ArtifactSHA256,
		IsBase:         spec.IsBase,
		BackendKind:    f.state.BackendKind,
		ServerIdentity: f.state.ServerIdentity,
		PhysicalSlot:   spec.PhysicalSlot,
		RequestModel:   spec.RequestModel,
		BaseModel:      spec.BaseModel,
		AdapterID:      spec.AdapterID,
	}
	f.prepared[spec.DeploymentID] = b
	return b, nil
}

func (f *fakeAdapterBackend) Verify(ctx context.Context, binding BackendBinding) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.verifyErr != nil {
		return f.verifyErr
	}
	if f.verifyFailDepID != "" && binding.DeploymentID == f.verifyFailDepID {
		return errors.New("synthetic smoke probe failed")
	}
	return nil
}

func (f *fakeAdapterBackend) Activate(ctx context.Context, binding BackendBinding) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.activateCalls = append(f.activateCalls, binding.DeploymentID)
	apply := func() {
		f.obs = ObservedState{
			ServerIdentity:     f.state.ServerIdentity,
			BaseModel:          binding.BaseModel,
			ActiveDeploymentID: binding.DeploymentID,
			ActiveArtifactSHA:  binding.ArtifactSHA256,
			ActiveIsBase:       binding.IsBase,
			ActiveRequestModel: binding.RequestModel,
			Healthy:            true,
		}
	}
	if f.activateErr != nil {
		if f.activateApplyFirst {
			apply()
		}
		err := f.activateErr
		if !f.failOnSecondActivate {
			f.activateErr = nil
			f.activateApplyFirst = false
		}
		return err
	}
	apply()
	return nil
}

func (f *fakeAdapterBackend) Observe(ctx context.Context) (ObservedState, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.observeErr != nil {
		return ObservedState{}, f.observeErr
	}
	return f.obs, nil
}

func (f *fakeAdapterBackend) Retire(ctx context.Context, binding BackendBinding) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.retireCalls = append(f.retireCalls, binding.DeploymentID)
	return nil
}

func loadValidV2ParityFixture(t *testing.T) (manifestPath, manifestSHA string, target ServingTarget, trust PromotionTrustPolicy) {
	t.Helper()
	fixturesDir := parityFixturesDir(t)
	raw, err := os.ReadFile(filepath.Join(fixturesDir, "cases.json"))
	require.NoError(t, err)
	var doc parityCasesDoc
	require.NoError(t, json.Unmarshal(raw, &doc))
	var tc parityCase
	found := false
	for _, c := range doc.Cases {
		if c.Name == "valid_v2_continual_pass" {
			tc = c
			found = true
			break
		}
	}
	require.True(t, found)
	srcDir := filepath.Dir(filepath.Join(fixturesDir, filepath.FromSlash(tc.ManifestPath)))
	dstDir := filepath.Join(t.TempDir(), "bundle")
	copyDir(t, srcDir, dstDir)
	manifestPath = filepath.Join(dstDir, filepath.Base(tc.ManifestPath))
	vRes, err := VerifyBundle(manifestPath, VerifyOptions{})
	require.NoError(t, err)
	manifestSHA = vRes.ManifestSHA256
	target = tc.Target
	trust = newTrustPolicyForTest(doc.TestV2PolicyDigest)
	return manifestPath, manifestSHA, target, trust
}

func newTestRouter(t *testing.T) (*llm.Router, func()) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{{Message: openai.ChatCompletionMessage{Role: "assistant", Content: "ok"}}},
		})
	}))
	cli := llm.NewClient(&config.Config{OpenAIAPIKey: "k", OpenAIBaseURL: srv.URL + "/v1", OpenAIModel: "Qwen4-35B-A3B"}, srv.Client())
	router, err := llm.NewRouter(&config.Config{OpenAIModel: "Qwen4-35B-A3B", RouterMode: config.RouterModeOff}, cli, nil)
	require.NoError(t, err)
	return router, srv.Close
}

func newTestLifecycle(t *testing.T, dataDir string, backend AdapterBackend, router *llm.Router, target ServingTarget, trust PromotionTrustPolicy) (*LifecycleManager, *Registry, *StagingStore) {
	t.Helper()
	ctx := context.Background()
	reg, err := OpenRegistry(ctx, dataDir)
	require.NoError(t, err)
	stg, err := NewStagingStore(dataDir)
	require.NoError(t, err)
	mgr, err := NewLifecycleManager(LifecycleConfig{
		DataDir:          dataDir,
		Backend:          backend,
		Registry:         reg,
		Staging:          stg,
		Router:           router,
		DrainTimeout:     100 * time.Millisecond,
		OperationTimeout: 5 * time.Second,
		ServingTarget:    target,
	})
	require.NoError(t, err)
	mgr.trustPolicy = trust
	mgr.trustOverride = true
	return mgr, reg, stg
}

func TestLifecycleManager_PromoteRollbackAndLocking(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	backend := newFakeBackend("srv-1", true)
	backend.state.BackendKind = target.Backend
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()

	// Second writer on same dataDir must fail OS flock.
	_, err := NewLifecycleManager(LifecycleConfig{DataDir: dataDir, Backend: backend, Registry: reg, Staging: mgr.cfg.Staging})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "holds lock")

	require.NoError(t, mgr.ReconcileStartup(ctx))
	st, err := mgr.Status(ctx)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), st.Generation)
	assert.True(t, st.ActiveIsBase)

	// Wrong expected generation must fail CAS.
	_, err = mgr.StartPromote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 99,
	})
	require.ErrorIs(t, err, ErrGenerationMismatch)

	// Promote candidate.
	op, err := mgr.StartPromote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	finalOp, err := mgr.WaitOperation(ctx, op.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, finalOp.State)

	st, err = mgr.Status(ctx)
	require.NoError(t, err)
	assert.Equal(t, uint64(2), st.Generation)
	assert.False(t, st.ActiveIsBase)
	assert.Equal(t, manifestSHA, st.ActiveArtifactSHA256)
	assert.Equal(t, "base:srv-1", st.PrevVerifiedDeployment)
	assert.Equal(t, st.ActiveDeploymentID, router.CurrentPrimaryBinding().DeploymentID)

	// Rollback to explicit bare base deployment.
	rbOp, err := mgr.StartRollback(ctx, RollbackRequest{ExpectedGeneration: 2})
	require.NoError(t, err)
	finalRB, err := mgr.WaitOperation(ctx, rbOp.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, finalRB.State)

	st, err = mgr.Status(ctx)
	require.NoError(t, err)
	assert.Equal(t, uint64(3), st.Generation)
	assert.True(t, st.ActiveIsBase)
	assert.Equal(t, "base:srv-1", st.ActiveDeploymentID)

	hist, err := mgr.History(ctx, 20)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, len(hist.Operations), 2)
	assert.GreaterOrEqual(t, len(hist.AuditLog), 4)
}

func TestLifecycleManager_DrainTimeoutAndQuarantine(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	backend := newFakeBackend("srv-drain", false)
	backend.state.BackendKind = target.Backend
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	// Hold an active lease on base deployment so non-concurrent drain times out cleanly.
	lease, err := router.AcquirePrimaryLease(ctx, "")
	require.NoError(t, err)
	op, err := mgr.StartPromote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	done, err := mgr.WaitOperation(ctx, op.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateAborted, done.State)
	assert.Contains(t, done.ErrorText, ErrDrainTimeout.Error())
	lease.Release()

	// Next promotion fails Activate -> compensates to base and quarantines failed candidate.
	backend.activateErr = errors.New("boom before apply")
	op2, err := mgr.StartPromote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	done2, err := mgr.WaitOperation(ctx, op2.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateAborted, done2.State)
	dep, err := reg.GetDeployment(ctx, op2.NewDeploymentID)
	require.NoError(t, err)
	assert.True(t, dep.Quarantined)
	rs, err := reg.GetRoutingState(ctx, DefaultTargetName)
	require.NoError(t, err)
	assert.Equal(t, "base:srv-drain", rs.ActiveDeploymentID)
	assert.Empty(t, rs.PrevVerifiedDeployment, "quarantined candidate must never become prev_verified_deployment_id")
}

func TestLifecycleManager_CrashInjectionAndStartupReconciliation(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)

	cases := []struct {
		name           string
		crashStage     string
		applyOnTimeout bool
		expectOpState  string
		expectGen      uint64
		expectIsBase   bool
		expectDegraded bool
	}{
		{"crash after requested", OpStateRequested, false, OpStateAborted, 1, true, false},
		{"crash after verified", OpStateVerified, false, OpStateAborted, 1, true, false},
		{"crash after prepared", OpStatePrepared, false, OpStateAborted, 1, true, false},
		{"crash activating before apply", "activating_before_apply", false, OpStateAborted, 1, true, false},
		{"crash activating after apply rolls forward", "activating_after_apply", false, OpStateCommitted, 2, false, false},
		{"timeout after backend already applied rolls forward", OpStateCommitted, true, OpStateCommitted, 2, false, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dataDir := t.TempDir()
			backend := newFakeBackend("srv-crash", true)
			backend.state.BackendKind = target.Backend
			if tc.applyOnTimeout {
				backend.activateErr = context.DeadlineExceeded
				backend.activateApplyFirst = true
			}
			router, closeSrv := newTestRouter(t)
			defer closeSrv()

			mgr1, reg1, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
			require.NoError(t, mgr1.ReconcileStartup(ctx))
			if !tc.applyOnTimeout {
				mgr1.crashHook = func(stage string) error {
					if stage == tc.crashStage {
						return errors.New("simulated process death")
					}
					return nil
				}
			}

			op, err := mgr1.StartPromote(ctx, PromoteRequest{
				ManifestPath:       manifestPath,
				ManifestSHA256:     manifestSHA,
				ExpectedGeneration: 1,
			})
			require.NoError(t, err)
			_, _ = mgr1.WaitOperation(ctx, op.OperationID)
			require.NoError(t, mgr1.Close())
			require.NoError(t, reg1.Close())

			// Simulate fresh daemon restart reconciling persisted registry vs observed backend.
			router2, closeSrv2 := newTestRouter(t)
			defer closeSrv2()
			mgr2, reg2, _ := newTestLifecycle(t, dataDir, backend, router2, target, trust)
			defer func() { _ = reg2.Close() }()
			defer func() { _ = mgr2.Close() }()

			recErr := mgr2.ReconcileStartup(ctx)
			if tc.expectDegraded {
				require.Error(t, recErr)
			} else {
				require.NoError(t, recErr)
			}

			gotOp, err := reg2.GetOperation(ctx, op.OperationID)
			require.NoError(t, err)
			assert.Equal(t, tc.expectOpState, gotOp.State)

			st, err := mgr2.Status(ctx)
			require.NoError(t, err)
			assert.Equal(t, tc.expectGen, st.Generation)
			assert.Equal(t, tc.expectIsBase, st.ActiveIsBase)
			assert.Equal(t, tc.expectDegraded, st.Degraded)
		})
	}

	t.Run("server restarted onto bare base while adapter active fails closed degraded", func(t *testing.T) {
		dataDir := t.TempDir()
		backend := newFakeBackend("srv-drift", true)
		backend.state.BackendKind = target.Backend
		router, closeSrv := newTestRouter(t)
		defer closeSrv()

		mgr1, reg1, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
		require.NoError(t, mgr1.ReconcileStartup(ctx))
		op, err := mgr1.StartPromote(ctx, PromoteRequest{
			ManifestPath:       manifestPath,
			ManifestSHA256:     manifestSHA,
			ExpectedGeneration: 1,
		})
		require.NoError(t, err)
		_, err = mgr1.WaitOperation(ctx, op.OperationID)
		require.NoError(t, err)
		require.NoError(t, mgr1.Close())
		require.NoError(t, reg1.Close())

		// Simulate out-of-band server restart onto bare base.
		backend.obs = ObservedState{
			ServerIdentity:     "srv-drift",
			BaseModel:          "Qwen4-35B-A3B",
			ActiveIsBase:       true,
			ActiveRequestModel: "Qwen4-35B-A3B",
			Healthy:            true,
		}

		router2, closeSrv2 := newTestRouter(t)
		defer closeSrv2()
		mgr2, reg2, _ := newTestLifecycle(t, dataDir, backend, router2, target, trust)
		defer func() { _ = reg2.Close() }()
		defer func() { _ = mgr2.Close() }()

		err = mgr2.ReconcileStartup(ctx)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "degraded")
		_, err = router2.AcquirePrimaryLease(ctx, "")
		require.ErrorIs(t, err, llm.ErrPrimaryDegraded)
	})
}

func TestLifecycleManager_GarbageCollectProtectsPinned(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	backend := newFakeBackend("srv-gc", true)
	backend.state.BackendKind = target.Backend
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, stg := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	op, err := mgr.StartPromote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	_, err = mgr.WaitOperation(ctx, op.OperationID)
	require.NoError(t, err)

	// Add an unreferenced fake staged directory.
	orphanDir := filepath.Join(stg.Root(), "0000000000000000000000000000000000000000000000000000000000000000")
	require.NoError(t, os.MkdirAll(orphanDir, 0o700))

	removed, err := mgr.GarbageCollect(ctx)
	require.NoError(t, err)
	assert.Contains(t, removed, "0000000000000000000000000000000000000000000000000000000000000000")
	assert.DirExists(t, filepath.Join(stg.Root(), manifestSHA))
}

func TestLifecycleManager_RemediatedInvariants(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)

	t.Run("genuine operation timeout expiring mid-activate still compensates cleanly", func(t *testing.T) {
		dataDir := t.TempDir()
		backend := &timeoutOnActivateBackend{fakeAdapterBackend: newFakeBackend("srv-to", true)}
		backend.state.BackendKind = target.Backend
		router, closeSrv := newTestRouter(t)
		defer closeSrv()

		mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
		mgr.cfg.OperationTimeout = 50 * time.Millisecond
		defer func() { _ = reg.Close() }()
		defer func() { _ = mgr.Close() }()
		require.NoError(t, mgr.ReconcileStartup(ctx))

		op, err := mgr.StartPromote(ctx, PromoteRequest{
			ManifestPath:       manifestPath,
			ManifestSHA256:     manifestSHA,
			ExpectedGeneration: 1,
		})
		require.NoError(t, err)
		done, err := mgr.WaitOperation(ctx, op.OperationID)
		require.NoError(t, err)
		assert.Equal(t, OpStateAborted, done.State)
		assert.False(t, router.IsPrimaryDegraded())
	})

	t.Run("rollback rejects tampered staged artifact bytes", func(t *testing.T) {
		dataDir := t.TempDir()
		backend := newFakeBackend("srv-rb-tamper", true)
		backend.state.BackendKind = target.Backend
		router, closeSrv := newTestRouter(t)
		defer closeSrv()

		mgr, reg, stg := newTestLifecycle(t, dataDir, backend, router, target, trust)
		defer func() { _ = reg.Close() }()
		defer func() { _ = mgr.Close() }()
		require.NoError(t, mgr.ReconcileStartup(ctx))

		op1, err := mgr.StartPromote(ctx, PromoteRequest{ManifestPath: manifestPath, ManifestSHA256: manifestSHA, ExpectedGeneration: 1})
		require.NoError(t, err)
		_, err = mgr.WaitOperation(ctx, op1.OperationID)
		require.NoError(t, err)

		// Rollback to base so adapter is now prev_verified_deployment_id.
		rb1, err := mgr.StartRollback(ctx, RollbackRequest{ExpectedGeneration: 2})
		require.NoError(t, err)
		_, err = mgr.WaitOperation(ctx, rb1.OperationID)
		require.NoError(t, err)

		// Tamper with staged GGUF bytes.
		ggufPath := filepath.Join(stg.Root(), manifestSHA, "gguf", "adapter.gguf")
		require.NoError(t, os.WriteFile(ggufPath, []byte("corrupted"), 0o600))

		_, err = mgr.StartRollback(ctx, RollbackRequest{ExpectedGeneration: 3})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "re-verification failed")
	})

	t.Run("startup reconciliation does not restore prev_verified_deployment_id absent from observed slots", func(t *testing.T) {
		dataDir := t.TempDir()
		backend := newFakeBackend("srv-slot-check", true)
		backend.state.BackendKind = target.Backend
		router, closeSrv := newTestRouter(t)
		defer closeSrv()

		mgr1, reg1, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
		require.NoError(t, mgr1.ReconcileStartup(ctx))
		op, err := mgr1.StartPromote(ctx, PromoteRequest{ManifestPath: manifestPath, ManifestSHA256: manifestSHA, ExpectedGeneration: 1})
		require.NoError(t, err)
		_, err = mgr1.WaitOperation(ctx, op.OperationID)
		require.NoError(t, err)
		require.NoError(t, mgr1.Close())
		require.NoError(t, reg1.Close())

		// Restart with obs.Slots empty (so bare base prev deployment is NOT proven resident).
		router2, closeSrv2 := newTestRouter(t)
		defer closeSrv2()
		mgr2, reg2, _ := newTestLifecycle(t, dataDir, backend, router2, target, trust)
		defer func() { _ = reg2.Close() }()
		defer func() { _ = mgr2.Close() }()
		require.NoError(t, mgr2.ReconcileStartup(ctx))

		_, err = router2.AcquirePrimaryLease(ctx, "base:srv-slot-check")
		require.ErrorIs(t, err, llm.ErrDeploymentUnavailable)
	})

	t.Run("global scale switch drains even when ConcurrentResidency is true", func(t *testing.T) {
		dataDir := t.TempDir()
		backend := newFakeBackend("srv-gss", true)
		backend.state.BackendKind = target.Backend
		backend.state.Capabilities.GlobalScaleSwitch = true
		router, closeSrv := newTestRouter(t)
		defer closeSrv()

		mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
		defer func() { _ = reg.Close() }()
		defer func() { _ = mgr.Close() }()
		require.NoError(t, mgr.ReconcileStartup(ctx))

		lease, err := router.AcquirePrimaryLease(ctx, "")
		require.NoError(t, err)
		op, err := mgr.StartPromote(ctx, PromoteRequest{
			ManifestPath:       manifestPath,
			ManifestSHA256:     manifestSHA,
			ExpectedGeneration: 1,
		})
		require.NoError(t, err)
		done, err := mgr.WaitOperation(ctx, op.OperationID)
		require.NoError(t, err)
		assert.Equal(t, OpStateAborted, done.State)
		assert.Contains(t, done.ErrorText, ErrDrainTimeout.Error())
		lease.Release()
	})
}

type timeoutOnActivateBackend struct {
	*fakeAdapterBackend
	timedOutOnce bool
}

func (b *timeoutOnActivateBackend) Activate(ctx context.Context, binding BackendBinding) error {
	b.mu.Lock()
	if !b.timedOutOnce {
		b.timedOutOnce = true
		b.mu.Unlock()
		<-ctx.Done()
		return ctx.Err()
	}
	b.mu.Unlock()
	return b.fakeAdapterBackend.Activate(ctx, binding)
}
