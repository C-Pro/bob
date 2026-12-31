package adapters

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIPCServer_PromoteRollbackHistoryAndSecurity(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	sockDir := filepath.Join(t.TempDir(), "rt")
	require.NoError(t, os.MkdirAll(sockDir, 0o700))
	sockPath := filepath.Join(sockDir, "adapters.sock")

	backend := newFakeBackend("srv-ipc", true)
	backend.state.BackendKind = target.Backend
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	srv, err := NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	require.NoError(t, srv.Start())
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv.Stop(stopCtx)
	}()

	// Verify socket permissions are strictly 0600.
	info, err := os.Lstat(sockPath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())

	// Poison proxy env vars; IPCClient must ignore them.
	t.Setenv("HTTP_PROXY", "http://127.0.0.1:1")
	t.Setenv("http_proxy", "http://127.0.0.1:1")

	cli, err := NewIPCClient(sockPath)
	require.NoError(t, err)

	st, err := cli.Status(ctx)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), st.Generation)
	assert.True(t, st.ActiveIsBase)

	// Reject wrong HTTP method.
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://bob.local/v1/adapters/promote", nil)
	require.NoError(t, err)
	resp, err := cli.httpClient.Do(req)
	require.NoError(t, err)
	_ = resp.Body.Close()
	assert.Equal(t, http.StatusMethodNotAllowed, resp.StatusCode)

	// Reject unknown JSON field.
	badReq, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://bob.local/v1/adapters/promote", bytes.NewBufferString(`{"manifest_sha256":"x","expected_generation":1,"extra":true}`))
	require.NoError(t, err)
	badResp, err := cli.httpClient.Do(badReq)
	require.NoError(t, err)
	_ = badResp.Body.Close()
	assert.Equal(t, http.StatusBadRequest, badResp.StatusCode)

	// Reject oversized body (>64 KiB).
	huge := append([]byte(`{"manifest_sha256":"`), bytes.Repeat([]byte("a"), maxIPCRequestBytes+1024)...)
	huge = append(huge, []byte(`"}`)...)
	bigReq, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://bob.local/v1/adapters/promote", bytes.NewReader(huge))
	require.NoError(t, err)
	bigResp, err := cli.httpClient.Do(bigReq)
	require.NoError(t, err)
	_ = bigResp.Body.Close()
	assert.Equal(t, http.StatusBadRequest, bigResp.StatusCode)

	// Promote and simulate immediate client context cancellation after acceptance.
	op, err := cli.Promote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)
	assert.Equal(t, OpStateRequested, op.State)

	// Client disconnect / canceled poll must NOT cancel daemon-owned promotion.
	canceledCtx, cancel := context.WithCancel(ctx)
	cancel()
	_, _ = cli.GetOperation(canceledCtx, op.OperationID)

	finalOp, err := cli.WaitOperation(ctx, op.OperationID, 20*time.Millisecond)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, finalOp.State)

	// Rollback via IPC.
	rbOp, err := cli.Rollback(ctx, RollbackRequest{ExpectedGeneration: 2})
	require.NoError(t, err)
	finalRB, err := cli.WaitOperation(ctx, rbOp.OperationID, 20*time.Millisecond)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, finalRB.State)

	hist, err := cli.History(ctx, 10)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, len(hist.Operations), 2)
}

func TestIPCServer_GetOperationMasksTerminalStateUntilFinalized(t *testing.T) {
	ctx := context.Background()
	manifestPath, manifestSHA, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	sockDir := filepath.Join(t.TempDir(), "rt")
	require.NoError(t, os.MkdirAll(sockDir, 0o700))
	sockPath := filepath.Join(sockDir, "adapters.sock")

	backend := newFakeBackend("srv-mask", true)
	backend.state.BackendKind = target.Backend
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	entered := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once
	mgr.crashHook = func(stage string) error {
		if stage == "committed_before_publish" {
			once.Do(func() {
				close(entered)
				<-release
			})
		}
		return nil
	}

	srv, err := NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	require.NoError(t, srv.Start())
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Stop(stopCtx)
	}()

	cli, err := NewIPCClient(sockPath)
	require.NoError(t, err)

	op, err := cli.Promote(ctx, PromoteRequest{
		ManifestPath:       manifestPath,
		ManifestSHA256:     manifestSHA,
		ExpectedGeneration: 1,
	})
	require.NoError(t, err)

	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for committed_before_publish hook")
	}

	// SQLite already records committed, but IPC GetOperation must mask it until finalization finishes.
	dbOp, err := reg.GetOperation(ctx, op.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, dbOp.State)

	ipcOp, err := cli.GetOperation(ctx, op.OperationID)
	require.NoError(t, err)
	assert.Equal(t, OpStateActivating, ipcOp.State)

	close(release)

	finalOp, err := cli.WaitOperation(ctx, op.OperationID, 10*time.Millisecond)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, finalOp.State)

	// Immediate follow-up rollback must never hit 409 ErrOperationInProgress.
	rbOp, err := cli.Rollback(ctx, RollbackRequest{ExpectedGeneration: 2})
	require.NoError(t, err)
	finalRB, err := cli.WaitOperation(ctx, rbOp.OperationID, 10*time.Millisecond)
	require.NoError(t, err)
	assert.Equal(t, OpStateCommitted, finalRB.State)
}

func TestIPCServer_RejectsMismatchedPeerUID(t *testing.T) {
	ctx := context.Background()
	_, _, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	sockDir := filepath.Join(t.TempDir(), "rt")
	require.NoError(t, os.MkdirAll(sockDir, 0o700))
	sockPath := filepath.Join(sockDir, "adapters.sock")

	backend := newFakeBackend("srv-uid", true)
	backend.state.BackendKind = target.Backend
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	srv, err := NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	srv.peerCheck = func(uid uint32) error {
		return errors.New("unauthorized peer UID")
	}
	require.NoError(t, srv.Start())
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv.Stop(stopCtx)
	}()

	cli, err := NewIPCClient(sockPath)
	require.NoError(t, err)
	_, err = cli.Status(ctx)
	require.Error(t, err)
}

func TestIPCServer_LiveSocketCollisionSymlinkAncestorAndSanitization(t *testing.T) {
	ctx := context.Background()
	_, _, target, trust := loadValidV2ParityFixture(t)
	dataDir := t.TempDir()
	sockDir := filepath.Join(t.TempDir(), "rt")
	require.NoError(t, os.MkdirAll(sockDir, 0o700))
	sockPath := filepath.Join(sockDir, "adapters.sock")

	backend := newFakeBackend("srv-sec", true)
	backend.state.BackendKind = target.Backend
	backend.state.Endpoint = "http://secret:pass@127.0.0.1:9999"
	router, closeSrv := newTestRouter(t)
	defer closeSrv()

	mgr, reg, _ := newTestLifecycle(t, dataDir, backend, router, target, trust)
	defer func() { _ = reg.Close() }()
	defer func() { _ = mgr.Close() }()
	require.NoError(t, mgr.ReconcileStartup(ctx))

	srv1, err := NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	require.NoError(t, srv1.Start())
	defer func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv1.Stop(stopCtx)
	}()

	// Second daemon must NOT unlink/hijack a live socket.
	srv2, err := NewIPCServer(sockPath, mgr)
	require.NoError(t, err)
	err = srv2.Start()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "already in use")

	// Symlinked ancestor directory must be rejected.
	linkDir := filepath.Join(t.TempDir(), "link")
	require.NoError(t, os.Symlink(sockDir, linkDir))
	srvLink, err := NewIPCServer(filepath.Join(linkDir, "adapters.sock"), mgr)
	require.NoError(t, err)
	err = srvLink.Start()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "symlink")

	// Status DTO must not expose raw endpoint URL or credentials.
	cli, err := NewIPCClient(sockPath)
	require.NoError(t, err)
	resp, err := cli.httpClient.Get("http://bob.local/v1/adapters/status")
	require.NoError(t, err)
	defer func() { _ = resp.Body.Close() }()
	var rawBuf bytes.Buffer
	_, _ = rawBuf.ReadFrom(resp.Body)
	assert.NotContains(t, rawBuf.String(), "secret:pass")
	assert.NotContains(t, rawBuf.String(), "127.0.0.1:9999")

	// Error sanitizer must redact host paths and URL credentials.
	sanitized := sanitizeText("failed opening /home/alice/secret.key via http://user:tok@127.0.0.1:8080/admin")
	assert.NotContains(t, sanitized, "/home/alice/secret.key")
	assert.NotContains(t, sanitized, "user:tok")
	assert.Contains(t, sanitized, "[PATH]")
	assert.Contains(t, sanitized, "[REDACTED]@")
}
