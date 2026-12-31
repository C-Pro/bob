package adapters

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

const (
	maxIPCRequestBytes  = 64 * 1024
	maxIPCResponseBytes = 2 * 1024 * 1024
	ipcReadTimeout      = 10 * time.Second
	ipcWriteTimeout     = 15 * time.Second
	ipcIdleTimeout      = 30 * time.Second
)

type ipcErrorResponse struct {
	Error string `json:"error"`
}

// peerCredListener wraps a UnixListener and rejects any connection whose SO_PEERCRED UID
// does not match expectedUID before HTTP parsing begins.
type peerCredListener struct {
	*net.UnixListener
	expectedUID uint32
	peerCheck   func(uid uint32) error
}

func (l *peerCredListener) Accept() (net.Conn, error) {
	for {
		conn, err := l.AcceptUnix()
		if err != nil {
			return nil, err
		}
		uid, credErr := readUnixPeerUID(conn)
		if credErr != nil {
			_ = conn.Close()
			continue
		}
		if l.peerCheck != nil {
			if err := l.peerCheck(uid); err != nil {
				_ = conn.Close()
				continue
			}
		} else if uid != l.expectedUID {
			_ = conn.Close()
			continue
		}
		return conn, nil
	}
}

func readUnixPeerUID(conn *net.UnixConn) (uint32, error) {
	raw, err := conn.SyscallConn()
	if err != nil {
		return 0, err
	}
	var (
		ucred  *unix.Ucred
		getErr error
	)
	if ctrlErr := raw.Control(func(fd uintptr) {
		ucred, getErr = unix.GetsockoptUcred(int(fd), unix.SOL_SOCKET, unix.SO_PEERCRED)
	}); ctrlErr != nil {
		return 0, ctrlErr
	}
	if getErr != nil {
		return 0, getErr
	}
	if ucred == nil {
		return 0, errors.New("missing SO_PEERCRED")
	}
	return ucred.Uid, nil
}

// IPCServer exposes owner-only HTTP-over-Unix-socket adapter management endpoints.
type IPCServer struct {
	socketPath  string
	manager     *LifecycleManager
	expectedUID uint32
	peerCheck   func(uid uint32) error

	mu       sync.Mutex
	listener *peerCredListener
	server   *http.Server
	done     chan struct{}
}

// NewIPCServer constructs an IPCServer backed by manager at socketPath.
func NewIPCServer(socketPath string, manager *LifecycleManager) (*IPCServer, error) {
	clean := filepath.Clean(strings.TrimSpace(socketPath))
	if clean == "" || !filepath.IsAbs(clean) {
		return nil, fmt.Errorf("adapter IPC socket path %q must be absolute", socketPath)
	}
	if manager == nil {
		return nil, errors.New("lifecycle manager is required")
	}
	return &IPCServer{
		socketPath:  clean,
		manager:     manager,
		expectedUID: uint32(os.Geteuid()),
	}, nil
}

// SocketPath returns the bound Unix socket path.
func (s *IPCServer) SocketPath() string {
	return s.socketPath
}

// Start secures the socket directory, rejects symlinked ancestors, refuses to remove live sockets,
// binds the Unix socket with mode 0600, and begins serving owner-only HTTP management requests.
func (s *IPCServer) Start() error {
	dir := filepath.Dir(s.socketPath)
	realDir, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return fmt.Errorf("adapter IPC socket directory check failed: %w", err)
	}
	if filepath.Clean(realDir) != filepath.Clean(dir) {
		return fmt.Errorf("refusing symlinked adapter IPC socket directory path")
	}
	if err := ensureSecureDir(dir); err != nil {
		return fmt.Errorf("adapter IPC socket directory check failed: %w", err)
	}
	if info, err := os.Lstat(s.socketPath); err == nil {
		if info.Mode()&os.ModeSocket == 0 {
			return fmt.Errorf("refusing to remove non-socket path")
		}
		var st unix.Stat_t
		if stErr := unix.Lstat(s.socketPath, &st); stErr != nil {
			return stErr
		}
		if int(st.Uid) != os.Geteuid() {
			return fmt.Errorf("refusing to remove socket owned by uid %d", st.Uid)
		}
		// Probe liveness before removing so a second daemon cannot hijack a live socket.
		if conn, dialErr := net.DialTimeout("unix", s.socketPath, 200*time.Millisecond); dialErr == nil {
			_ = conn.Close()
			return errors.New("adapter IPC socket is already in use by a live daemon")
		} else if !errors.Is(dialErr, syscall.ECONNREFUSED) {
			return fmt.Errorf("refusing to replace socket with uncertain liveness: %w", dialErr)
		}
		if rmErr := os.Remove(s.socketPath); rmErr != nil {
			return fmt.Errorf("failed to remove stale socket: %w", rmErr)
		}
	} else if !os.IsNotExist(err) {
		return err
	}

	rawLn, err := net.ListenUnix("unix", &net.UnixAddr{Name: s.socketPath, Net: "unix"})
	if err != nil {
		return fmt.Errorf("failed to bind adapter IPC socket: %w", err)
	}
	if err := os.Chmod(s.socketPath, 0o600); err != nil {
		_ = rawLn.Close()
		_ = os.Remove(s.socketPath)
		return fmt.Errorf("failed to chmod adapter IPC socket: %w", err)
	}

	ln := &peerCredListener{
		UnixListener: rawLn,
		expectedUID:  s.expectedUID,
		peerCheck:    s.peerCheck,
	}
	srv := &http.Server{
		Handler:           s.routes(),
		ReadTimeout:       ipcReadTimeout,
		ReadHeaderTimeout: ipcReadTimeout,
		WriteTimeout:      ipcWriteTimeout,
		IdleTimeout:       ipcIdleTimeout,
		MaxHeaderBytes:    8 * 1024,
	}
	done := make(chan struct{})

	s.mu.Lock()
	s.listener = ln
	s.server = srv
	s.done = done
	s.mu.Unlock()

	go func() {
		defer close(done)
		_ = srv.Serve(ln)
	}()
	return nil
}

// Stop gracefully shuts down the IPC server and removes the socket file.
func (s *IPCServer) Stop(ctx context.Context) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	srv := s.server
	done := s.done
	s.server = nil
	s.listener = nil
	s.done = nil
	s.mu.Unlock()

	var err error
	if srv != nil {
		err = srv.Shutdown(ctx)
	}
	if done != nil {
		select {
		case <-done:
		case <-ctx.Done():
			if err == nil {
				err = ctx.Err()
			}
		}
	}
	if info, statErr := os.Lstat(s.socketPath); statErr == nil && info.Mode()&os.ModeSocket != 0 {
		_ = os.Remove(s.socketPath)
	}
	return err
}

func (s *IPCServer) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/adapters/status", s.handleStatus)
	mux.HandleFunc("/v1/adapters/history", s.handleHistory)
	mux.HandleFunc("/v1/adapters/operations/", s.handleOperation)
	mux.HandleFunc("/v1/adapters/promote", s.handlePromote)
	mux.HandleFunc("/v1/adapters/rollback", s.handleRollback)
	return mux
}

func writeIPCJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeIPCError(w http.ResponseWriter, status int, msg string) {
	writeIPCJSON(w, status, ipcErrorResponse{Error: sanitizeMessage(msg)})
}

func sanitizeMessage(msg string) string {
	return sanitizeText(msg)
}

func decodeStrictJSONBody(w http.ResponseWriter, r *http.Request, dst any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxIPCRequestBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		return errors.New("request body is required")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("invalid JSON body: %w", err)
	}
	if tok, err := dec.Token(); err != io.EOF {
		return fmt.Errorf("unexpected trailing JSON token %v", tok)
	}
	return nil
}

func (s *IPCServer) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeIPCError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	st, err := s.manager.Status(r.Context())
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			writeIPCError(w, http.StatusNotFound, "routing target not initialized")
			return
		}
		writeIPCError(w, http.StatusInternalServerError, "failed to query adapter status")
		return
	}
	writeIPCJSON(w, http.StatusOK, st)
}

func (s *IPCServer) handleHistory(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeIPCError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	limit := 50
	if raw := strings.TrimSpace(r.URL.Query().Get("limit")); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n <= 0 || n > 500 {
			writeIPCError(w, http.StatusBadRequest, "invalid limit parameter")
			return
		}
		limit = n
	}
	hist, err := s.manager.History(r.Context(), limit)
	if err != nil {
		writeIPCError(w, http.StatusInternalServerError, "failed to query adapter history")
		return
	}
	writeIPCJSON(w, http.StatusOK, hist)
}

func (s *IPCServer) handleOperation(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeIPCError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	opID := strings.TrimPrefix(r.URL.Path, "/v1/adapters/operations/")
	if opID == "" || strings.Contains(opID, "/") {
		writeIPCError(w, http.StatusBadRequest, "invalid operation id")
		return
	}
	op, err := s.manager.GetOperation(r.Context(), opID)
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			writeIPCError(w, http.StatusNotFound, "operation not found")
			return
		}
		writeIPCError(w, http.StatusInternalServerError, "failed to query operation")
		return
	}
	writeIPCJSON(w, http.StatusOK, op)
}

func (s *IPCServer) handlePromote(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeIPCError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req PromoteRequest
	if err := decodeStrictJSONBody(w, r, &req); err != nil {
		writeIPCError(w, http.StatusBadRequest, err.Error())
		return
	}
	op, err := s.manager.StartPromote(r.Context(), req)
	if err != nil {
		status := http.StatusBadRequest
		if errors.Is(err, ErrGenerationMismatch) || errors.Is(err, ErrOperationInProgress) {
			status = http.StatusConflict
		}
		writeIPCError(w, status, err.Error())
		return
	}
	writeIPCJSON(w, http.StatusAccepted, op)
}

func (s *IPCServer) handleRollback(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeIPCError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req RollbackRequest
	if err := decodeStrictJSONBody(w, r, &req); err != nil {
		writeIPCError(w, http.StatusBadRequest, err.Error())
		return
	}
	op, err := s.manager.StartRollback(r.Context(), req)
	if err != nil {
		status := http.StatusBadRequest
		if errors.Is(err, ErrGenerationMismatch) || errors.Is(err, ErrOperationInProgress) {
			status = http.StatusConflict
		}
		writeIPCError(w, status, err.Error())
		return
	}
	writeIPCJSON(w, http.StatusAccepted, op)
}

// IPCClient connects directly to an owner-only Bob Unix socket with proxies disabled.
type IPCClient struct {
	socketPath string
	httpClient *http.Client
}

// NewIPCClient creates a direct Unix-socket IPC client with proxy env vars disabled.
func NewIPCClient(socketPath string) (*IPCClient, error) {
	clean := filepath.Clean(strings.TrimSpace(socketPath))
	if clean == "" || !filepath.IsAbs(clean) {
		return nil, fmt.Errorf("adapter IPC socket path %q must be absolute", socketPath)
	}
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	tr := &http.Transport{
		Proxy: nil,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, "unix", clean)
		},
		DisableKeepAlives: false,
	}
	return &IPCClient{
		socketPath: clean,
		httpClient: &http.Client{
			Transport: tr,
			Timeout:   30 * time.Second,
		},
	}, nil
}

func (c *IPCClient) doJSON(ctx context.Context, method, path string, body any, out any) error {
	var bodyReader io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return err
		}
		bodyReader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://bob.local"+path, bodyReader)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxIPCResponseBytes+1))
	if err != nil {
		return err
	}
	if len(data) > maxIPCResponseBytes {
		return errors.New("IPC response exceeded maximum allowed size")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var errPayload ipcErrorResponse
		if json.Unmarshal(data, &errPayload) == nil && errPayload.Error != "" {
			return fmt.Errorf("IPC error (%d): %s", resp.StatusCode, errPayload.Error)
		}
		return fmt.Errorf("IPC error (%d)", resp.StatusCode)
	}
	if out != nil {
		if err := json.Unmarshal(data, out); err != nil {
			return fmt.Errorf("failed to decode IPC response: %w", err)
		}
	}
	return nil
}

// Status queries the daemon's adapter routing status.
func (c *IPCClient) Status(ctx context.Context) (*LifecycleStatus, error) {
	var st LifecycleStatus
	if err := c.doJSON(ctx, http.MethodGet, "/v1/adapters/status", nil, &st); err != nil {
		return nil, err
	}
	return &st, nil
}

// History queries recent operations and audit log entries.
func (c *IPCClient) History(ctx context.Context, limit int) (*LifecycleHistory, error) {
	path := "/v1/adapters/history"
	if limit > 0 {
		path += "?limit=" + strconv.Itoa(limit)
	}
	var hist LifecycleHistory
	if err := c.doJSON(ctx, http.MethodGet, path, nil, &hist); err != nil {
		return nil, err
	}
	return &hist, nil
}

// GetOperation polls a single operation by ID.
func (c *IPCClient) GetOperation(ctx context.Context, opID string) (*OperationRecord, error) {
	var op OperationRecord
	if err := c.doJSON(ctx, http.MethodGet, "/v1/adapters/operations/"+opID, nil, &op); err != nil {
		return nil, err
	}
	return &op, nil
}

// Promote submits a promotion request and returns the accepted operation record.
func (c *IPCClient) Promote(ctx context.Context, req PromoteRequest) (*OperationRecord, error) {
	var op OperationRecord
	if err := c.doJSON(ctx, http.MethodPost, "/v1/adapters/promote", req, &op); err != nil {
		return nil, err
	}
	return &op, nil
}

// Rollback submits a rollback request targeting prev_verified_deployment_id.
func (c *IPCClient) Rollback(ctx context.Context, req RollbackRequest) (*OperationRecord, error) {
	var op OperationRecord
	if err := c.doJSON(ctx, http.MethodPost, "/v1/adapters/rollback", req, &op); err != nil {
		return nil, err
	}
	return &op, nil
}

// WaitOperation polls GetOperation until opID reaches a terminal state or ctx expires.
func (c *IPCClient) WaitOperation(ctx context.Context, opID string, pollInterval time.Duration) (*OperationRecord, error) {
	if pollInterval <= 0 {
		pollInterval = 50 * time.Millisecond
	}
	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	for {
		op, err := c.GetOperation(ctx, opID)
		if err != nil {
			return nil, err
		}
		if op.State == OpStateCommitted || op.State == OpStateAborted || op.State == OpStateDegraded {
			return op, nil
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-ticker.C:
		}
	}
}
