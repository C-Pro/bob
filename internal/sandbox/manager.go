package sandbox

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

// ErrSandboxIDMismatch indicates a sandbox action referenced a stale or non-matching sandbox ID.
var ErrSandboxIDMismatch = errors.New("this sandbox action is outdated and does not match your current sandbox")

// RequestParams contains the parameters requested by an agent for creating a sandbox.
type RequestParams struct {
	Driver          DriverType
	DockerImage     string
	NetworkMode     NetworkMode
	AllowedDomains  []string
	Mounts          []UserMount
	LifetimeMinutes int
	Reason          string
	ExtraPaths      []string
}

// ProvisionParams specifies the parameters for pre-approved synchronous sandbox provisioning.
type ProvisionParams struct {
	Driver            DriverType
	DockerImage       string
	NetworkMode       NetworkMode
	AllowedDomains    []string
	WorkspaceDir      string
	WorkspaceReadOnly bool
	Lifetime          time.Duration
	ExtraPaths        []string
	ProtectedPaths    []string
	RunID             string
	IsDM              bool
}

type creationOp struct {
	done   chan struct{}
	cancel context.CancelFunc
	sbx    *UserSandbox
	err    error
}

// Manager orchestrates user sandboxes, enforces the 1-sandbox-per-user limit,
// handles user approval transitions, and cleans up expired sessions.
type Manager struct {
	cfg         Config
	drivers     map[DriverType]Driver
	sandboxes   map[string]*UserSandbox // Keyed strictly by UserID
	creations   map[string]*creationOp  // In-flight creations keyed by UserID
	mu          sync.Mutex
	closeCtx    context.Context
	closeCancel context.CancelFunc
	stopCh      chan struct{}
	wg          sync.WaitGroup
}

// NewManager creates a new Sandbox Manager and registers configured drivers.
func NewManager(cfg Config, drivers []Driver) *Manager {
	if cfg.DataDir != "" {
		SetCacheRootDataDir(cfg.DataDir)
	}

	driverMap := make(map[DriverType]Driver)
	for _, d := range drivers {
		driverMap[d.Type()] = d
	}

	closeCtx, closeCancel := context.WithCancel(context.Background())

	m := &Manager{
		cfg:         cfg,
		drivers:     driverMap,
		sandboxes:   make(map[string]*UserSandbox),
		creations:   make(map[string]*creationOp),
		closeCtx:    closeCtx,
		closeCancel: closeCancel,
		stopCh:      make(chan struct{}),
	}

	m.wg.Add(1)
	go m.reaperLoop()

	return m
}

// Close stops the background reaper and cleans up all active sandboxes.
func (m *Manager) Close() error {
	m.mu.Lock()
	select {
	case <-m.stopCh:
		m.mu.Unlock()
		return nil
	default:
		close(m.stopCh)
	}

	m.closeCancel()
	for _, op := range m.creations {
		op.cancel()
	}

	var toDestroy []*UserSandbox
	for _, sbx := range m.sandboxes {
		if sbx.GetStatus() == StatusRunning || sbx.GetStatus() == StatusExpired {
			toDestroy = append(toDestroy, sbx)
		}
	}
	m.sandboxes = make(map[string]*UserSandbox)
	m.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	for _, sbx := range toDestroy {
		if d, ok := m.drivers[sbx.Driver]; ok {
			if err := d.Destroy(ctx, sbx); err != nil {
				slog.Warn("failed to destroy sandbox on manager shutdown", "user", sbx.UserID, "error", err)
			}
		}
	}

	m.wg.Wait()
	return nil
}

// AvailableDrivers returns a list of driver types that are currently available and operational.
func (m *Manager) AvailableDrivers(ctx context.Context) []DriverType {
	var available []DriverType
	for _, driverName := range m.cfg.Drivers {
		dt := DriverType(strings.TrimSpace(driverName))
		if d, ok := m.drivers[dt]; ok && d.Available(ctx) {
			available = append(available, dt)
		}
	}
	return available
}

// AllowedNetworkModes returns the configured permitted network modes.
func (m *Manager) AllowedNetworkModes() []string {
	if len(m.cfg.AllowedNetworkModes) > 0 {
		return m.cfg.AllowedNetworkModes
	}
	return []string{string(NetworkNone), string(NetworkRestricted)}
}

var validUserIDRegex = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

// UserWorkspaceDir returns the absolute path to the user's private workspace.
// It strictly validates userID against traversal attacks and containment under DataDir/sandboxes.
func (m *Manager) UserWorkspaceDir(userID string) (string, error) {
	if !validUserIDRegex.MatchString(userID) {
		return "", fmt.Errorf("invalid userID %q: must match ^[a-zA-Z0-9_-]{1,64}$", userID)
	}
	cleanUID := filepath.Clean(userID)
	sandboxBase := filepath.Join(m.cfg.DataDir, "sandboxes")
	target := filepath.Join(sandboxBase, cleanUID)
	rel, err := filepath.Rel(sandboxBase, target)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path traversal detected for userID %q", userID)
	}
	return target, nil
}

// RequestSandbox creates a pending sandbox request awaiting explicit human user approval.
func (m *Manager) RequestSandbox(ctx context.Context, userID, chatID string, params RequestParams) (*UserSandbox, error) {
	if !m.cfg.Enabled {
		return nil, errors.New("sandbox execution is disabled by configuration")
	}
	if strings.TrimSpace(userID) == "" {
		return nil, errors.New("userID cannot be empty")
	}

	var toDestroy *UserSandbox
	var destroyDriver Driver

	m.mu.Lock()
	// Check 1-live-sandbox-per-user limit
	if existing, ok := m.sandboxes[userID]; ok {
		if existing.GetStatus() == StatusRunning {
			if time.Now().Before(existing.ExpiresAt) {
				m.mu.Unlock()
				return nil, errors.New("user already has an active sandbox; execute commands using sandbox_exec")
			}
			toDestroy = existing
			destroyDriver = m.drivers[existing.Driver]
			delete(m.sandboxes, userID)
		} else if existing.GetStatus() == StatusPendingApproval {
			m.mu.Unlock()
			return nil, errors.New("you already have a pending sandbox request awaiting approval; use /sandbox approve or /sandbox deny")
		} else if existing.GetStatus() == StatusCreating {
			m.mu.Unlock()
			return nil, errors.New("a sandbox is currently being created; please wait")
		} else if existing.GetStatus() == StatusExpired {
			toDestroy = existing
			destroyDriver = m.drivers[existing.Driver]
			delete(m.sandboxes, userID)
		}
	}
	m.mu.Unlock()

	if toDestroy != nil && destroyDriver != nil {
		if err := destroyDriver.Destroy(ctx, toDestroy); err != nil {
			slog.Warn("failed to destroy expired sandbox on new request", "user", userID, "error", err)
		}
	}

	// Validate network mode is permitted by server policy
	allowedModes := m.AllowedNetworkModes()
	modeAllowed := false
	for _, mode := range allowedModes {
		if strings.EqualFold(mode, string(params.NetworkMode)) {
			modeAllowed = true
			break
		}
	}
	if !modeAllowed {
		return nil, fmt.Errorf("network mode %q is not permitted by server policy (allowed: %s)", params.NetworkMode, strings.Join(allowedModes, ", "))
	}

	// Validate driver
	available := false
	for _, driverName := range m.cfg.Drivers {
		if DriverType(strings.TrimSpace(driverName)) == params.Driver {
			if d, ok := m.drivers[params.Driver]; ok && d.Available(ctx) {
				available = true
				break
			}
		}
	}
	if !available {
		return nil, fmt.Errorf("requested driver %q is not available", params.Driver)
	}

	// Validate image if docker driver
	if params.Driver == DriverDocker {
		if err := ValidateImage(params.DockerImage, m.cfg.AllowedImages); err != nil {
			return nil, err
		}
	}

	// Validate network policy
	netPolicy, err := ValidateNetworkPolicy(NetworkPolicy{
		Mode:         params.NetworkMode,
		AllowedHosts: params.AllowedDomains,
	})
	if err != nil {
		return nil, fmt.Errorf("invalid network configuration: %w", err)
	}

	// Validate mounts relative to user workspace
	userWorkspace, err := m.UserWorkspaceDir(userID)
	if err != nil {
		return nil, fmt.Errorf("invalid user workspace: %w", err)
	}
	for _, mount := range params.Mounts {
		if _, _, err := ValidateMountPath(userWorkspace, mount.RelativePath); err != nil {
			return nil, fmt.Errorf("invalid mount: %w", err)
		}
		if _, err := ValidateSandboxMountPath(mount.SandboxPath); err != nil {
			return nil, fmt.Errorf("invalid sandbox mount path: %w", err)
		}
	}

	// Calculate lifetime
	lifetime := time.Duration(params.LifetimeMinutes) * time.Minute
	if lifetime <= 0 || lifetime > m.cfg.MaxLifetime {
		lifetime = m.cfg.MaxLifetime
	}

	extraPaths := params.ExtraPaths
	if len(extraPaths) == 0 && len(m.cfg.ExtraPaths) > 0 {
		extraPaths = append([]string(nil), m.cfg.ExtraPaths...)
	}
	protected := append(DefaultSensitivePaths(), userWorkspace)
	if m.cfg.DataDir != "" {
		protected = append(protected, m.cfg.DataDir, filepath.Join(m.cfg.DataDir, "adapters"))
	}
	if len(m.cfg.ProtectedPaths) > 0 {
		protected = append(protected, m.cfg.ProtectedPaths...)
	}
	if len(extraPaths) > 0 {
		for _, p := range extraPaths {
			if _, err := ResolveExtraPath(p, "", protected); err != nil {
				return nil, fmt.Errorf("invalid extra path %q: %w", p, err)
			}
		}
	}

	now := time.Now()
	sbx := &UserSandbox{
		ID:             generateSandboxID(),
		UserID:         userID,
		ChatID:         chatID,
		IsDM:           true,
		Driver:         params.Driver,
		DockerImage:    params.DockerImage,
		Network:        netPolicy,
		Mounts:         params.Mounts,
		ExtraPaths:     extraPaths,
		ProtectedPaths: protected,
		Reason:         params.Reason,
		CreatedAt:      now,
		ExpiresAt:      now.Add(lifetime),
		Status:         StatusPendingApproval,
		WorkspaceDir:   userWorkspace,
	}

	m.mu.Lock()
	if existing, ok := m.sandboxes[userID]; ok && existing.GetStatus() != StatusNone {
		m.mu.Unlock()
		return nil, errors.New("a sandbox request or instance was started concurrently; please retry")
	}
	m.sandboxes[userID] = sbx
	m.mu.Unlock()
	return sbx, nil
}

// ApproveSandbox transitions a pending sandbox request to running and invokes driver creation.
// If the sandbox is already creating, it waits for the in-flight creation to complete.
// If the sandbox is already running, it returns the active instance idempotently.
func (m *Manager) ApproveSandbox(ctx context.Context, userID string) (*UserSandbox, error) {
	return m.approveSandbox(ctx, userID, "")
}

// ApproveSandboxForID transitions a specific pending sandbox request ID to running atomically.
func (m *Manager) ApproveSandboxForID(ctx context.Context, userID, expectedID string) (*UserSandbox, error) {
	return m.approveSandbox(ctx, userID, expectedID)
}

func (m *Manager) approveSandbox(ctx context.Context, userID, expectedID string) (*UserSandbox, error) {
	m.mu.Lock()
	sbx, ok := m.sandboxes[userID]
	if expectedID != "" && (!ok || sbx.ID != expectedID) {
		m.mu.Unlock()
		return nil, ErrSandboxIDMismatch
	}
	if !ok {
		m.mu.Unlock()
		return nil, errors.New("no pending sandbox request found to approve")
	}

	switch sbx.GetStatus() {
	case StatusRunning:
		if time.Now().After(sbx.ExpiresAt) {
			m.mu.Unlock()
			return nil, errors.New("sandbox lifetime has expired; please request a new sandbox")
		}
		m.mu.Unlock()
		return sbx, nil

	case StatusCreating:
		op, hasOp := m.creations[userID]
		if !hasOp {
			m.mu.Unlock()
			return nil, errors.New("sandbox is in an invalid creation state")
		}
		m.mu.Unlock()

		select {
		case <-op.done:
			if op.err != nil {
				return nil, op.err
			}
			return op.sbx, nil
		default:
		}

		select {
		case <-op.done:
			if op.err != nil {
				return nil, op.err
			}
			return op.sbx, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}

	case StatusPendingApproval:
		driver, ok := m.drivers[sbx.Driver]
		if !ok {
			m.mu.Unlock()
			return nil, fmt.Errorf("driver %s not found", sbx.Driver)
		}

		sbx.SetStatus(StatusCreating)
		createCtx, cancel := context.WithTimeout(m.closeCtx, 10*time.Minute)
		op := &creationOp{
			done:   make(chan struct{}),
			cancel: cancel,
			sbx:    sbx,
		}
		m.creations[userID] = op
		m.wg.Add(1)
		go m.runCreation(createCtx, op, sbx, userID, driver)
		m.mu.Unlock()

		select {
		case <-op.done:
			if op.err != nil {
				return nil, op.err
			}
			return op.sbx, nil
		default:
		}

		select {
		case <-op.done:
			if op.err != nil {
				return nil, op.err
			}
			return op.sbx, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}

	default:
		m.mu.Unlock()
		return nil, errors.New("no pending sandbox request found to approve")
	}
}

func (m *Manager) runCreation(ctx context.Context, op *creationOp, sbx *UserSandbox, userID string, driver Driver) {
	defer m.wg.Done()
	defer op.cancel()
	defer close(op.done)

	userWorkspace, err := m.UserWorkspaceDir(userID)
	if err != nil {
		m.mu.Lock()
		delete(m.sandboxes, userID)
		delete(m.creations, userID)
		m.mu.Unlock()
		op.err = fmt.Errorf("invalid user workspace: %w", err)
		return
	}

	if err := os.MkdirAll(userWorkspace, 0o755); err != nil {
		m.mu.Lock()
		delete(m.sandboxes, userID)
		delete(m.creations, userID)
		m.mu.Unlock()
		op.err = fmt.Errorf("failed to create user workspace: %w", err)
		return
	}

	sbx.SetWorkspaceDir(userWorkspace)

	if err := driver.Create(ctx, sbx, userWorkspace); err != nil {
		cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 10*time.Second)
		if dErr := driver.Destroy(cleanupCtx, sbx); dErr != nil {
			slog.Warn("failed to destroy sandbox during create rollback", "user", userID, "error", dErr)
		}
		cleanupCancel()

		m.mu.Lock()
		delete(m.sandboxes, userID)
		delete(m.creations, userID)
		m.mu.Unlock()
		if errors.Is(ctx.Err(), context.Canceled) {
			op.err = errors.New("sandbox creation was cancelled")
		} else {
			op.err = fmt.Errorf("failed to initialize sandbox: %w", err)
		}
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.creations, userID)

	select {
	case <-ctx.Done():
		cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 10*time.Second)
		if err := driver.Destroy(cleanupCtx, sbx); err != nil {
			slog.Warn("failed to destroy cancelled sandbox", "user", userID, "error", err)
		}
		cleanupCancel()
		delete(m.sandboxes, userID)
		op.err = errors.New("sandbox creation was cancelled")
		return
	default:
	}

	current, stillExists := m.sandboxes[userID]
	if !stillExists || current != sbx {
		cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 10*time.Second)
		if err := driver.Destroy(cleanupCtx, sbx); err != nil {
			slog.Warn("failed to destroy cancelled sandbox", "user", userID, "error", err)
		}
		cleanupCancel()
		op.err = errors.New("sandbox creation was cancelled")
		return
	}

	sbx.SetStatus(StatusRunning)
}

// DenySandbox rejects and cancels a user's pending sandbox request.
func (m *Manager) DenySandbox(userID string) error {
	return m.denySandbox(userID, "")
}

// DenySandboxForID rejects and cancels a specific pending sandbox request ID atomically.
func (m *Manager) DenySandboxForID(userID, expectedID string) error {
	return m.denySandbox(userID, expectedID)
}

func (m *Manager) denySandbox(userID, expectedID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	sbx, ok := m.sandboxes[userID]
	if expectedID != "" && (!ok || sbx.ID != expectedID) {
		return ErrSandboxIDMismatch
	}
	if !ok || sbx.GetStatus() != StatusPendingApproval {
		if ok && sbx.GetStatus() == StatusCreating {
			return errors.New("sandbox is currently being created and cannot be denied")
		}
		return errors.New("no pending sandbox request found to deny")
	}

	delete(m.sandboxes, userID)
	return nil
}

// Exec executes a command inside the user's active sandbox.
func (m *Manager) Exec(ctx context.Context, userID string, cmd []string, requestedTimeout time.Duration) (*ExecResult, error) {
	m.mu.Lock()
	sbx, ok := m.sandboxes[userID]
	if !ok || sbx.GetStatus() != StatusRunning {
		m.mu.Unlock()
		return nil, errors.New("no active sandbox found for this user; request one first with sandbox_request and approve it")
	}

	// Check expiration
	if time.Now().After(sbx.ExpiresAt) {
		driver := m.drivers[sbx.Driver]
		sbx.SetStatus(StatusExpired)
		m.mu.Unlock()
		if driver != nil {
			if err := driver.Destroy(ctx, sbx); err != nil {
				slog.Error("failed to destroy expired sandbox during exec", "user_id", userID, "driver", sbx.Driver, "err", err)
			}
		}
		return nil, errors.New("sandbox lifetime has expired; please request a new sandbox")
	}

	driver, ok := m.drivers[sbx.Driver]
	if !ok {
		m.mu.Unlock()
		return nil, fmt.Errorf("driver %s not available", sbx.Driver)
	}
	m.mu.Unlock()

	// Clamp execution timeout
	execTimeout := requestedTimeout
	if execTimeout <= 0 {
		execTimeout = m.cfg.DefaultExecTimeout
	}
	if execTimeout < 5*time.Second {
		execTimeout = 5 * time.Second
	}
	if execTimeout > m.cfg.MaxExecTimeout {
		execTimeout = m.cfg.MaxExecTimeout
	}

	runCtx, _ := RunContextFromContext(ctx)
	runID := runCtx.RunID
	if runID == "" {
		runID = RunIDFromContext(ctx)
	}
	if runID == "" {
		runID = sbx.GetRunID()
	}
	if runID == "" {
		runID = sbx.ID
	}
	chatID := runCtx.ChatID
	if chatID == "" {
		chatID = sbx.ChatID
	}
	isDM := sbx.IsDM
	if runCtx.IsDM {
		isDM = true
	}

	execSbx := sbx.Clone()
	runCache, err := AcquireRunCacheDir(runID, RunCacheMetadata{
		RunID:     runID,
		ChatID:    chatID,
		IsDM:      isDM,
		CreatedAt: time.Now(),
		ExpiresAt: sbx.ExpiresAt,
		DataDir:   m.cfg.DataDir,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to acquire sandbox run cache: %w", err)
	}
	execSbx.SetCacheDir(runCache)

	res, err := driver.Exec(ctx, execSbx, cmd, execTimeout)
	if err != nil {
		errStr := err.Error()
		if errors.Is(err, ErrContainerNotRunning) || strings.Contains(errStr, "is not running") || strings.Contains(errStr, "409") || strings.Contains(errStr, "not running") {
			m.mu.Lock()
			sbx.SetStatus(StatusExpired)
			m.mu.Unlock()
			_ = driver.Destroy(ctx, sbx)
			return nil, fmt.Errorf("sandbox container is no longer running: %w", err)
		}
		return nil, err
	}
	return res, nil
}

// Destroy terminates and removes the user's active sandbox.
func (m *Manager) Destroy(ctx context.Context, userID string) error {
	return m.destroy(ctx, userID, "")
}

// DestroyForID terminates and removes a specific sandbox ID atomically.
func (m *Manager) DestroyForID(ctx context.Context, userID, expectedID string) error {
	return m.destroy(ctx, userID, expectedID)
}

func (m *Manager) destroy(ctx context.Context, userID, expectedID string) error {
	m.mu.Lock()
	sbx, ok := m.sandboxes[userID]
	if expectedID != "" && (!ok || sbx.ID != expectedID) {
		m.mu.Unlock()
		return ErrSandboxIDMismatch
	}
	if !ok {
		m.mu.Unlock()
		return nil // Already destroyed
	}

	status := sbx.GetStatus()
	op := m.creations[userID]

	if status == StatusCreating && op != nil {
		op.cancel()
		m.mu.Unlock()
		select {
		case <-op.done:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	if status == StatusPendingApproval {
		delete(m.sandboxes, userID)
		m.mu.Unlock()
		return nil
	}

	driver := m.drivers[sbx.Driver]
	m.mu.Unlock()

	if driver != nil && (status == StatusRunning || status == StatusExpired) {
		if err := driver.Destroy(ctx, sbx); err != nil {
			return err
		}
	}

	m.mu.Lock()
	if cur, ok := m.sandboxes[userID]; ok && cur == sbx {
		delete(m.sandboxes, userID)
	}
	m.mu.Unlock()
	return nil
}

// GetStatus returns the sandbox status for the user.
func (m *Manager) GetStatus(userID string) (*UserSandbox, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	sbx, ok := m.sandboxes[userID]
	if !ok {
		return nil, false
	}
	// Copy to prevent data races
	cpy := sbx.Clone()
	if cpy.Status == StatusRunning && time.Now().After(cpy.ExpiresAt) {
		cpy.Status = StatusExpired
	}
	return cpy, true
}

func (m *Manager) reaperLoop() {
	defer m.wg.Done()
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-m.stopCh:
			return
		case <-ticker.C:
			m.pruneExpired()
		}
	}
}

func (m *Manager) pruneExpired() {
	m.mu.Lock()
	now := time.Now()
	var toDestroy []*UserSandbox

	for userID, sbx := range m.sandboxes {
		if sbx.Status == StatusRunning && now.After(sbx.ExpiresAt) {
			toDestroy = append(toDestroy, sbx)
			sbx.Status = StatusExpired
		} else if sbx.Status == StatusExpired && now.After(sbx.ExpiresAt.Add(1*time.Hour)) {
			delete(m.sandboxes, userID)
		}
	}
	m.mu.Unlock()

	if len(toDestroy) == 0 {
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	for _, sbx := range toDestroy {
		if d, ok := m.drivers[sbx.Driver]; ok {
			if err := d.Destroy(ctx, sbx); err != nil {
				slog.Warn("failed to destroy expired sandbox", "user", sbx.UserID, "error", err)
			}
		}
	}
}

func generateSandboxID() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return fmt.Sprintf("sbx-%x", b)
}

// Provision performs pre-approved, synchronous sandbox creation with an explicit external host workspace.
func (m *Manager) Provision(ctx context.Context, userID, chatID string, params ProvisionParams) (*UserSandbox, error) {
	if !m.cfg.Enabled {
		return nil, errors.New("sandbox execution is disabled by configuration")
	}
	if strings.TrimSpace(userID) == "" {
		return nil, errors.New("userID cannot be empty")
	}

	// Assemble full manager + caller protected paths BEFORE validating the workspace directory.
	// Note: <DataDir>/adapters is always blocked on workspace; m.cfg.DataDir itself is appended below for extraPaths
	// so existing tests putting external workspaces under a shared temp DataDir remain valid.
	workspaceProtected := append([]string(nil), DefaultSensitivePaths()...)
	if m.cfg.DataDir != "" {
		workspaceProtected = append(workspaceProtected, filepath.Join(m.cfg.DataDir, "adapters"))
	}
	if len(m.cfg.ProtectedPaths) > 0 {
		workspaceProtected = append(workspaceProtected, m.cfg.ProtectedPaths...)
	}
	if len(params.ProtectedPaths) > 0 {
		workspaceProtected = append(workspaceProtected, params.ProtectedPaths...)
	}

	// Validate workspace directory against the complete protected set.
	absWorkspace, err := ValidateWorkspaceDir(params.WorkspaceDir, "", workspaceProtected)
	if err != nil {
		return nil, fmt.Errorf("invalid workspace directory: %w", err)
	}
	protected := workspaceProtected
	if m.cfg.DataDir != "" {
		protected = append(protected, m.cfg.DataDir)
	}

	// Validate network mode
	allowedModes := m.AllowedNetworkModes()
	modeAllowed := false
	for _, mode := range allowedModes {
		if strings.EqualFold(mode, string(params.NetworkMode)) {
			modeAllowed = true
			break
		}
	}
	if !modeAllowed {
		return nil, fmt.Errorf("network mode %q is not permitted by server policy (allowed: %s)", params.NetworkMode, strings.Join(allowedModes, ", "))
	}

	// Validate driver
	available := false
	for _, driverName := range m.cfg.Drivers {
		if DriverType(strings.TrimSpace(driverName)) == params.Driver {
			if d, ok := m.drivers[params.Driver]; ok && d.Available(ctx) {
				available = true
				break
			}
		}
	}
	if !available {
		return nil, fmt.Errorf("requested driver %q is not available", params.Driver)
	}

	// Validate docker image if docker driver
	if params.Driver == DriverDocker {
		if err := ValidateImage(params.DockerImage, m.cfg.AllowedImages); err != nil {
			return nil, err
		}
	}

	// Validate network policy
	netPolicy, err := ValidateNetworkPolicy(NetworkPolicy{
		Mode:         params.NetworkMode,
		AllowedHosts: params.AllowedDomains,
	})
	if err != nil {
		return nil, fmt.Errorf("invalid network configuration: %w", err)
	}

	// Calculate lifetime (clamped to configured max lifetime)
	lifetime := params.Lifetime
	if lifetime <= 0 || (m.cfg.MaxLifetime > 0 && lifetime > m.cfg.MaxLifetime) {
		lifetime = m.cfg.MaxLifetime
		if lifetime <= 0 {
			lifetime = 1 * time.Hour
		}
	}

	driver, ok := m.drivers[params.Driver]
	if !ok {
		return nil, fmt.Errorf("driver %s not found", params.Driver)
	}

	extraPaths := params.ExtraPaths
	if len(extraPaths) == 0 && len(m.cfg.ExtraPaths) > 0 {
		extraPaths = append([]string(nil), m.cfg.ExtraPaths...)
	}
	protected = append(protected, absWorkspace)
	if len(extraPaths) > 0 {
		for _, p := range extraPaths {
			if _, err := ResolveExtraPath(p, "", protected); err != nil {
				return nil, fmt.Errorf("invalid extra path %q: %w", p, err)
			}
		}
	}

	m.mu.Lock()
	select {
	case <-m.stopCh:
		m.mu.Unlock()
		return nil, errors.New("sandbox manager is closed")
	default:
	}

	var toDestroy *UserSandbox
	if existing, ok := m.sandboxes[userID]; ok {
		if existing.GetStatus() == StatusRunning {
			if time.Now().Before(existing.ExpiresAt) {
				m.mu.Unlock()
				return nil, errors.New("user already has an active sandbox; execute commands using sandbox_exec")
			}
			toDestroy = existing
			delete(m.sandboxes, userID)
		} else if existing.GetStatus() == StatusCreating {
			m.mu.Unlock()
			return nil, errors.New("a sandbox is currently being created for user")
		} else if existing.GetStatus() == StatusPendingApproval {
			m.mu.Unlock()
			return nil, errors.New("user has a pending sandbox awaiting approval")
		} else if existing.GetStatus() == StatusExpired {
			toDestroy = existing
			delete(m.sandboxes, userID)
		}
	}

	now := time.Now()
	sbx := &UserSandbox{
		ID:          generateSandboxID(),
		UserID:      userID,
		ChatID:      chatID,
		IsDM:        params.IsDM,
		Driver:      params.Driver,
		DockerImage: params.DockerImage,
		Network:     netPolicy,
		Mounts: []UserMount{
			{
				RelativePath: ".",
				SandboxPath:  DefaultWorkspaceMountPath,
				ReadOnly:     params.WorkspaceReadOnly,
			},
		},
		ExtraPaths:        extraPaths,
		ProtectedPaths:    protected,
		CreatedAt:         now,
		ExpiresAt:         now.Add(lifetime),
		Status:            StatusCreating,
		WorkspaceDir:      absWorkspace,
		WorkspaceExternal: true,
		RunID:             params.RunID,
	}

	createCtx, cancel := context.WithTimeout(m.closeCtx, 10*time.Minute)
	op := &creationOp{
		done:   make(chan struct{}),
		cancel: cancel,
		sbx:    sbx,
	}
	m.sandboxes[userID] = sbx
	m.creations[userID] = op
	m.wg.Add(1)
	m.mu.Unlock()

	// Destroy previous expired sandbox if any
	if toDestroy != nil {
		if d, ok := m.drivers[toDestroy.Driver]; ok {
			cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 10*time.Second)
			_ = d.Destroy(cleanupCtx, toDestroy)
			cleanupCancel()
		}
	}

	// Link caller cancellation
	stopCallerWatch := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			cancel()
		case <-createCtx.Done():
		case <-stopCallerWatch:
		}
	}()

	defer func() {
		close(stopCallerWatch)
		cancel()
		m.wg.Done()
	}()

	createErr := driver.Create(createCtx, sbx, absWorkspace)
	if createErr != nil || createCtx.Err() != nil {
		cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 10*time.Second)
		_ = driver.Destroy(cleanupCtx, sbx)
		cleanupCancel()

		m.mu.Lock()
		delete(m.sandboxes, userID)
		delete(m.creations, userID)
		m.mu.Unlock()

		if errors.Is(createCtx.Err(), context.Canceled) || errors.Is(ctx.Err(), context.Canceled) {
			return nil, errors.New("sandbox creation was cancelled")
		}
		if createErr != nil {
			return nil, fmt.Errorf("failed to create sandbox: %w", createErr)
		}
		return nil, createCtx.Err()
	}

	m.mu.Lock()
	sbx.SetStatus(StatusRunning)
	delete(m.creations, userID)
	m.mu.Unlock()

	return sbx, nil
}
