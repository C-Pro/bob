package adapters

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"bob/internal/llm"

	"golang.org/x/sys/unix"
)

const (
	// DefaultTargetName is the logical primary routing target name in registry.db.
	DefaultTargetName = "primary"
	lockFilename      = ".lifecycle.lock"
	defaultDrainLimit = 30 * time.Second
	defaultOpTimeout  = 2 * time.Minute
)

// ClientFactory constructs an *llm.Client bound to a serving endpoint for a BackendBinding.
type ClientFactory func(binding BackendBinding) (*llm.Client, error)

// ActiveRunsProvider returns deployment IDs pinned by active or waiting durable FSM runs.
type ActiveRunsProvider func(ctx context.Context) ([]string, error)

// LifecycleConfig configures a host-local LifecycleManager.
type LifecycleConfig struct {
	DataDir            string
	Target             string
	Backend            AdapterBackend
	Registry           *Registry
	Staging            *StagingStore
	Router             *llm.Router
	ClientFactory      ClientFactory
	ActiveRunsProvider ActiveRunsProvider
	DrainTimeout       time.Duration
	OperationTimeout   time.Duration
	ServingTarget      ServingTarget
}

// PromoteRequest requests a journaled candidate adapter promotion.
type PromoteRequest struct {
	ManifestPath       string `json:"manifest_path,omitempty"`
	ManifestSHA256     string `json:"manifest_sha256"`
	ExpectedGeneration uint64 `json:"expected_generation"`
}

// RollbackRequest requests a journaled rollback to prev_verified_deployment_id.
type RollbackRequest struct {
	ExpectedGeneration uint64 `json:"expected_generation"`
}

// BackendStatusSummary is an allowlisted serving-backend summary safe for IPC status responses
// (omitting raw endpoints and host filesystem paths).
type BackendStatusSummary struct {
	BackendKind    string             `json:"backend_kind"`
	ServerIdentity string             `json:"server_identity"`
	BaseModel      string             `json:"base_model"`
	Healthy        bool               `json:"healthy"`
	Capabilities   ServerCapabilities `json:"capabilities"`
}

// LifecycleStatus is the sanitized status payload returned by Status and IPC.
type LifecycleStatus struct {
	Target                 string                `json:"target"`
	Generation             uint64                `json:"generation"`
	ActiveDeploymentID     string                `json:"active_deployment_id"`
	ActiveArtifactSHA256   string                `json:"active_artifact_sha256,omitempty"`
	ActiveRequestModel     string                `json:"active_request_model,omitempty"`
	ActiveIsBase           bool                  `json:"active_is_base"`
	PrevVerifiedDeployment string                `json:"prev_verified_deployment_id,omitempty"`
	CommittingOpID         string                `json:"committing_op_id,omitempty"`
	Degraded               bool                  `json:"degraded"`
	DegradedReason         string                `json:"degraded_reason,omitempty"`
	LeasedDeployments      []string              `json:"leased_deployments,omitempty"`
	Backend                *BackendStatusSummary `json:"backend,omitempty"`
}

// LifecycleHistory combines recent operations and append-only audit log entries.
type LifecycleHistory struct {
	Target     string            `json:"target"`
	Operations []OperationRecord `json:"operations"`
	AuditLog   []AuditEvent      `json:"audit_log"`
}

// LifecycleManager owns single-writer adapter mutations, crash-safe operation journaling,
// startup reconciliation, and pin-safe staging garbage collection.
type LifecycleManager struct {
	cfg           LifecycleConfig
	target        string
	lockFile      *os.File
	opLock        chan struct{}
	trustPolicy   PromotionTrustPolicy
	trustOverride bool
	crashHook     func(stage string) error

	mu     sync.Mutex
	opDone map[string]chan struct{}
	closed bool
	wg     sync.WaitGroup
}

// NewLifecycleManager acquires an exclusive OS-level lock under <data_dir>/adapters/.lifecycle.lock
// and returns a LifecycleManager for the target.
func NewLifecycleManager(cfg LifecycleConfig) (*LifecycleManager, error) {
	if strings.TrimSpace(cfg.DataDir) == "" {
		return nil, errors.New("dataDir is required")
	}
	if cfg.Registry == nil {
		return nil, errors.New("registry is required")
	}
	if cfg.Staging == nil {
		return nil, errors.New("staging store is required")
	}
	if cfg.Backend == nil {
		return nil, errors.New("backend is required")
	}
	target := strings.TrimSpace(cfg.Target)
	if target == "" {
		target = DefaultTargetName
	}
	if cfg.DrainTimeout <= 0 {
		cfg.DrainTimeout = defaultDrainLimit
	}
	if cfg.OperationTimeout <= 0 {
		cfg.OperationTimeout = defaultOpTimeout
	}

	adaptersDir := filepath.Join(cfg.DataDir, adaptersSubdir)
	if err := ensureSecureDir(adaptersDir); err != nil {
		return nil, err
	}
	lockPath := filepath.Join(adaptersDir, lockFilename)
	fd, err := unix.Open(lockPath, unix.O_CREAT|unix.O_RDWR|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return nil, fmt.Errorf("failed to open lifecycle lock %s: %w", lockPath, err)
	}
	if err := ensureSecureFile(lockPath); err != nil {
		_ = unix.Close(fd)
		return nil, err
	}
	if err := unix.Flock(fd, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		_ = unix.Close(fd)
		return nil, fmt.Errorf("another adapter lifecycle writer holds lock %s: %w", lockPath, err)
	}

	cfg.Target = target
	return &LifecycleManager{
		cfg:      cfg,
		target:   target,
		lockFile: os.NewFile(uintptr(fd), lockPath),
		opLock:   make(chan struct{}, 1),
		opDone:   make(map[string]chan struct{}),
	}, nil
}

// Close waits for any in-flight daemon-owned operation to finish and releases the OS lock.
func (m *LifecycleManager) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	m.closed = true
	m.mu.Unlock()

	m.wg.Wait()
	if m.lockFile != nil {
		_ = unix.Flock(int(m.lockFile.Fd()), unix.LOCK_UN)
		err := m.lockFile.Close()
		m.lockFile = nil
		return err
	}
	return nil
}

func (m *LifecycleManager) effectiveTrustPolicy() PromotionTrustPolicy {
	if m.trustOverride {
		return m.trustPolicy
	}
	return ProductionTrustPolicy()
}

func (m *LifecycleManager) tryAcquireOpLock() bool {
	select {
	case m.opLock <- struct{}{}:
		return true
	default:
		return false
	}
}

func (m *LifecycleManager) releaseOpLock() {
	<-m.opLock
}

func (m *LifecycleManager) runCrashHook(stage string) error {
	if m.crashHook != nil {
		return m.crashHook(stage)
	}
	return nil
}

func generateOpID(prefix string) string {
	b := make([]byte, 8)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%s_%d", prefix, time.Now().UnixNano())
	}
	return fmt.Sprintf("%s_%d_%s", prefix, time.Now().Unix(), hex.EncodeToString(b))
}

func (m *LifecycleManager) beginTrackedOp() (func(), error) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, errors.New("lifecycle manager is closed")
	}
	m.wg.Add(1)
	m.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(m.wg.Done)
	}, nil
}

var (
	urlCredsRe = regexp.MustCompile(`([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@`)
	absPathRe  = regexp.MustCompile(`(?:\s|^)(/(?:home|tmp|var|run|etc|root|opt|proc|sys|dev|usr|lib|bin|sbin)(?:/[^\s:,;'"\)]*)+)`)
)

func sanitizeText(msg string) string {
	msg = urlCredsRe.ReplaceAllString(msg, "${1}[REDACTED]@")
	msg = absPathRe.ReplaceAllStringFunc(msg, func(match string) string {
		prefix := ""
		if strings.HasPrefix(match, " ") || strings.HasPrefix(match, "\t") {
			prefix = match[:1]
		}
		return prefix + "[PATH]"
	})
	msg = strings.TrimSpace(msg)
	if len(msg) > 512 {
		msg = msg[:512]
	}
	if msg == "" {
		return "request failed"
	}
	return msg
}

func sanitizeError(err error) string {
	if err == nil {
		return ""
	}
	return sanitizeText(err.Error())
}

func bindingFromDeployment(dep *DeploymentRecord, state ServerState) BackendBinding {
	endpoint := dep.Endpoint
	if endpoint == "" {
		endpoint = state.Endpoint
	}
	serverID := dep.ServerIdentity
	if serverID == "" {
		serverID = state.ServerIdentity
	}
	return BackendBinding{
		DeploymentID:   dep.DeploymentID,
		ArtifactSHA256: dep.ArtifactSHA256,
		IsBase:         dep.IsBase,
		BackendKind:    dep.BackendKind,
		ServerIdentity: serverID,
		PhysicalSlot:   dep.PhysicalSlot,
		RequestModel:   dep.RequestModel,
		BaseModel:      dep.BaseModel,
		Endpoint:       endpoint,
	}
}

func observedMatchesDeployment(obs ObservedState, dep *DeploymentRecord) (bool, string) {
	if dep == nil {
		return false, "deployment record is nil"
	}
	if obs.Ambiguous {
		reason := obs.AmbiguityReason
		if reason == "" {
			reason = "observed backend state is ambiguous"
		}
		return false, reason
	}
	if !obs.Healthy {
		return false, "backend reported unhealthy"
	}
	if dep.ServerIdentity != "" && obs.ServerIdentity != dep.ServerIdentity {
		return false, fmt.Sprintf("server identity mismatch: observed=%q expected=%q", obs.ServerIdentity, dep.ServerIdentity)
	}
	if obs.ActiveIsBase != dep.IsBase {
		return false, fmt.Sprintf("base flag mismatch: observed=%t expected=%t", obs.ActiveIsBase, dep.IsBase)
	}
	if !dep.IsBase && obs.ActiveArtifactSHA != dep.ArtifactSHA256 {
		return false, fmt.Sprintf("active artifact mismatch: observed=%q expected=%q", obs.ActiveArtifactSHA, dep.ArtifactSHA256)
	}
	if dep.RequestModel != "" && obs.ActiveRequestModel != "" && obs.ActiveRequestModel != dep.RequestModel {
		return false, fmt.Sprintf("active request_model mismatch: observed=%q expected=%q", obs.ActiveRequestModel, dep.RequestModel)
	}
	if obs.ActiveDeploymentID != "" && obs.ActiveDeploymentID != dep.DeploymentID {
		return false, fmt.Sprintf("active deployment_id mismatch: observed=%q expected=%q", obs.ActiveDeploymentID, dep.DeploymentID)
	}
	return true, ""
}

func (m *LifecycleManager) buildPrimaryBinding(dep *DeploymentRecord, b BackendBinding, gen uint64) (*llm.PrimaryBinding, error) {
	var client *llm.Client
	if m.cfg.ClientFactory != nil {
		var err error
		client, err = m.cfg.ClientFactory(b)
		if err != nil {
			return nil, fmt.Errorf("failed to construct client for deployment %s: %w", dep.DeploymentID, err)
		}
	} else if m.cfg.Router != nil {
		if cur := m.cfg.Router.CurrentPrimaryBinding(); cur != nil {
			client = cur.Client
		}
	}
	if client == nil {
		return nil, fmt.Errorf("no LLM client available for deployment %s", dep.DeploymentID)
	}
	adapterID := b.AdapterID
	if !dep.IsBase && adapterID == "" && dep.ArtifactSHA256 != "" {
		if art, err := m.cfg.Registry.GetArtifact(context.Background(), dep.ArtifactSHA256); err == nil {
			adapterID = art.AdapterID
		}
	}
	reqModel := dep.RequestModel
	if reqModel == "" {
		reqModel = dep.BaseModel
	}
	return &llm.PrimaryBinding{
		Client:         client,
		BaseModel:      dep.BaseModel,
		RequestModel:   reqModel,
		AdapterID:      adapterID,
		ManifestSHA256: dep.ArtifactSHA256,
		DeploymentID:   dep.DeploymentID,
		Generation:     gen,
	}, nil
}

func (m *LifecycleManager) failClosedDegraded(ctx context.Context, reason string) error {
	clean := strings.TrimSpace(reason)
	if clean == "" {
		clean = "ambiguous startup reconciliation state"
	}
	if m.cfg.Router != nil {
		m.cfg.Router.SetPrimaryDegraded(clean)
	}
	if err := m.cfg.Registry.MarkTargetDegraded(ctx, m.target, clean); err != nil && !errors.Is(err, ErrNotFound) {
		slog.Error("failed to persist degraded state in adapter registry", "target", m.target, "error", err)
	}
	return fmt.Errorf("adapter lifecycle degraded: %s", clean)
}

func observedSlotsContainDeployment(obs ObservedState, dep *DeploymentRecord) bool {
	if dep == nil || obs.Ambiguous || !obs.Healthy {
		return false
	}
	if dep.ServerIdentity != "" && obs.ServerIdentity != dep.ServerIdentity {
		return false
	}
	if len(obs.Slots) == 0 {
		return false
	}
	for _, slot := range obs.Slots {
		if !dep.IsBase {
			if slot.ArtifactSHA256 != "" && slot.ArtifactSHA256 != dep.ArtifactSHA256 {
				continue
			}
			if dep.RequestModel != "" && slot.ModelName != "" && slot.ModelName != dep.RequestModel {
				continue
			}
			if slot.ArtifactSHA256 == dep.ArtifactSHA256 || (dep.RequestModel != "" && slot.ModelName == dep.RequestModel) {
				return true
			}
		} else {
			if slot.ArtifactSHA256 == "" && (dep.RequestModel == "" || slot.ModelName == "" || slot.ModelName == dep.RequestModel) {
				return true
			}
		}
	}
	return false
}

func (m *LifecycleManager) publishRestoredBindings(ctx context.Context, dep *DeploymentRecord, state ServerState, obs ObservedState, gen uint64, prevDepID string) error {
	if m.cfg.Router == nil {
		return nil
	}
	b := bindingFromDeployment(dep, state)
	pb, err := m.buildPrimaryBinding(dep, b, gen)
	if err != nil {
		return err
	}
	m.cfg.Router.SwapPrimaryBinding(pb)
	if !state.Capabilities.ConcurrentResidency || state.Capabilities.GlobalScaleSwitch {
		return nil
	}

	// Collect candidate non-active deployments (prev + any durable active-run pins).
	// Never trust ConcurrentResidency alone: verify each candidate is actually resident in obs.Slots
	// AND passes Backend.Verify, preserving its own committed generation.
	candidates := make(map[string]struct{})
	if prevDepID != "" && prevDepID != dep.DeploymentID {
		candidates[prevDepID] = struct{}{}
	}
	if m.cfg.ActiveRunsProvider != nil {
		if pinned, err := m.cfg.ActiveRunsProvider(ctx); err == nil {
			for _, id := range pinned {
				if id != "" && id != dep.DeploymentID {
					candidates[id] = struct{}{}
				}
			}
		}
	}
	for candID := range candidates {
		candDep, pErr := m.cfg.Registry.GetDeployment(ctx, candID)
		if pErr != nil || candDep.Quarantined {
			continue
		}
		if !observedSlotsContainDeployment(obs, candDep) {
			continue
		}
		candBinding := bindingFromDeployment(candDep, state)
		if vErr := m.cfg.Backend.Verify(ctx, candBinding); vErr != nil {
			slog.Warn("skipping unverified retained deployment on startup", "deployment_id", candID, "error", sanitizeError(vErr))
			continue
		}
		candGen, gErr := m.cfg.Registry.GetDeploymentGeneration(ctx, candID)
		if gErr != nil {
			slog.Warn("skipping retained deployment without committed generation", "deployment_id", candID, "error", sanitizeError(gErr))
			continue
		}
		if prevPB, bErr := m.buildPrimaryBinding(candDep, candBinding, candGen); bErr == nil {
			m.cfg.Router.RegisterRetainedBinding(prevPB)
		}
	}
	return nil
}

// ReconcileStartup verifies live backend state against registry.db before FSM recovery,
// background workers, or gateway traffic start. Ambiguous state fails closed into degraded.
func (m *LifecycleManager) ReconcileStartup(ctx context.Context) error {
	releaseTracked, err := m.beginTrackedOp()
	if err != nil {
		return err
	}
	defer releaseTracked()

	if !m.tryAcquireOpLock() {
		return ErrOperationInProgress
	}
	defer m.releaseOpLock()

	state, err := m.cfg.Backend.Inspect(ctx)
	if err != nil {
		return m.failClosedDegraded(ctx, "backend inspect failed on startup: "+sanitizeError(err))
	}
	obs, err := m.cfg.Backend.Observe(ctx)
	if err != nil {
		return m.failClosedDegraded(ctx, "backend observe failed on startup: "+sanitizeError(err))
	}

	rs, err := m.cfg.Registry.GetRoutingState(ctx, m.target)
	if errors.Is(err, ErrNotFound) {
		if obs.Ambiguous || !obs.Healthy || !obs.ActiveIsBase {
			return m.failClosedDegraded(ctx, "fresh registry requires healthy unambiguous bare base deployment")
		}
		baseID := obs.ActiveDeploymentID
		if baseID == "" {
			baseID = "base:" + state.ServerIdentity
		}
		baseModel := obs.BaseModel
		if baseModel == "" {
			baseModel = state.BaseModel
		}
		reqModel := obs.ActiveRequestModel
		if reqModel == "" {
			reqModel = baseModel
		}
		baseDep := DeploymentRecord{
			DeploymentID:   baseID,
			IsBase:         true,
			BackendKind:    state.BackendKind,
			ServerIdentity: state.ServerIdentity,
			Endpoint:       state.Endpoint,
			RequestModel:   reqModel,
			BaseModel:      baseModel,
			Readiness:      "ready",
		}
		if vErr := m.cfg.Backend.Verify(ctx, bindingFromDeployment(&baseDep, state)); vErr != nil {
			return m.failClosedDegraded(ctx, "fresh bare base verify failed: "+sanitizeError(vErr))
		}
		if err := m.cfg.Registry.EnsureBaseDeployment(ctx, m.target, baseDep); err != nil {
			return m.failClosedDegraded(ctx, "failed to initialize bare base deployment: "+sanitizeError(err))
		}
		if err := m.publishRestoredBindings(ctx, &baseDep, state, obs, 1, ""); err != nil {
			return m.failClosedDegraded(ctx, sanitizeError(err))
		}
		return nil
	}
	if err != nil {
		return m.failClosedDegraded(ctx, "failed to read routing_state: "+sanitizeError(err))
	}

	if rs.Degraded {
		if m.cfg.Router != nil {
			m.cfg.Router.SetPrimaryDegraded(rs.DegradedReason)
		}
		return fmt.Errorf("adapter lifecycle degraded: %s", rs.DegradedReason)
	}

	if rs.CommittingOpID != "" {
		return m.reconcileInProgressOp(ctx, rs, state, obs)
	}

	activeDep, err := m.cfg.Registry.GetDeployment(ctx, rs.ActiveDeploymentID)
	if err != nil {
		return m.failClosedDegraded(ctx, "active deployment record missing: "+sanitizeError(err))
	}
	if ok, reason := observedMatchesDeployment(obs, activeDep); !ok {
		return m.failClosedDegraded(ctx, "startup state mismatch against active deployment: "+reason)
	}
	if err := m.cfg.Backend.Verify(ctx, bindingFromDeployment(activeDep, state)); err != nil {
		return m.failClosedDegraded(ctx, "startup verify failed for active deployment: "+sanitizeError(err))
	}
	if err := m.publishRestoredBindings(ctx, activeDep, state, obs, rs.Generation, rs.PrevVerifiedDeployment); err != nil {
		return m.failClosedDegraded(ctx, sanitizeError(err))
	}
	return nil
}

func (m *LifecycleManager) reconcileInProgressOp(ctx context.Context, rs *RoutingState, state ServerState, obs ObservedState) error {
	op, err := m.cfg.Registry.GetOperation(ctx, rs.CommittingOpID)
	if err != nil {
		return m.failClosedDegraded(ctx, "committing operation record missing: "+sanitizeError(err))
	}
	oldDep, err := m.cfg.Registry.GetDeployment(ctx, op.OldDeploymentID)
	if err != nil {
		return m.failClosedDegraded(ctx, "old deployment record missing during reconciliation: "+sanitizeError(err))
	}
	newDep, err := m.cfg.Registry.GetDeployment(ctx, op.NewDeploymentID)
	if err != nil {
		return m.failClosedDegraded(ctx, "new deployment record missing during reconciliation: "+sanitizeError(err))
	}

	oldMatch, oldReason := observedMatchesDeployment(obs, oldDep)
	newMatch, newReason := observedMatchesDeployment(obs, newDep)

	switch op.State {
	case OpStateRequested, OpStateVerified, OpStatePrepared:
		if oldMatch {
			oldBinding := bindingFromDeployment(oldDep, state)
			if vErr := m.cfg.Backend.Verify(ctx, oldBinding); vErr == nil {
				if aErr := m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateAborted, "reconciled: aborted pre-activation op on startup"); aErr != nil {
					return m.failClosedDegraded(ctx, "failed to abort pre-activation op: "+sanitizeError(aErr))
				}
				if pErr := m.publishRestoredBindings(ctx, oldDep, state, obs, rs.Generation, rs.PrevVerifiedDeployment); pErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(pErr))
				}
				return nil
			}
		}
		reason := "ambiguous pre-activation state on startup: " + oldReason
		_ = m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateDegraded, reason)
		return m.failClosedDegraded(ctx, reason)

	case OpStateActivating:
		if newMatch && !newDep.Quarantined {
			newBinding := bindingFromDeployment(newDep, state)
			if vErr := m.cfg.Backend.Verify(ctx, newBinding); vErr == nil {
				committed, cErr := m.cfg.Registry.CommitOperation(ctx, op.OperationID)
				if cErr != nil {
					reason := "failed to roll forward observed activating op: " + sanitizeError(cErr)
					_ = m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateDegraded, reason)
					return m.failClosedDegraded(ctx, reason)
				}
				if pErr := m.publishRestoredBindings(ctx, newDep, state, obs, committed.Generation, committed.PrevVerifiedDeployment); pErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(pErr))
				}
				return nil
			}
		}
		if oldMatch {
			oldBinding := bindingFromDeployment(oldDep, state)
			if vErr := m.cfg.Backend.Verify(ctx, oldBinding); vErr == nil {
				if tErr := m.cfg.Registry.TransitionOperation(ctx, op.OperationID, OpStateActivating, OpStateCompensating, "reconciled: backend stayed on old deployment"); tErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(tErr))
				}
				if !newDep.IsBase {
					_ = m.cfg.Registry.MarkDeploymentQuarantined(ctx, newDep.DeploymentID)
				}
				if aErr := m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateAborted, "reconciled: rolled back incomplete activation"); aErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(aErr))
				}
				if pErr := m.publishRestoredBindings(ctx, oldDep, state, obs, rs.Generation, rs.PrevVerifiedDeployment); pErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(pErr))
				}
				return nil
			}
		}
		reason := fmt.Sprintf("ambiguous activating op %s on startup (old: %s; new: %s)", op.OperationID, oldReason, newReason)
		_ = m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateDegraded, reason)
		return m.failClosedDegraded(ctx, reason)

	case OpStateCompensating:
		if oldMatch {
			oldBinding := bindingFromDeployment(oldDep, state)
			if vErr := m.cfg.Backend.Verify(ctx, oldBinding); vErr == nil {
				if aErr := m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateAborted, "reconciled: finished compensating op on startup"); aErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(aErr))
				}
				if pErr := m.publishRestoredBindings(ctx, oldDep, state, obs, rs.Generation, rs.PrevVerifiedDeployment); pErr != nil {
					return m.failClosedDegraded(ctx, sanitizeError(pErr))
				}
				return nil
			}
		}
		reason := "ambiguous compensating state on startup: " + oldReason
		_ = m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateDegraded, reason)
		return m.failClosedDegraded(ctx, reason)

	default:
		reason := fmt.Sprintf("unexpected committing operation state %q on startup", op.State)
		_ = m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateDegraded, reason)
		return m.failClosedDegraded(ctx, reason)
	}
}

// StartPromote validates and journals a promotion request synchronously, then executes
// preparation, verification, activation, and commit in a daemon-owned background goroutine.
func (m *LifecycleManager) StartPromote(ctx context.Context, req PromoteRequest) (*OperationRecord, error) {
	releaseTracked, err := m.beginTrackedOp()
	if err != nil {
		return nil, err
	}
	if !m.tryAcquireOpLock() {
		releaseTracked()
		return nil, ErrOperationInProgress
	}
	handedOff := false
	defer func() {
		if !handedOff {
			m.releaseOpLock()
			releaseTracked()
		}
	}()

	rs, err := m.cfg.Registry.GetRoutingState(ctx, m.target)
	if err != nil {
		return nil, err
	}
	if rs.Degraded {
		return nil, fmt.Errorf("cannot promote while target is degraded: %s", rs.DegradedReason)
	}
	if rs.CommittingOpID != "" {
		return nil, fmt.Errorf("%w: %s", ErrOperationInProgress, rs.CommittingOpID)
	}
	if rs.Generation != req.ExpectedGeneration {
		return nil, fmt.Errorf("%w: expected %d actual %d", ErrGenerationMismatch, req.ExpectedGeneration, rs.Generation)
	}

	sha, err := requireSHA256(req.ManifestSHA256, "manifest_sha256")
	if err != nil {
		return nil, err
	}

	manifestPath := strings.TrimSpace(req.ManifestPath)
	if manifestPath == "" {
		art, artErr := m.cfg.Registry.GetArtifact(ctx, sha)
		if artErr != nil || art.StagedPath == "" {
			return nil, fmt.Errorf("manifest_path is required for unstaged manifest %s", sha)
		}
		manifestPath = filepath.Join(art.StagedPath, "adapter_manifest.json")
	}

	vRes, err := VerifyBundle(manifestPath, VerifyOptions{})
	if err != nil {
		return nil, fmt.Errorf("bundle verification failed: %w", err)
	}
	if vRes.ManifestSHA256 != sha {
		return nil, fmt.Errorf("manifest SHA-256 mismatch: expected %s got %s", sha, vRes.ManifestSHA256)
	}

	state, stateErr := m.cfg.Backend.Inspect(ctx)
	if stateErr != nil {
		return nil, fmt.Errorf("failed to inspect backend before promotion: %w", stateErr)
	}
	obs, obsErr := m.cfg.Backend.Observe(ctx)
	if obsErr != nil {
		return nil, fmt.Errorf("failed to observe backend before promotion: %w", obsErr)
	}
	oldDep, err := m.cfg.Registry.GetDeployment(ctx, rs.ActiveDeploymentID)
	if err != nil {
		return nil, err
	}
	if ok, reason := observedMatchesDeployment(obs, oldDep); !ok {
		return nil, m.failClosedDegraded(ctx, "active deployment drifted before promotion: "+reason)
	}
	if err := m.cfg.Backend.Verify(ctx, bindingFromDeployment(oldDep, state)); err != nil {
		return nil, m.failClosedDegraded(ctx, "active deployment failed verification before promotion: "+sanitizeError(err))
	}
	servingTarget := m.cfg.ServingTarget
	if servingTarget.Backend == "" {
		servingTarget.Backend = state.BackendKind
	}
	if servingTarget.ServingBaseGGUFSHA256 == "" {
		servingTarget.ServingBaseGGUFSHA256 = state.BaseDigestSHA256
	}
	if servingTarget.RuntimeBuild == "" {
		servingTarget.RuntimeBuild = state.ExecutableBuild
	}
	policy := m.effectiveTrustPolicy()
	if err := CheckPromotionEligibility(vRes, PromotionCheckRequest{
		ExpectedManifestSHA256: sha,
		Target:                 servingTarget,
		TrustPolicy:            &policy,
	}); err != nil {
		return nil, fmt.Errorf("bundle is not eligible for promotion: %w", err)
	}

	staged, err := m.cfg.Staging.StageVerifiedBundle(ctx, vRes)
	if err != nil {
		return nil, fmt.Errorf("failed to stage verified bundle: %w", err)
	}

	idMap, _ := vRes.Manifest["identity"].(map[string]any)
	evMap, _ := vRes.Manifest["evaluation"].(map[string]any)
	adapterID, _ := idMap["adapter_id"].(string)
	polVer, _ := evMap["gate_policy_version"].(string)
	polDigest, _ := evMap["gate_policy_digest"].(string)
	if err := m.cfg.Registry.UpsertArtifact(ctx, ArtifactRecord{
		ManifestSHA256:    sha,
		AdapterID:         adapterID,
		Backend:           servingTarget.Backend,
		GatePolicyVersion: polVer,
		GatePolicyDigest:  polDigest,
		Outcome:           vRes.Outcome,
		StagedPath:        staged.RootDir,
	}); err != nil {
		return nil, err
	}

	opID := generateOpID("promote")
	depID := fmt.Sprintf("dep_%s_%s", sha[:12], opID[len(opID)-8:])
	baseModel := state.BaseModel
	if baseModel == "" {
		baseModel = oldDep.BaseModel
	}
	reqModel := "peso_lora_" + sha[:12]
	newDep := DeploymentRecord{
		DeploymentID:   depID,
		ArtifactSHA256: sha,
		IsBase:         false,
		BackendKind:    state.BackendKind,
		ServerIdentity: state.ServerIdentity,
		Endpoint:       state.Endpoint,
		RequestModel:   reqModel,
		BaseModel:      baseModel,
		Readiness:      "pending",
	}
	if err := m.cfg.Registry.UpsertDeployment(ctx, newDep); err != nil {
		return nil, err
	}

	op := OperationRecord{
		OperationID:        opID,
		Target:             m.target,
		OpType:             "promote",
		ExpectedGeneration: req.ExpectedGeneration,
		OldDeploymentID:    oldDep.DeploymentID,
		NewDeploymentID:    depID,
		State:              OpStateRequested,
	}
	if err := m.cfg.Registry.BeginOperation(ctx, op); err != nil {
		return nil, err
	}

	spec := DeploymentSpec{
		DeploymentID:   depID,
		ArtifactSHA256: sha,
		IsBase:         false,
		AdapterID:      adapterID,
		BaseModel:      baseModel,
		RequestModel:   reqModel,
		StagedPath:     staged.RootDir,
		GGUFPath:       staged.GGUFPath,
		PEFTDir:        filepath.Dir(staged.PEFTWeightPath),
		Scale:          1.0,
	}

	doneCh := make(chan struct{})
	m.mu.Lock()
	m.opDone[opID] = doneCh
	m.mu.Unlock()
	handedOff = true

	go m.executeOperation(op, oldDep, &newDep, state, spec, doneCh, releaseTracked)
	return &op, nil
}

// StartRollback validates and journals a rollback to prev_verified_deployment_id using
// the exact same journaled state machine as promotion.
func (m *LifecycleManager) StartRollback(ctx context.Context, req RollbackRequest) (*OperationRecord, error) {
	releaseTracked, err := m.beginTrackedOp()
	if err != nil {
		return nil, err
	}
	if !m.tryAcquireOpLock() {
		releaseTracked()
		return nil, ErrOperationInProgress
	}
	handedOff := false
	defer func() {
		if !handedOff {
			m.releaseOpLock()
			releaseTracked()
		}
	}()

	rs, err := m.cfg.Registry.GetRoutingState(ctx, m.target)
	if err != nil {
		return nil, err
	}
	if rs.Degraded {
		return nil, fmt.Errorf("cannot rollback while target is degraded: %s", rs.DegradedReason)
	}
	if rs.CommittingOpID != "" {
		return nil, fmt.Errorf("%w: %s", ErrOperationInProgress, rs.CommittingOpID)
	}
	if rs.Generation != req.ExpectedGeneration {
		return nil, fmt.Errorf("%w: expected %d actual %d", ErrGenerationMismatch, req.ExpectedGeneration, rs.Generation)
	}
	if rs.PrevVerifiedDeployment == "" {
		return nil, errors.New("no verified previous deployment available for rollback")
	}
	oldDep, err := m.cfg.Registry.GetDeployment(ctx, rs.ActiveDeploymentID)
	if err != nil {
		return nil, err
	}
	targetDep, err := m.cfg.Registry.GetDeployment(ctx, rs.PrevVerifiedDeployment)
	if err != nil {
		return nil, err
	}
	if targetDep.Quarantined {
		return nil, fmt.Errorf("rollback target deployment %q is quarantined", targetDep.DeploymentID)
	}
	state, err := m.cfg.Backend.Inspect(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to inspect backend before rollback: %w", err)
	}

	spec := DeploymentSpec{
		DeploymentID:   targetDep.DeploymentID,
		ArtifactSHA256: targetDep.ArtifactSHA256,
		IsBase:         targetDep.IsBase,
		BaseModel:      targetDep.BaseModel,
		RequestModel:   targetDep.RequestModel,
		PhysicalSlot:   targetDep.PhysicalSlot,
		Scale:          1.0,
	}
	if !targetDep.IsBase {
		if targetDep.ArtifactSHA256 == "" {
			return nil, errors.New("rollback target missing artifact_sha256")
		}
		art, artErr := m.cfg.Registry.GetArtifact(ctx, targetDep.ArtifactSHA256)
		if artErr != nil || art.StagedPath == "" {
			return nil, fmt.Errorf("rollback target staged artifact unavailable: %w", artErr)
		}
		manifestPath := filepath.Join(art.StagedPath, "adapter_manifest.json")
		vRes, vErr := VerifyBundle(manifestPath, VerifyOptions{})
		if vErr != nil {
			return nil, fmt.Errorf("rollback target bundle re-verification failed: %w", vErr)
		}
		if vRes.ManifestSHA256 != targetDep.ArtifactSHA256 {
			return nil, errors.New("rollback target manifest SHA-256 mismatch")
		}
		staged, sErr := m.cfg.Staging.StageVerifiedBundle(ctx, vRes)
		if sErr != nil {
			return nil, fmt.Errorf("rollback target staging check failed: %w", sErr)
		}
		spec.AdapterID = art.AdapterID
		spec.StagedPath = staged.RootDir
		spec.GGUFPath = staged.GGUFPath
		spec.PEFTDir = filepath.Dir(staged.PEFTWeightPath)
	}

	opID := generateOpID("rollback")
	op := OperationRecord{
		OperationID:        opID,
		Target:             m.target,
		OpType:             "rollback",
		ExpectedGeneration: req.ExpectedGeneration,
		OldDeploymentID:    oldDep.DeploymentID,
		NewDeploymentID:    targetDep.DeploymentID,
		State:              OpStateRequested,
	}
	if err := m.cfg.Registry.BeginOperation(ctx, op); err != nil {
		return nil, err
	}

	doneCh := make(chan struct{})
	m.mu.Lock()
	m.opDone[opID] = doneCh
	m.mu.Unlock()
	handedOff = true

	go m.executeOperation(op, oldDep, targetDep, state, spec, doneCh, releaseTracked)
	return &op, nil
}

func (m *LifecycleManager) executeOperation(
	op OperationRecord,
	oldDep *DeploymentRecord,
	newDep *DeploymentRecord,
	state ServerState,
	spec DeploymentSpec,
	doneCh chan struct{},
	releaseTracked func(),
) {
	defer releaseTracked()
	defer close(doneCh)
	defer m.releaseOpLock()

	ctx, cancel := context.WithTimeout(context.Background(), m.cfg.OperationTimeout)
	defer cancel()

	// Dedicated bounded cleanup context so an expired operation deadline never blocks recovery/compensation.
	newCleanupCtx := func() (context.Context, context.CancelFunc) {
		return context.WithTimeout(context.Background(), 30*time.Second)
	}

	if err := m.runCrashHook(OpStateRequested); err != nil {
		return
	}

	if err := m.cfg.Registry.TransitionOperation(ctx, op.OperationID, OpStateRequested, OpStateVerified, ""); err != nil {
		cCtx, cCancel := newCleanupCtx()
		defer cCancel()
		_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateDegraded, sanitizeError(err))
		_ = m.failClosedDegraded(cCtx, sanitizeError(err))
		return
	}
	if err := m.runCrashHook(OpStateVerified); err != nil {
		return
	}

	candidateBinding, err := m.cfg.Backend.Prepare(ctx, spec)
	if err != nil {
		cCtx, cCancel := newCleanupCtx()
		defer cCancel()
		_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateAborted, "prepare failed: "+sanitizeError(err))
		return
	}
	if candidateBinding.DeploymentID == "" {
		candidateBinding.DeploymentID = newDep.DeploymentID
	}
	if candidateBinding.BaseModel == "" {
		candidateBinding.BaseModel = newDep.BaseModel
	}
	if candidateBinding.RequestModel == "" {
		candidateBinding.RequestModel = newDep.RequestModel
	}
	if candidateBinding.ServerIdentity == "" {
		candidateBinding.ServerIdentity = state.ServerIdentity
	}
	if candidateBinding.Endpoint == "" {
		candidateBinding.Endpoint = state.Endpoint
	}
	if op.OpType == "promote" {
		if err := m.cfg.Registry.RecordPreparedBinding(ctx, newDep.DeploymentID, candidateBinding.ServerIdentity, candidateBinding.Endpoint, candidateBinding.PhysicalSlot, candidateBinding.RequestModel, "prepared"); err != nil {
			cCtx, cCancel := newCleanupCtx()
			defer cCancel()
			_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateAborted, "persist prepared binding failed: "+sanitizeError(err))
			return
		}
		newDep.ServerIdentity = candidateBinding.ServerIdentity
		newDep.Endpoint = candidateBinding.Endpoint
		newDep.PhysicalSlot = candidateBinding.PhysicalSlot
		newDep.RequestModel = candidateBinding.RequestModel
	} else {
		if err := m.cfg.Registry.UpdateDeploymentReadiness(ctx, newDep.DeploymentID, "prepared"); err != nil {
			cCtx, cCancel := newCleanupCtx()
			defer cCancel()
			_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateAborted, "update readiness failed: "+sanitizeError(err))
			return
		}
	}
	if err := m.cfg.Registry.TransitionOperation(ctx, op.OperationID, OpStateVerified, OpStatePrepared, ""); err != nil {
		cCtx, cCancel := newCleanupCtx()
		defer cCancel()
		_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateDegraded, sanitizeError(err))
		_ = m.failClosedDegraded(cCtx, sanitizeError(err))
		return
	}
	if err := m.runCrashHook(OpStatePrepared); err != nil {
		return
	}

	// Acquire admission barrier and drain old leases when backend cannot keep both resident.
	var resumeAdmission func()
	if m.cfg.Router != nil {
		resumeAdmission = m.cfg.Router.PauseAdmission()
		defer func() {
			if resumeAdmission != nil {
				resumeAdmission()
			}
		}()
		if !state.Capabilities.ConcurrentResidency || state.Capabilities.GlobalScaleSwitch {
			drainCtx, drainCancel := context.WithTimeout(ctx, m.cfg.DrainTimeout)
			drainErr := m.cfg.Router.WaitDrained(drainCtx, oldDep.DeploymentID)
			drainCancel()
			if drainErr != nil {
				cCtx, cCancel := newCleanupCtx()
				defer cCancel()
				_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateAborted, ErrDrainTimeout.Error())
				_ = m.cfg.Backend.Retire(cCtx, candidateBinding)
				return
			}
		}
	}

	if err := m.cfg.Registry.TransitionOperation(ctx, op.OperationID, OpStatePrepared, OpStateActivating, ""); err != nil {
		cCtx, cCancel := newCleanupCtx()
		defer cCancel()
		_ = m.cfg.Registry.AbortOperation(cCtx, op.OperationID, OpStateDegraded, sanitizeError(err))
		_ = m.failClosedDegraded(cCtx, sanitizeError(err))
		return
	}
	if err := m.runCrashHook("activating_before_apply"); err != nil {
		return
	}

	activateErr := m.cfg.Backend.Activate(ctx, candidateBinding)
	if err := m.runCrashHook("activating_after_apply"); err != nil {
		return
	}

	// Use a fresh bounded context for post-activation observation/verification so an expired
	// Activate deadline never prevents confirming whether the backend already applied the change.
	postCtx, postCancel := newCleanupCtx()
	defer postCancel()
	obs, obsErr := m.cfg.Backend.Observe(postCtx)
	var verifyErr error
	if activateErr == nil && obsErr == nil {
		verifyErr = m.cfg.Backend.Verify(postCtx, candidateBinding)
	}
	if activateErr != nil {
		if obsErr == nil {
			if ok, _ := observedMatchesDeployment(obs, newDep); ok {
				if vErr := m.cfg.Backend.Verify(postCtx, candidateBinding); vErr == nil {
					activateErr = nil
					verifyErr = nil
				}
			}
		}
	}

	if activateErr != nil || obsErr != nil || verifyErr != nil {
		failReason := sanitizeError(errors.Join(activateErr, obsErr, verifyErr))
		if failReason == "" {
			failReason = "activation verification failed"
		}
		m.compensateFailedActivation(postCtx, op, oldDep, newDep, state, failReason)
		return
	}

	if ok, reason := observedMatchesDeployment(obs, newDep); !ok {
		m.compensateFailedActivation(postCtx, op, oldDep, newDep, state, "post-activate observation mismatch: "+reason)
		return
	}

	// Build PrimaryBinding BEFORE committing DB pointers so publish cannot fail after commit.
	nextPB, pbErr := m.buildPrimaryBinding(newDep, candidateBinding, op.ExpectedGeneration+1)
	if pbErr != nil {
		m.compensateFailedActivation(postCtx, op, oldDep, newDep, state, sanitizeError(pbErr))
		return
	}

	committed, err := m.cfg.Registry.CommitOperation(postCtx, op.OperationID)
	if err != nil {
		m.compensateFailedActivation(postCtx, op, oldDep, newDep, state, "commit failed: "+sanitizeError(err))
		return
	}
	_ = m.cfg.Registry.UpdateDeploymentReadiness(postCtx, newDep.DeploymentID, "ready")
	if err := m.runCrashHook("committed_before_publish"); err != nil {
		return
	}
	if nextPB.Generation != committed.Generation {
		cloned := *nextPB
		cloned.Generation = committed.Generation
		nextPB = &cloned
	}
	if m.cfg.Router != nil {
		m.cfg.Router.SwapPrimaryBinding(nextPB)
		if !state.Capabilities.ConcurrentResidency || state.Capabilities.GlobalScaleSwitch {
			if !m.cfg.Router.UnregisterRetainedBinding(oldDep.DeploymentID) {
				_ = m.failClosedDegraded(postCtx, "failed to unregister drained non-concurrent deployment")
				return
			}
		}
		resumeAdmission()
		resumeAdmission = nil
	}
	if err := m.runCrashHook(OpStateCommitted); err != nil {
		return
	}
}

func (m *LifecycleManager) compensateFailedActivation(
	ctx context.Context,
	op OperationRecord,
	oldDep *DeploymentRecord,
	newDep *DeploymentRecord,
	state ServerState,
	failReason string,
) {
	if err := m.cfg.Registry.TransitionOperation(ctx, op.OperationID, OpStateActivating, OpStateCompensating, failReason); err != nil {
		_ = m.failClosedDegraded(ctx, "failed entering compensating state: "+sanitizeError(err))
		return
	}
	if err := m.runCrashHook(OpStateCompensating); err != nil {
		return
	}
	if !newDep.IsBase {
		_ = m.cfg.Registry.MarkDeploymentQuarantined(ctx, newDep.DeploymentID)
	}
	oldBinding := bindingFromDeployment(oldDep, state)
	compErr := m.cfg.Backend.Activate(ctx, oldBinding)
	obs, obsErr := m.cfg.Backend.Observe(ctx)
	var vErr error
	if compErr == nil && obsErr == nil {
		if ok, reason := observedMatchesDeployment(obs, oldDep); !ok {
			compErr = fmt.Errorf("compensation readback mismatch: %s", reason)
		} else {
			vErr = m.cfg.Backend.Verify(ctx, oldBinding)
		}
	}
	if compErr != nil || obsErr != nil || vErr != nil {
		reason := "compensation failed: " + sanitizeError(errors.Join(compErr, obsErr, vErr))
		_ = m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateDegraded, reason)
		_ = m.failClosedDegraded(ctx, reason)
		return
	}
	if err := m.cfg.Registry.AbortOperation(ctx, op.OperationID, OpStateAborted, failReason); err != nil {
		_ = m.failClosedDegraded(ctx, "failed closing aborted op: "+sanitizeError(err))
	}
}

// WaitOperation blocks until opID finishes or ctx is canceled.
func (m *LifecycleManager) WaitOperation(ctx context.Context, opID string) (*OperationRecord, error) {
	m.mu.Lock()
	ch, ok := m.opDone[opID]
	m.mu.Unlock()
	if ok {
		select {
		case <-ch:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return m.cfg.Registry.GetOperation(ctx, opID)
}

// GetOperation returns the persisted state of opID. While the daemon-owned goroutine
// for opID is still finalizing post-commit publication and releasing opLock, terminal DB
// states are masked so polling clients do not observe completion prematurely.
func (m *LifecycleManager) GetOperation(ctx context.Context, opID string) (*OperationRecord, error) {
	op, err := m.cfg.Registry.GetOperation(ctx, opID)
	if err != nil || op == nil {
		return op, err
	}
	m.mu.Lock()
	ch, ok := m.opDone[opID]
	m.mu.Unlock()
	if ok {
		select {
		case <-ch:
		default:
			switch op.State {
			case OpStateCommitted:
				masked := *op
				masked.State = OpStateActivating
				return &masked, nil
			case OpStateAborted, OpStateDegraded:
				masked := *op
				masked.State = OpStateCompensating
				return &masked, nil
			}
		}
	}
	return op, nil
}

// Status returns the current target routing state and inspected backend state.
func (m *LifecycleManager) Status(ctx context.Context) (*LifecycleStatus, error) {
	rs, err := m.cfg.Registry.GetRoutingState(ctx, m.target)
	if err != nil {
		return nil, err
	}
	st := &LifecycleStatus{
		Target:                 rs.Target,
		Generation:             rs.Generation,
		ActiveDeploymentID:     rs.ActiveDeploymentID,
		PrevVerifiedDeployment: rs.PrevVerifiedDeployment,
		CommittingOpID:         rs.CommittingOpID,
		Degraded:               rs.Degraded,
		DegradedReason:         rs.DegradedReason,
	}
	if dep, err := m.cfg.Registry.GetDeployment(ctx, rs.ActiveDeploymentID); err == nil {
		st.ActiveArtifactSHA256 = dep.ArtifactSHA256
		st.ActiveRequestModel = dep.RequestModel
		st.ActiveIsBase = dep.IsBase
	}
	if m.cfg.Router != nil {
		st.LeasedDeployments = m.cfg.Router.ActiveLeasedDeployments()
	}
	if m.cfg.Backend != nil {
		if bState, bErr := m.cfg.Backend.Inspect(ctx); bErr == nil {
			st.Backend = &BackendStatusSummary{
				BackendKind:    bState.BackendKind,
				ServerIdentity: bState.ServerIdentity,
				BaseModel:      bState.BaseModel,
				Healthy:        bState.Healthy,
				Capabilities:   bState.Capabilities,
			}
		}
	}
	return st, nil
}

// History returns recent operations and append-only audit log entries for the target.
func (m *LifecycleManager) History(ctx context.Context, limit int) (*LifecycleHistory, error) {
	ops, err := m.cfg.Registry.ListOperations(ctx, m.target, limit)
	if err != nil {
		return nil, err
	}
	audit, err := m.cfg.Registry.ListAuditLog(ctx, m.target, limit)
	if err != nil {
		return nil, err
	}
	return &LifecycleHistory{
		Target:     m.target,
		Operations: ops,
		AuditLog:   audit,
	}, nil
}

// GarbageCollect removes unreferenced staged bundles under the exclusive daemon opLock.
func (m *LifecycleManager) GarbageCollect(ctx context.Context) ([]string, error) {
	releaseTracked, err := m.beginTrackedOp()
	if err != nil {
		return nil, err
	}
	defer releaseTracked()

	if !m.tryAcquireOpLock() {
		return nil, ErrOperationInProgress
	}
	defer m.releaseOpLock()

	var leased []string
	if m.cfg.Router != nil {
		leased = append(leased, m.cfg.Router.ActiveLeasedDeployments()...)
	}
	if m.cfg.ActiveRunsProvider != nil {
		pinned, err := m.cfg.ActiveRunsProvider(ctx)
		if err != nil {
			return nil, fmt.Errorf("failed to query active FSM pinned deployments: %w", err)
		}
		leased = append(leased, pinned...)
	}
	protected, err := m.cfg.Registry.ProtectedArtifactSHAs(ctx, leased)
	if err != nil {
		return nil, err
	}
	return m.cfg.Staging.GarbageCollect(ctx, protected)
}
