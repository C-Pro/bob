package llm

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"bob/internal/config"

	openai "github.com/sashabaranov/go-openai"
)

const (
	TierPrimary = config.Tier1
	TierTeacher = config.Tier2
	TierAuto    = config.TierAuto

	SensitivityPublic   = "public"
	SensitivityPrivate  = "private"
	SensitivityInternal = "internal"
	SensitivityUnknown  = "unknown"

	RouteOutcomeSucceeded   = "succeeded"
	RouteOutcomeFailed      = "failed"
	RouteOutcomeDenied      = "denied"
	RouteOutcomeUnavailable = "unavailable"
)

var (
	// ErrRouteDenied indicates routing policy or privacy gating rejected the requested tier.
	ErrRouteDenied = errors.New("model route denied by policy or privacy gate")
	// ErrTeacherUnavailable indicates the requested Tier 2 teacher backend is not configured.
	ErrTeacherUnavailable = errors.New("tier2 teacher backend is unavailable")
	// ErrExhaustedRetryableProvider indicates a provider failed after exhausting retryable transport/provider retries.
	ErrExhaustedRetryableProvider = errors.New("provider exhausted retryable errors")
	// ErrPrimaryDegraded indicates the primary routing target is fail-closed degraded and blocks new/affected primary traffic.
	ErrPrimaryDegraded = errors.New("primary adapter routing is degraded")
	// ErrDeploymentUnavailable indicates a run's pinned deployment is not locally available on this host.
	ErrDeploymentUnavailable = errors.New("pinned deployment is unavailable")
)

const unmanagedLeaseKey = "__unmanaged__"

// PrimaryBinding is an immutable snapshot of the active (or retained) primary serving target.
type PrimaryBinding struct {
	Client         *Client
	BaseModel      string
	RequestModel   string
	AdapterID      string
	ManifestSHA256 string
	DeploymentID   string
	Generation     uint64
	Degraded       bool
	DegradedReason string
}

func (b *PrimaryBinding) wireModel() string {
	if b == nil {
		return ""
	}
	if m := strings.TrimSpace(b.RequestModel); m != "" {
		return m
	}
	return strings.TrimSpace(b.BaseModel)
}

func (b *PrimaryBinding) leaseKey() string {
	if b == nil || b.DeploymentID == "" {
		return unmanagedLeaseKey
	}
	return b.DeploymentID
}

// PrimaryLease pins a single dispatch or run to an immutable PrimaryBinding snapshot.
type PrimaryLease struct {
	router   *Router
	binding  *PrimaryBinding
	key      string
	released atomic.Bool
}

// Binding returns the immutable PrimaryBinding held by this lease.
func (l *PrimaryLease) Binding() *PrimaryBinding {
	if l == nil {
		return nil
	}
	return l.binding
}

// Release releases the lease idempotently.
func (l *PrimaryLease) Release() {
	if l == nil || l.router == nil {
		return
	}
	if !l.released.CompareAndSwap(false, true) {
		return
	}
	l.router.releaseLeaseKey(l.key)
}

type primaryLeaseContextKey struct{}

// WithPrimaryLease pins a PrimaryLease into ctx for downstream router dispatches.
func WithPrimaryLease(ctx context.Context, lease *PrimaryLease) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, primaryLeaseContextKey{}, lease)
}

// PrimaryLeaseFromContext returns the pinned PrimaryLease from ctx, if any.
func PrimaryLeaseFromContext(ctx context.Context) *PrimaryLease {
	if ctx == nil {
		return nil
	}
	lease, _ := ctx.Value(primaryLeaseContextKey{}).(*PrimaryLease)
	return lease
}

// RouteRequest captures typed routing intent, runtime state, and privacy context for one dispatch.
type RouteRequest struct {
	RequestedTier           string
	ActiveTier              string
	TargetTier              string
	Phase                   string
	Reason                  string
	FrontendID              string
	IsDM                    bool
	PrivacySensitivity      string
	CLIExplicitTier2        bool
	AuthorizedTeacherOrigin string
	IsCompaction            bool
	PinnedDeploymentID      string
}

// RouteDecision captures the auditable outcome of a single routing evaluation and dispatch.
type RouteDecision struct {
	FromTier        string
	TargetTier      string
	SelectedTier    string
	Model           string
	AdapterID       string
	DeploymentID    string
	ManifestSHA256  string
	Generation      uint64
	TeacherOrigin   string
	Reason          string
	Outcome         string
	ErrorClass      string
	AttemptedRemote bool
	Blocked         bool
	LatencyMS       int64
}

// RoutedClient executes one logical provider dispatch with explicit tier routing and privacy enforcement.
type RoutedClient interface {
	CreateRoutedChatCompletion(
		ctx context.Context,
		req openai.ChatCompletionRequest,
		route RouteRequest,
	) (*openai.ChatCompletionResponse, RouteDecision, error)
}

// RouteObserverFunc receives the RouteDecision produced by each logical dispatch attempt.
type RouteObserverFunc func(ctx context.Context, phase string, attempt int, decision RouteDecision, resp *openai.ChatCompletionResponse, err error)

// VolatileRouteHooks carries optional callbacks for routed volatile tool loops.
type VolatileRouteHooks struct {
	OnDecision     RouteObserverFunc
	OnToolExecuted func(ctx context.Context, toolName string, result string, execErr error) (promotePrivate bool)
}

// Router wraps primary (Tier 1) and optional teacher (Tier 2) LLM clients without embedding *Client,
// enforcing override precedence and strict privacy gating on every logical dispatch.
type Router struct {
	primaryBinding   atomic.Pointer[PrimaryBinding]
	degraded         atomic.Bool
	degradedReason   string
	leaseMu          sync.Mutex
	leaseCond        *sync.Cond
	activeLeases     map[string]int64
	retainedBindings map[string]*PrimaryBinding
	admissionPaused  bool
	admissionCh      chan struct{}

	teacher         *Client
	primaryOrigin   string
	teacherModel    string
	teacherOrigin   string
	mode            string
	allowPrivate    bool
	escalateOnStall bool
}

// NewRouter builds a Router from explicit primary and optional teacher clients.
func NewRouter(cfg *config.Config, primary *Client, teacher *Client) (*Router, error) {
	if primary == nil {
		return nil, errors.New("primary LLM client is required")
	}
	mode := config.DefaultRouterMode
	var (
		primaryModel     string
		primaryAdapterID string
		primaryOrigin    string
		teacherModel     string
		teacherOrigin    string
		allowPrivate     bool
		escalateOnStall  bool
	)
	if cfg != nil {
		rawMode := strings.ToLower(strings.TrimSpace(cfg.RouterMode))
		if rawMode != "" {
			if err := config.ValidateRouterMode(rawMode); err != nil {
				return nil, err
			}
			mode = rawMode
		}
		allowPrivate = cfg.RouterAllowPrivate
		escalateOnStall = cfg.RouterEscalateOnStall
		primaryModel = strings.TrimSpace(cfg.OpenAIModel)
		if primaryModel == "" {
			primaryModel = strings.TrimSpace(cfg.GeminiModel)
		}
		primaryAdapterID = strings.TrimSpace(cfg.LLMAdapterID)
		primaryBase := strings.TrimSpace(cfg.OpenAIBaseURL)
		if primaryBase == "" {
			primaryBase = strings.TrimSpace(cfg.GeminiBaseURL)
		}
		if primaryBase != "" {
			if orig, err := config.NormalizeOrigin(primaryBase); err == nil {
				primaryOrigin = orig
			}
		}
		if teacher != nil {
			teacherModel = strings.TrimSpace(cfg.TeacherModel)
			if teacher.baseURL != "" {
				orig, err := config.NormalizeOrigin(teacher.baseURL)
				if err != nil {
					return nil, fmt.Errorf("invalid teacher client base URL origin: %w", err)
				}
				teacherOrigin = orig
			}
			cfgTeacherBase := strings.TrimSpace(cfg.TeacherBaseURL)
			if cfgTeacherBase == "" {
				cfgTeacherBase = primaryBase
			}
			if cfgTeacherBase != "" && teacherOrigin != "" {
				same, err := config.SameOrigin(cfgTeacherBase, teacher.baseURL)
				if err != nil || !same {
					return nil, errors.New("injected teacher client origin does not match configured teacher base URL")
				}
			} else if cfgTeacherBase != "" && teacherOrigin == "" {
				if orig, err := config.NormalizeOrigin(cfgTeacherBase); err == nil {
					teacherOrigin = orig
				}
			}
		}
	}
	if primaryModel == "" && primary.cfg != nil {
		primaryModel = strings.TrimSpace(primary.cfg.OpenAIModel)
	}
	if primaryOrigin == "" && primary.baseURL != "" {
		if orig, err := config.NormalizeOrigin(primary.baseURL); err == nil {
			primaryOrigin = orig
		}
	}
	if teacher != nil {
		if teacherModel == "" && teacher.cfg != nil {
			teacherModel = strings.TrimSpace(teacher.cfg.OpenAIModel)
		}
		if teacherOrigin == "" && teacher.baseURL != "" {
			if orig, err := config.NormalizeOrigin(teacher.baseURL); err == nil {
				teacherOrigin = orig
			}
		}
	}

	r := &Router{
		activeLeases:     make(map[string]int64),
		retainedBindings: make(map[string]*PrimaryBinding),
		teacher:          teacher,
		primaryOrigin:    primaryOrigin,
		teacherModel:     teacherModel,
		teacherOrigin:    teacherOrigin,
		mode:             mode,
		allowPrivate:     allowPrivate,
		escalateOnStall:  escalateOnStall,
	}
	r.leaseCond = sync.NewCond(&r.leaseMu)
	r.primaryBinding.Store(&PrimaryBinding{
		Client:       primary,
		BaseModel:    primaryModel,
		RequestModel: primaryModel,
		AdapterID:    primaryAdapterID,
	})
	return r, nil
}

// NewRouterFromConfig builds a Router using cfg and constructs an isolated teacher client when configured.
func NewRouterFromConfig(cfg *config.Config, primary *Client, httpClient *http.Client) (*Router, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}
	var teacher *Client
	if cfg.TeacherConfigured() {
		var err error
		teacher, _, err = NewTeacherClient(cfg, httpClient)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize teacher client: %w", err)
		}
	}
	return NewRouter(cfg, primary, teacher)
}

func (r *Router) Mode() string {
	if r == nil {
		return config.DefaultRouterMode
	}
	return r.mode
}

func (r *Router) AllowPrivate() bool {
	return r != nil && r.allowPrivate
}

func (r *Router) EscalateOnStall() bool {
	return r != nil && r.escalateOnStall
}

// CurrentPrimaryBinding returns the currently active immutable PrimaryBinding snapshot.
func (r *Router) CurrentPrimaryBinding() *PrimaryBinding {
	if r == nil {
		return nil
	}
	return r.primaryBinding.Load()
}

// SwapPrimaryBinding atomically publishes next as the active primary binding, retaining both
// the previous and new bindings when they carry non-empty DeploymentIDs.
func (r *Router) SwapPrimaryBinding(next *PrimaryBinding) *PrimaryBinding {
	if r == nil || next == nil {
		return nil
	}
	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	prev := r.primaryBinding.Load()
	if prev != nil && prev.DeploymentID != "" {
		r.retainedBindings[prev.DeploymentID] = prev
	}
	if next.DeploymentID != "" {
		r.retainedBindings[next.DeploymentID] = next
	}
	r.degraded.Store(next.Degraded)
	if next.Degraded {
		r.degradedReason = strings.TrimSpace(next.DegradedReason)
	} else {
		r.degradedReason = ""
	}
	r.primaryBinding.Store(next)
	return prev
}

// SetPrimaryDegraded atomically latches target-level degraded state blocking active, retained, and already-leased primary traffic.
func (r *Router) SetPrimaryDegraded(reason string) {
	if r == nil {
		return
	}
	clean := strings.TrimSpace(reason)
	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	cur := r.primaryBinding.Load()
	var next PrimaryBinding
	if cur != nil {
		next = *cur
	}
	next.Degraded = true
	next.DegradedReason = clean
	r.degraded.Store(true)
	r.degradedReason = clean
	r.primaryBinding.Store(&next)
}

// IsPrimaryDegraded reports whether the router is currently latched into fail-closed degraded mode.
func (r *Router) IsPrimaryDegraded() bool {
	return r != nil && r.degraded.Load()
}

// RegisterRetainedBinding registers a non-active deployment binding so pinned runs can resolve it.
func (r *Router) RegisterRetainedBinding(b *PrimaryBinding) {
	if r == nil || b == nil || b.DeploymentID == "" {
		return
	}
	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	r.retainedBindings[b.DeploymentID] = b
}

// UnregisterRetainedBinding removes a retained binding only if it is not active and has zero leases.
func (r *Router) UnregisterRetainedBinding(deploymentID string) bool {
	if r == nil || deploymentID == "" {
		return false
	}
	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	cur := r.primaryBinding.Load()
	if cur != nil && cur.DeploymentID == deploymentID {
		return false
	}
	if r.activeLeases[deploymentID] > 0 {
		return false
	}
	delete(r.retainedBindings, deploymentID)
	return true
}

func (r *Router) resolvePrimaryBindingLocked(pinnedDeploymentID string) (*PrimaryBinding, error) {
	if r.degraded.Load() {
		return nil, ErrPrimaryDegraded
	}
	active := r.primaryBinding.Load()
	if pinnedDeploymentID == "" {
		if active == nil || active.Client == nil || active.Degraded {
			return nil, ErrPrimaryDegraded
		}
		return active, nil
	}
	if active != nil && active.DeploymentID == pinnedDeploymentID {
		if active.Degraded {
			return nil, ErrPrimaryDegraded
		}
		if active.Client == nil {
			return nil, fmt.Errorf("%w: %s", ErrDeploymentUnavailable, pinnedDeploymentID)
		}
		return active, nil
	}
	ret, ok := r.retainedBindings[pinnedDeploymentID]
	if !ok || ret == nil || ret.Client == nil {
		return nil, fmt.Errorf("%w: %s", ErrDeploymentUnavailable, pinnedDeploymentID)
	}
	if ret.Degraded {
		return nil, ErrPrimaryDegraded
	}
	return ret, nil
}

func (r *Router) resolvePrimaryBinding(pinnedDeploymentID string) (*PrimaryBinding, error) {
	if r == nil || r.degraded.Load() {
		return nil, ErrPrimaryDegraded
	}
	if pinnedDeploymentID == "" {
		active := r.primaryBinding.Load()
		if active == nil || active.Client == nil || active.Degraded {
			return nil, ErrPrimaryDegraded
		}
		return active, nil
	}
	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	return r.resolvePrimaryBindingLocked(pinnedDeploymentID)
}

func (r *Router) releaseLeaseKey(key string) {
	r.leaseMu.Lock()
	if r.activeLeases[key] <= 1 {
		delete(r.activeLeases, key)
	} else {
		r.activeLeases[key]--
	}
	r.leaseCond.Broadcast()
	r.leaseMu.Unlock()
}

// AcquirePrimaryLease acquires a refcounted lease on the active binding (when pinnedDeploymentID is empty)
// or on the exact pinned deployment (returning ErrDeploymentUnavailable if absent).
func (r *Router) AcquirePrimaryLease(ctx context.Context, pinnedDeploymentID string) (*PrimaryLease, error) {
	if r == nil {
		return nil, ErrPrimaryDegraded
	}
	if ctx == nil {
		ctx = context.Background()
	}
	for {
		r.leaseMu.Lock()
		if r.admissionPaused {
			ch := r.admissionCh
			r.leaseMu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		b, err := r.resolvePrimaryBindingLocked(pinnedDeploymentID)
		if err != nil {
			r.leaseMu.Unlock()
			return nil, err
		}
		key := b.leaseKey()
		r.activeLeases[key]++
		r.leaseMu.Unlock()
		return &PrimaryLease{
			router:  r,
			binding: b,
			key:     key,
		}, nil
	}
}

// PauseAdmission blocks new unpinned primary lease acquisitions until the returned resume func is called.
func (r *Router) PauseAdmission() func() {
	if r == nil {
		return func() {}
	}
	r.leaseMu.Lock()
	if r.admissionPaused {
		ch := r.admissionCh
		r.leaseMu.Unlock()
		var once sync.Once
		return func() {
			once.Do(func() {
				r.leaseMu.Lock()
				if r.admissionPaused && r.admissionCh == ch {
					r.admissionPaused = false
					close(r.admissionCh)
					r.admissionCh = nil
				}
				r.leaseMu.Unlock()
			})
		}
	}
	ch := make(chan struct{})
	r.admissionPaused = true
	r.admissionCh = ch
	r.leaseMu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			r.leaseMu.Lock()
			if r.admissionPaused && r.admissionCh == ch {
				r.admissionPaused = false
				close(r.admissionCh)
				r.admissionCh = nil
			}
			r.leaseMu.Unlock()
		})
	}
}

// WaitDrained blocks until active leases for deploymentID (or all leases when empty) reach zero or ctx is canceled.
func (r *Router) WaitDrained(ctx context.Context, deploymentID string) error {
	if r == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	done := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		r.leaseMu.Lock()
		r.leaseCond.Broadcast()
		r.leaseMu.Unlock()
	})
	defer stop()
	defer close(done)

	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if deploymentID == "" {
			if len(r.activeLeases) == 0 {
				return nil
			}
		} else {
			if r.activeLeases[deploymentID] == 0 {
				return nil
			}
		}
		r.leaseCond.Wait()
	}
}

// ActiveLeasedDeployments returns sorted non-empty deployment IDs holding at least one active lease.
func (r *Router) ActiveLeasedDeployments() []string {
	if r == nil {
		return nil
	}
	r.leaseMu.Lock()
	defer r.leaseMu.Unlock()
	out := make([]string, 0, len(r.activeLeases))
	for k, v := range r.activeLeases {
		if v > 0 && k != "" && k != unmanagedLeaseKey {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

func (r *Router) PrimaryModel() string {
	b := r.CurrentPrimaryBinding()
	if b == nil {
		return ""
	}
	return b.wireModel()
}

func (r *Router) PrimaryBaseModel() string {
	b := r.CurrentPrimaryBinding()
	if b == nil {
		return ""
	}
	return b.BaseModel
}

func (r *Router) PrimaryAdapterID() string {
	b := r.CurrentPrimaryBinding()
	if b == nil {
		return ""
	}
	return b.AdapterID
}

func (r *Router) TeacherModel() string {
	if r == nil {
		return ""
	}
	return r.teacherModel
}

func (r *Router) TeacherOrigin() string {
	if r == nil {
		return ""
	}
	return r.teacherOrigin
}

func (r *Router) TeacherConfigured() bool {
	return r != nil && r.teacher != nil && r.teacherModel != ""
}

func normalizeTierToken(raw string) string {
	return strings.ToLower(strings.TrimSpace(raw))
}

func isKnownFrontend(frontendID string) bool {
	switch frontendID {
	case "besedka", "cli":
		return true
	default:
		return false
	}
}

func normalizeSensitivity(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case SensitivityPublic:
		return SensitivityPublic
	case SensitivityPrivate:
		return SensitivityPrivate
	case SensitivityInternal:
		return SensitivityInternal
	default:
		return SensitivityUnknown
	}
}

// EvaluateRoute evaluates override precedence, teacher availability, and privacy gating
// without issuing any network call.
func (r *Router) EvaluateRoute(route RouteRequest) (RouteDecision, error) {
	requested := normalizeTierToken(route.RequestedTier)
	active := normalizeTierToken(route.ActiveTier)
	target := normalizeTierToken(route.TargetTier)
	reason := strings.TrimSpace(route.Reason)
	if reason == "" {
		reason = "default"
	}

	// Determine effective target tier from override precedence matrix.
	switch requested {
	case "", TierAuto:
		if target == "" {
			if active == TierTeacher {
				target = TierTeacher
			} else {
				target = TierPrimary
			}
		}
	case TierPrimary:
		if target == TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "pinned_tier1",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: run is pinned to tier1", ErrRouteDenied)
		}
		target = TierPrimary
	case TierTeacher:
		if target == "" {
			target = TierTeacher
		} else if target == TierPrimary && !route.IsCompaction {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierPrimary,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "conflicting_target_tier",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: explicit tier2 request conflicts with target tier1", ErrRouteDenied)
		}
	default:
		return RouteDecision{
			FromTier:   active,
			TargetTier: target,
			Reason:     "invalid_tier",
			Outcome:    RouteOutcomeDenied,
			ErrorClass: "route_denied",
			Blocked:    true,
		}, fmt.Errorf("%w: unknown requested tier %q", ErrRouteDenied, route.RequestedTier)
	}

	// Compaction stays pinned to primary by default, even after an actor escalation.
	if route.IsCompaction {
		if normalizeTierToken(route.TargetTier) == TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "compaction_pinned_tier1",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: compaction is pinned to tier1", ErrRouteDenied)
		}
		return r.evaluatePrimaryBinding(active, route.PinnedDeploymentID, "compaction_pinned_tier1")
	}

	if target == TierPrimary {
		return r.evaluatePrimaryBinding(active, route.PinnedDeploymentID, reason)
	}

	if target != TierTeacher {
		return RouteDecision{
			FromTier:   active,
			TargetTier: target,
			Reason:     "invalid_target_tier",
			Outcome:    RouteOutcomeDenied,
			ErrorClass: "route_denied",
			Blocked:    true,
		}, fmt.Errorf("%w: unknown target tier %q", ErrRouteDenied, route.TargetTier)
	}

	// Mode gate for any Tier 2 dispatch.
	switch r.mode {
	case config.RouterModeOff:
		return RouteDecision{
			FromTier:      active,
			TargetTier:    TierTeacher,
			TeacherOrigin: r.teacherOrigin,
			Reason:        "mode_off",
			Outcome:       RouteOutcomeDenied,
			ErrorClass:    "route_denied",
			Blocked:       true,
		}, fmt.Errorf("%w: router.mode is off", ErrRouteDenied)
	case config.RouterModeExplicit:
		if requested != TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "mode_explicit_requires_override",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: router.mode is explicit; automatic tier2 escalation is disabled", ErrRouteDenied)
		}
	case config.RouterModeAuto:
		// Eligible unless pinned to tier1 (handled above).
	default:
		return RouteDecision{
			FromTier:      active,
			TargetTier:    TierTeacher,
			TeacherOrigin: r.teacherOrigin,
			Reason:        "invalid_mode",
			Outcome:       RouteOutcomeDenied,
			ErrorClass:    "route_denied",
			Blocked:       true,
		}, fmt.Errorf("%w: invalid router mode %q", ErrRouteDenied, r.mode)
	}

	// Availability gate.
	if !r.TeacherConfigured() {
		return RouteDecision{
			FromTier:      active,
			TargetTier:    TierTeacher,
			TeacherOrigin: r.teacherOrigin,
			Reason:        "teacher_unavailable",
			Outcome:       RouteOutcomeUnavailable,
			ErrorClass:    "teacher_unavailable",
			Blocked:       true,
		}, ErrTeacherUnavailable
	}

	// Privacy gate.
	frontendID := strings.ToLower(strings.TrimSpace(route.FrontendID))
	if route.CLIExplicitTier2 {
		if requested != TierTeacher {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "untrusted_explicit_override",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: CLIExplicitTier2 requires explicit requested tier2", ErrRouteDenied)
		}
		if frontendID != "cli" {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "untrusted_explicit_override",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: explicit CLI tier2 override is only valid for frontend 'cli'", ErrRouteDenied)
		}
		if r.teacherOrigin == "" {
			return RouteDecision{
				FromTier:   active,
				TargetTier: TierTeacher,
				Reason:     "teacher_origin_unknown",
				Outcome:    RouteOutcomeDenied,
				ErrorClass: "route_denied",
				Blocked:    true,
			}, fmt.Errorf("%w: teacher origin is unknown", ErrRouteDenied)
		}
		authOrigin := strings.TrimSpace(route.AuthorizedTeacherOrigin)
		if authOrigin == "" || authOrigin != r.teacherOrigin {
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        "authorized_origin_mismatch",
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: authorized teacher origin missing or changed", ErrRouteDenied)
		}
	} else {
		if frontendID == "" || !isKnownFrontend(frontendID) {
			denyReason := "missing_frontend_provenance"
			if frontendID != "" {
				denyReason = "unknown_frontend_provenance"
			}
			return RouteDecision{
				FromTier:      active,
				TargetTier:    TierTeacher,
				TeacherOrigin: r.teacherOrigin,
				Reason:        denyReason,
				Outcome:       RouteOutcomeDenied,
				ErrorClass:    "route_denied",
				Blocked:       true,
			}, fmt.Errorf("%w: untrusted or missing frontend provenance for tier2 dispatch", ErrRouteDenied)
		}
		sensitivity := normalizeSensitivity(route.PrivacySensitivity)
		if route.IsDM || sensitivity != SensitivityPublic {
			if !r.allowPrivate {
				denyReason := "privacy_denied"
				if sensitivity == SensitivityUnknown {
					denyReason = "privacy_unknown"
				}
				return RouteDecision{
					FromTier:      active,
					TargetTier:    TierTeacher,
					TeacherOrigin: r.teacherOrigin,
					Reason:        denyReason,
					Outcome:       RouteOutcomeDenied,
					ErrorClass:    "route_denied",
					Blocked:       true,
				}, fmt.Errorf("%w: tier2 blocked for %s context without router.allow_private", ErrRouteDenied, sensitivity)
			}
		}
	}

	return RouteDecision{
		FromTier:      active,
		TargetTier:    TierTeacher,
		SelectedTier:  TierTeacher,
		Model:         r.teacherModel,
		TeacherOrigin: r.teacherOrigin,
		Reason:        reason,
	}, nil
}

func (r *Router) evaluatePrimaryBinding(fromTier, pinnedDeploymentID, reason string) (RouteDecision, error) {
	resolved, err := r.resolvePrimaryBinding(pinnedDeploymentID)
	if err != nil {
		errClass := "primary_degraded"
		errReason := "primary_degraded"
		if errors.Is(err, ErrDeploymentUnavailable) {
			errClass = "deployment_unavailable"
			errReason = "deployment_unavailable"
		}
		return RouteDecision{
			FromTier:     fromTier,
			TargetTier:   TierPrimary,
			Reason:       errReason,
			Outcome:      RouteOutcomeUnavailable,
			ErrorClass:   errClass,
			Blocked:      true,
			DeploymentID: pinnedDeploymentID,
		}, err
	}
	return RouteDecision{
		FromTier:       fromTier,
		TargetTier:     TierPrimary,
		SelectedTier:   TierPrimary,
		Model:          resolved.wireModel(),
		AdapterID:      resolved.AdapterID,
		DeploymentID:   resolved.DeploymentID,
		ManifestSHA256: resolved.ManifestSHA256,
		Generation:     resolved.Generation,
		Reason:         reason,
	}, nil
}

func classifyProviderError(ctx context.Context, err error) (errorClass string, exhaustedRetryable bool) {
	if err == nil {
		return "", false
	}
	if ctx != nil && ctx.Err() != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return "context_deadline", false
		}
		return "context_canceled", false
	}
	if errors.Is(err, context.Canceled) {
		return "context_canceled", false
	}
	if errors.Is(err, ErrNoChoices) {
		return "empty_choices", false
	}
	var te *TimeoutError
	if errors.As(err, &te) {
		return "timeout", true
	}
	var apiErr *openai.APIError
	if errors.As(err, &apiErr) {
		if apiErr.HTTPStatusCode == http.StatusTooManyRequests {
			return "http_429", true
		}
		if apiErr.HTTPStatusCode >= 500 {
			return "http_5xx", true
		}
		if apiErr.HTTPStatusCode >= 400 {
			return "http_4xx", false
		}
	}
	var reqErr *openai.RequestError
	if errors.As(err, &reqErr) {
		if reqErr.HTTPStatusCode == http.StatusTooManyRequests {
			return "http_429", true
		}
		if reqErr.HTTPStatusCode >= 500 {
			return "http_5xx", true
		}
		if reqErr.HTTPStatusCode >= 400 {
			return "http_4xx", false
		}
	}
	if errors.Is(err, ErrCrossOriginRedirect) {
		return "redirect_refused", false
	}
	var unknownAuthErr x509.UnknownAuthorityError
	var certInvalidErr x509.CertificateInvalidError
	var hostnameErr x509.HostnameError
	var sysRootsErr x509.SystemRootsError
	var tlsRecordErr tls.RecordHeaderError
	if errors.As(err, &unknownAuthErr) ||
		errors.As(err, &certInvalidErr) ||
		errors.As(err, &hostnameErr) ||
		errors.As(err, &sysRootsErr) ||
		errors.As(err, &tlsRecordErr) {
		return "tls_error", false
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		if urlErr.Timeout() {
			return "timeout", true
		}
		if errors.Is(urlErr.Err, io.EOF) || errors.Is(urlErr.Err, io.ErrUnexpectedEOF) {
			return "transport_error", true
		}
		var opErr *net.OpError
		if errors.As(urlErr.Err, &opErr) {
			return "transport_error", true
		}
		return "provider_error", false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return "transport_error", true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return "timeout", true
	}
	return "provider_error", false
}

// CreateRoutedChatCompletion executes one logical provider dispatch and always returns a populated RouteDecision.
func (r *Router) CreateRoutedChatCompletion(
	ctx context.Context,
	req openai.ChatCompletionRequest,
	route RouteRequest,
) (*openai.ChatCompletionResponse, RouteDecision, error) {
	if r == nil || r.CurrentPrimaryBinding() == nil {
		return nil, RouteDecision{
			TargetTier: normalizeTierToken(route.TargetTier),
			Reason:     "router_uninitialized",
			Outcome:    RouteOutcomeUnavailable,
			ErrorClass: "router_uninitialized",
			Blocked:    true,
		}, errors.New("router primary client is nil")
	}

	decision, err := r.EvaluateRoute(route)
	if err != nil {
		return nil, decision, err
	}

	targetClient := r.teacher
	dispatchCtx := ctx
	if decision.SelectedTier == TierTeacher {
		decision.AttemptedRemote = true
		req.Model = r.teacherModel
		decision.Model = r.teacherModel
		decision.AdapterID = ""
		decision.DeploymentID = ""
		decision.ManifestSHA256 = ""
		decision.Generation = 0
	} else {
		var lease *PrimaryLease
		var b *PrimaryBinding
		if pinnedLease := PrimaryLeaseFromContext(ctx); pinnedLease != nil {
			b = pinnedLease.Binding()
			if b == nil || b.Client == nil {
				decision.Outcome = RouteOutcomeUnavailable
				decision.ErrorClass = "deployment_unavailable"
				decision.Reason = "deployment_unavailable"
				decision.Blocked = true
				return nil, decision, ErrDeploymentUnavailable
			}
			if route.PinnedDeploymentID != "" && b.DeploymentID != route.PinnedDeploymentID {
				decision.Outcome = RouteOutcomeUnavailable
				decision.ErrorClass = "deployment_unavailable"
				decision.Reason = "deployment_unavailable"
				decision.Blocked = true
				return nil, decision, fmt.Errorf("%w: %s", ErrDeploymentUnavailable, route.PinnedDeploymentID)
			}
			if b.Degraded || r.degraded.Load() {
				decision.Outcome = RouteOutcomeUnavailable
				decision.ErrorClass = "primary_degraded"
				decision.Reason = "primary_degraded"
				decision.Blocked = true
				decision.Model = b.wireModel()
				decision.AdapterID = b.AdapterID
				decision.DeploymentID = b.DeploymentID
				decision.ManifestSHA256 = b.ManifestSHA256
				decision.Generation = b.Generation
				return nil, decision, ErrPrimaryDegraded
			}
		} else {
			var leaseErr error
			lease, leaseErr = r.AcquirePrimaryLease(ctx, route.PinnedDeploymentID)
			if leaseErr != nil {
				decision.Outcome = RouteOutcomeUnavailable
				decision.Blocked = true
				if errors.Is(leaseErr, ErrDeploymentUnavailable) {
					decision.ErrorClass = "deployment_unavailable"
					decision.Reason = "deployment_unavailable"
				} else if errors.Is(leaseErr, ErrPrimaryDegraded) {
					decision.ErrorClass = "primary_degraded"
					decision.Reason = "primary_degraded"
				} else {
					decision.ErrorClass = "context_canceled"
					decision.Reason = "admission_canceled"
				}
				return nil, decision, leaseErr
			}
			defer lease.Release()
			b = lease.Binding()
		}

		wireModel := b.wireModel()
		if b.DeploymentID != "" || b.RequestModel != b.BaseModel || req.Model == "" || req.Model == b.BaseModel {
			req.Model = wireModel
		}
		decision.Model = req.Model
		decision.AdapterID = b.AdapterID
		decision.DeploymentID = b.DeploymentID
		decision.ManifestSHA256 = b.ManifestSHA256
		decision.Generation = b.Generation
		targetClient = b.Client
		dispatchCtx = WithLogicalBaseModel(ctx, b.BaseModel)
	}

	start := time.Now()
	resp, callErr := targetClient.CreateChatCompletion(dispatchCtx, req)
	decision.LatencyMS = time.Since(start).Milliseconds()
	if callErr != nil {
		decision.Outcome = RouteOutcomeFailed
		errClass, retryable := classifyProviderError(ctx, callErr)
		decision.ErrorClass = errClass
		if retryable && ctx.Err() == nil {
			return nil, decision, fmt.Errorf("%w: %w", ErrExhaustedRetryableProvider, callErr)
		}
		return nil, decision, callErr
	}

	decision.Outcome = RouteOutcomeSucceeded
	return resp, decision, nil
}

// CreateChatCompletion implements fsm.LLMClient, defaulting unrouted calls strictly to primary-only.
func (r *Router) CreateChatCompletion(ctx context.Context, req openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
	resp, _, err := r.CreateRoutedChatCompletion(ctx, req, RouteRequest{
		RequestedTier: TierPrimary,
		ActiveTier:    TierPrimary,
		TargetTier:    TierPrimary,
		Phase:         "legacy",
		Reason:        "unrouted_primary_only",
	})
	return resp, err
}

// GenerateChatResponse implements agent.LLMClient, defaulting unrouted calls strictly to primary-only.
func (r *Router) GenerateChatResponse(ctx context.Context, messages []openai.ChatCompletionMessage) (string, error) {
	req := openai.ChatCompletionRequest{
		Messages: messages,
	}
	resp, err := r.CreateChatCompletion(ctx, req)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Message.Content, nil
}

// GenerateChatResponseWithToolLoop implements agent.LLMClient, defaulting unrouted calls strictly to primary-only.
func (r *Router) GenerateChatResponseWithToolLoop(
	ctx context.Context,
	messages []openai.ChatCompletionMessage,
	tools []openai.Tool,
	executor ToolExecutor,
	maxIterations int,
) (string, error) {
	return r.GenerateRoutedChatResponseWithToolLoop(ctx, messages, tools, executor, maxIterations, RouteRequest{
		RequestedTier: TierPrimary,
		ActiveTier:    TierPrimary,
		TargetTier:    TierPrimary,
		Phase:         "loop",
		Reason:        "unrouted_primary_only",
	}, VolatileRouteHooks{})
}

// GenerateRoutedChatResponseWithToolLoop executes a volatile tool loop while routing every
// iteration and final synthesis step explicitly through CreateRoutedChatCompletion.
func (r *Router) GenerateRoutedChatResponseWithToolLoop(
	ctx context.Context,
	messages []openai.ChatCompletionMessage,
	tools []openai.Tool,
	executor ToolExecutor,
	maxIterations int,
	route RouteRequest,
	hooks VolatileRouteHooks,
) (string, error) {
	if maxIterations <= 0 {
		maxIterations = 5
	}

	currentMessages := make([]openai.ChatCompletionMessage, len(messages))
	copy(currentMessages, messages)

	runRoute := route
	if PrimaryLeaseFromContext(ctx) == nil &&
		normalizeTierToken(route.RequestedTier) != TierTeacher &&
		normalizeTierToken(route.TargetTier) != TierTeacher &&
		normalizeTierToken(route.ActiveTier) != TierTeacher {
		lease, leaseErr := r.AcquirePrimaryLease(ctx, route.PinnedDeploymentID)
		if leaseErr != nil {
			return "", leaseErr
		}
		defer lease.Release()
		ctx = WithPrimaryLease(ctx, lease)
		if b := lease.Binding(); b != nil && b.DeploymentID != "" {
			runRoute.PinnedDeploymentID = b.DeploymentID
		}
	}
	for iter := 0; iter < maxIterations; iter++ {
		iterRoute := runRoute
		iterRoute.Phase = "loop"
		req := openai.ChatCompletionRequest{
			Messages: currentMessages,
			Tools:    tools,
		}

		resp, decision, err := r.CreateRoutedChatCompletion(ctx, req, iterRoute)
		if hooks.OnDecision != nil {
			hooks.OnDecision(ctx, "loop", iter+1, decision, resp, err)
		}
		if err != nil && errors.Is(err, ErrRouteDenied) &&
			normalizeTierToken(runRoute.ActiveTier) == TierTeacher &&
			normalizeTierToken(runRoute.RequestedTier) != TierTeacher {
			runRoute.ActiveTier = TierPrimary
			runRoute.TargetTier = TierPrimary
			runRoute.Reason = "privacy_fallback_primary"
			fallbackRoute := runRoute
			fallbackRoute.Phase = "loop"
			resp, decision, err = r.CreateRoutedChatCompletion(ctx, req, fallbackRoute)
			if hooks.OnDecision != nil {
				hooks.OnDecision(ctx, "loop", iter+1, decision, resp, err)
			}
		}
		if err != nil {
			return "", err
		}
		runRoute.ActiveTier = decision.SelectedTier
		runRoute.TargetTier = ""

		assistantMsg := resp.Choices[0].Message
		if len(assistantMsg.ToolCalls) == 0 {
			return assistantMsg.Content, nil
		}

		currentMessages = append(currentMessages, assistantMsg)
		for _, toolCall := range assistantMsg.ToolCalls {
			var toolResult string
			var execErr error
			if executor == nil {
				toolResult = `{"error": "tool execution is not configured"}`
			} else {
				res, callErr := executor.Execute(ctx, toolCall.Function.Name, toolCall.Function.Arguments)
				execErr = callErr
				if callErr != nil {
					toolResult = fmt.Sprintf(`{"error": %q}`, callErr.Error())
				} else {
					toolResult = res
				}
			}
			if hooks.OnToolExecuted != nil {
				if hooks.OnToolExecuted(ctx, toolCall.Function.Name, toolResult, execErr) {
					runRoute.PrivacySensitivity = SensitivityPrivate
				}
			} else {
				// Fail closed: unclassified tool outputs (including errors) promote sensitivity to private.
				runRoute.PrivacySensitivity = SensitivityPrivate
			}

			currentMessages = append(currentMessages, openai.ChatCompletionMessage{
				Role:       openai.ChatMessageRoleTool,
				Content:    toolResult,
				ToolCallID: toolCall.ID,
			})
		}

		if stopper, ok := executor.(loopStopper); ok {
			if finalReply, stop := stopper.ShouldStopLoop(); stop {
				return finalReply, nil
			}
		}
	}

	currentMessages = append(currentMessages, openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleUser,
		Content: "You have reached the tool execution limit. Please synthesize and provide the best possible response based on all information gathered so far, including original markdown links to sources found in the search results, without calling any more tools. If any requested actions, scripts, or files could not be completed or executed due to the tool limit, state clearly what was accomplished and what remains to be run; do not claim files were created if they were not.",
	})

	synthRoute := runRoute
	synthRoute.Phase = "synthesis"
	finalReq := openai.ChatCompletionRequest{
		Messages: currentMessages,
		Tools:    nil,
	}

	finalResp, decision, err := r.CreateRoutedChatCompletion(ctx, finalReq, synthRoute)
	if hooks.OnDecision != nil {
		hooks.OnDecision(ctx, "synthesis", 1, decision, finalResp, err)
	}
	if err != nil && errors.Is(err, ErrRouteDenied) &&
		normalizeTierToken(runRoute.ActiveTier) == TierTeacher &&
		normalizeTierToken(runRoute.RequestedTier) != TierTeacher {
		runRoute.ActiveTier = TierPrimary
		runRoute.TargetTier = TierPrimary
		runRoute.Reason = "privacy_fallback_primary"
		fallbackRoute := runRoute
		fallbackRoute.Phase = "synthesis"
		finalResp, decision, err = r.CreateRoutedChatCompletion(ctx, finalReq, fallbackRoute)
		if hooks.OnDecision != nil {
			hooks.OnDecision(ctx, "synthesis", 1, decision, finalResp, err)
		}
	}
	if err != nil {
		return "", fmt.Errorf("failed to generate final synthesis response after tool iterations: %w", err)
	}
	return finalResp.Choices[0].Message.Content, nil
}
