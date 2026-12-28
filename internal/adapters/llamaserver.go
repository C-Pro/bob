package adapters

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"bob/internal/config"
	"bob/internal/llm"
)

const (
	maxBackendBodyBytes   = 1 * 1024 * 1024
	defaultBackendTimeout = 30 * time.Second
	scaleEpsilon          = 1e-6
)

type backendHTTPClient struct {
	httpClient *http.Client
	apiKey     string
}

func newBackendHTTPClient(apiKey string, timeout time.Duration) *backendHTTPClient {
	if timeout <= 0 {
		timeout = defaultBackendTimeout
	}
	baseTransport := http.DefaultTransport
	if dt, ok := http.DefaultTransport.(*http.Transport); ok {
		cloned := dt.Clone()
		cloned.Proxy = nil
		baseTransport = cloned
	}
	cli := &http.Client{
		Timeout:   timeout,
		Transport: baseTransport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) > 0 {
				same, err := config.SameOrigin(via[0].URL.String(), req.URL.String())
				if err != nil || !same {
					return llm.ErrCrossOriginRedirect
				}
			}
			return errors.New("refusing redirect on adapter backend control request")
		},
	}
	return &backendHTTPClient{
		httpClient: cli,
		apiKey:     strings.TrimSpace(apiKey),
	}
}

func (c *backendHTTPClient) doJSON(ctx context.Context, method, fullURL string, reqBody any, out any) (int, error) {
	var reader io.Reader
	if reqBody != nil {
		b, err := json.Marshal(reqBody)
		if err != nil {
			return 0, err
		}
		reader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, fullURL, reader)
	if err != nil {
		return 0, err
	}
	req.Header.Set("Accept", "application/json")
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxBackendBodyBytes+1))
	if err != nil {
		return resp.StatusCode, err
	}
	if len(data) > maxBackendBodyBytes {
		return resp.StatusCode, errors.New("backend response exceeded maximum allowed size")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return resp.StatusCode, fmt.Errorf("backend returned HTTP %d", resp.StatusCode)
	}
	if out != nil && len(bytes.TrimSpace(data)) > 0 {
		if err := json.Unmarshal(data, out); err != nil {
			return resp.StatusCode, fmt.Errorf("failed to decode backend JSON response: %w", err)
		}
	}
	return resp.StatusCode, nil
}

func normalizeRootURL(endpoint string) string {
	trimmed := strings.TrimRight(strings.TrimSpace(endpoint), "/")
	trimmed = strings.TrimSuffix(trimmed, "/v1")
	return trimmed
}

type llamaHealthResp struct {
	Status string `json:"status"`
}

type llamaAdapterEntry struct {
	ID    int     `json:"id"`
	Path  string  `json:"path"`
	Scale float64 `json:"scale"`
}

type llamaScaleUpdate struct {
	ID    int     `json:"id"`
	Scale float64 `json:"scale"`
}

func canonicalPathNoErr(p string) string {
	clean := filepath.Clean(strings.TrimSpace(p))
	if realP, err := filepath.EvalSymlinks(clean); err == nil {
		return realP
	}
	return clean
}

func fileSHA256Hex(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func checkLlamaHealth(ctx context.Context, client *backendHTTPClient, rootURL string) (bool, error) {
	var h llamaHealthResp
	_, err := client.doJSON(ctx, http.MethodGet, rootURL+"/health", nil, &h)
	if err != nil {
		return false, err
	}
	return strings.EqualFold(strings.TrimSpace(h.Status), "ok"), nil
}

func getLlamaAdapters(ctx context.Context, client *backendHTTPClient, rootURL string) ([]llamaAdapterEntry, error) {
	var entries []llamaAdapterEntry
	_, err := client.doJSON(ctx, http.MethodGet, rootURL+"/lora-adapters", nil, &entries)
	if err != nil {
		return nil, err
	}
	return entries, nil
}

func bindLlamaSlots(raw []llamaAdapterEntry, inv *ServingInventory) ([]SlotState, map[int]PreloadedSlotRecord, error) {
	byID := make(map[int]PreloadedSlotRecord, len(inv.PreloadedSlots))
	for _, s := range inv.PreloadedSlots {
		byID[s.SlotID] = s
	}
	out := make([]SlotState, 0, len(raw))
	matched := make(map[int]PreloadedSlotRecord, len(raw))
	for _, e := range raw {
		if _, dup := matched[e.ID]; dup {
			return nil, nil, fmt.Errorf("server reported duplicate preloaded lora slot id %d", e.ID)
		}
		rec, ok := byID[e.ID]
		if !ok {
			return nil, nil, fmt.Errorf("server reported unknown preloaded lora slot id %d not in trusted inventory", e.ID)
		}
		if canonicalPathNoErr(e.Path) != canonicalPathNoErr(rec.Path) {
			return nil, nil, fmt.Errorf("preloaded lora slot %d path mismatch against trusted inventory", e.ID)
		}
		artSHA := rec.ManifestSHA256
		if artSHA == "" {
			artSHA = rec.GGUFSHA256
		}
		out = append(out, SlotState{
			SlotID:         strconv.Itoa(e.ID),
			ModelName:      inv.BaseModel,
			ArtifactSHA256: artSHA,
			Path:           rec.Path,
			Scale:          e.Scale,
			Active:         math.Abs(e.Scale) > scaleEpsilon,
		})
		matched[e.ID] = rec
	}
	for id := range byID {
		if _, ok := matched[id]; !ok {
			return nil, nil, fmt.Errorf("preloaded lora slot %d from trusted inventory is missing from server response", id)
		}
	}
	return out, matched, nil
}

func runCompletionSmokeProbe(ctx context.Context, client *backendHTTPClient, rootURL, model string) error {
	payload := map[string]any{
		"model":       model,
		"temperature": 0.0,
		"max_tokens":  8,
		"messages": []map[string]string{
			{"role": "user", "content": "Reply with OK."},
		},
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	_, err := client.doJSON(ctx, http.MethodPost, rootURL+"/v1/chat/completions", payload, &resp)
	if err != nil {
		return fmt.Errorf("smoke completion probe failed: %w", err)
	}
	if len(resp.Choices) == 0 {
		return errors.New("smoke completion probe returned zero choices")
	}
	return nil
}

// LlamaPreloadedBackend manages a single llama-server instance with preloaded --lora slots.
// Applies the full scale vector (explicitly zeroing unrelated slots) behind a drained admission barrier.
type LlamaPreloadedBackend struct {
	inv     *ServingInventory
	rootURL string
	client  *backendHTTPClient
}

// NewLlamaPreloadedBackend validates inv and returns a preloaded llama-server AdapterBackend.
func NewLlamaPreloadedBackend(inv *ServingInventory, apiKey string, timeout time.Duration) (*LlamaPreloadedBackend, error) {
	if err := ValidateServingInventory(inv); err != nil {
		return nil, err
	}
	return &LlamaPreloadedBackend{
		inv:     inv,
		rootURL: normalizeRootURL(inv.Endpoint),
		client:  newBackendHTTPClient(apiKey, timeout),
	}, nil
}

func (b *LlamaPreloadedBackend) Inspect(ctx context.Context) (ServerState, error) {
	healthy, hErr := checkLlamaHealth(ctx, b.client, b.rootURL)
	if hErr != nil {
		return ServerState{}, fmt.Errorf("llama-server health check failed: %w", hErr)
	}
	raw, err := getLlamaAdapters(ctx, b.client, b.rootURL)
	if err != nil {
		return ServerState{}, fmt.Errorf("llama-server lora-adapters query failed: %w", err)
	}
	slots, _, err := bindLlamaSlots(raw, b.inv)
	if err != nil {
		return ServerState{}, err
	}
	serverID := b.inv.ComputeServerIdentity()
	return ServerState{
		BackendKind:      b.inv.BackendKind,
		Endpoint:         b.inv.Endpoint,
		ServerIdentity:   serverID,
		ExecutableBuild:  b.inv.ExecutableBuild,
		BaseModel:        b.inv.BaseModel,
		BaseDigestSHA256: b.inv.BaseDigestSHA256,
		Quantization:     b.inv.Quantization,
		Capabilities: ServerCapabilities{
			ArtifactFormat:      "gguf",
			DynamicLoad:         false,
			PerRequestSelect:    false,
			GlobalScaleSwitch:   true,
			ConcurrentResidency: true,
			ServerIdentity:      serverID,
		},
		Slots:   slots,
		Healthy: healthy,
	}, nil
}

func (b *LlamaPreloadedBackend) Prepare(ctx context.Context, spec DeploymentSpec) (BackendBinding, error) {
	serverID := b.inv.ComputeServerIdentity()
	if spec.IsBase {
		return BackendBinding{
			DeploymentID:   spec.DeploymentID,
			IsBase:         true,
			BackendKind:    b.inv.BackendKind,
			ServerIdentity: serverID,
			PhysicalSlot:   "base",
			RequestModel:   b.inv.BaseModel,
			BaseModel:      b.inv.BaseModel,
			Endpoint:       b.inv.Endpoint,
		}, nil
	}
	raw, err := getLlamaAdapters(ctx, b.client, b.rootURL)
	if err != nil {
		return BackendBinding{}, err
	}
	_, matched, err := bindLlamaSlots(raw, b.inv)
	if err != nil {
		return BackendBinding{}, err
	}
	var ggufSHA string
	if strings.TrimSpace(spec.GGUFPath) != "" {
		if sha, sErr := fileSHA256Hex(spec.GGUFPath); sErr == nil {
			ggufSHA = sha
		} else {
			return BackendBinding{}, fmt.Errorf("failed to hash staged GGUF for preloaded match: %w", sErr)
		}
	}
	for id, rec := range matched {
		manifestMatch := spec.ArtifactSHA256 != "" && rec.ManifestSHA256 == spec.ArtifactSHA256
		ggufMatch := ggufSHA != "" && rec.GGUFSHA256 == ggufSHA
		if manifestMatch || ggufMatch {
			// Reject conflicting manifest or GGUF digests even if the other matches.
			if spec.ArtifactSHA256 != "" && rec.ManifestSHA256 != "" && rec.ManifestSHA256 != spec.ArtifactSHA256 {
				return BackendBinding{}, fmt.Errorf("preloaded slot %d manifest digest mismatch", id)
			}
			if ggufSHA != "" && rec.GGUFSHA256 != "" && rec.GGUFSHA256 != ggufSHA {
				return BackendBinding{}, fmt.Errorf("preloaded slot %d GGUF digest mismatch", id)
			}
			return BackendBinding{
				DeploymentID:   spec.DeploymentID,
				ArtifactSHA256: spec.ArtifactSHA256,
				IsBase:         false,
				BackendKind:    b.inv.BackendKind,
				ServerIdentity: serverID,
				PhysicalSlot:   strconv.Itoa(id),
				RequestModel:   b.inv.BaseModel,
				BaseModel:      b.inv.BaseModel,
				AdapterID:      spec.AdapterID,
				Endpoint:       b.inv.Endpoint,
			}, nil
		}
	}
	return BackendBinding{}, fmt.Errorf("%w: artifact %s is not preloaded on llama-server", ErrRequiresStaging, spec.ArtifactSHA256)
}

func (b *LlamaPreloadedBackend) applyScaleVector(ctx context.Context, targetSlot *int) error {
	raw, err := getLlamaAdapters(ctx, b.client, b.rootURL)
	if err != nil {
		return err
	}
	if _, _, err := bindLlamaSlots(raw, b.inv); err != nil {
		return err
	}
	payload := make([]llamaScaleUpdate, 0, len(raw))
	foundTarget := targetSlot == nil
	for _, entry := range raw {
		scale := 0.0
		if targetSlot != nil && entry.ID == *targetSlot {
			scale = 1.0
			foundTarget = true
		}
		payload = append(payload, llamaScaleUpdate{ID: entry.ID, Scale: scale})
	}
	if !foundTarget {
		return fmt.Errorf("%w: target slot %d not present on llama-server", ErrRequiresStaging, *targetSlot)
	}
	if _, err := b.client.doJSON(ctx, http.MethodPost, b.rootURL+"/lora-adapters", payload, nil); err != nil {
		return fmt.Errorf("failed to apply llama-server scale vector: %w", err)
	}
	readback, err := getLlamaAdapters(ctx, b.client, b.rootURL)
	if err != nil {
		return fmt.Errorf("failed to read back llama-server lora-adapters: %w", err)
	}
	if _, _, err := bindLlamaSlots(readback, b.inv); err != nil {
		return fmt.Errorf("llama-server readback slot binding failed: %w", err)
	}
	if len(readback) != len(raw) {
		return errors.New("llama-server adapter slot count changed during scale switch")
	}
	for _, entry := range readback {
		expected := 0.0
		if targetSlot != nil && entry.ID == *targetSlot {
			expected = 1.0
		}
		if math.Abs(entry.Scale-expected) > scaleEpsilon {
			return fmt.Errorf("llama-server slot %d readback scale=%v expected=%v", entry.ID, entry.Scale, expected)
		}
	}
	return nil
}

// InitializeToBase explicitly zeroes all preloaded adapter scales and verifies readback
// (required for llama-server builds such as vulkan-unsloth-b13146 where --lora-init-without-apply
// may still report scale=1.0 on startup).
func (b *LlamaPreloadedBackend) InitializeToBase(ctx context.Context) error {
	return b.applyScaleVector(ctx, nil)
}

func (b *LlamaPreloadedBackend) Activate(ctx context.Context, binding BackendBinding) error {
	if binding.IsBase {
		return b.applyScaleVector(ctx, nil)
	}
	slotID, err := strconv.Atoi(strings.TrimSpace(binding.PhysicalSlot))
	if err != nil || slotID < 0 {
		return fmt.Errorf("invalid physical slot %q for llama-server preloaded binding", binding.PhysicalSlot)
	}
	return b.applyScaleVector(ctx, &slotID)
}

func (b *LlamaPreloadedBackend) Observe(ctx context.Context) (ObservedState, error) {
	serverID := b.inv.ComputeServerIdentity()
	healthy, hErr := checkLlamaHealth(ctx, b.client, b.rootURL)
	if hErr != nil {
		return ObservedState{ServerIdentity: serverID, BaseModel: b.inv.BaseModel, Healthy: false}, hErr
	}
	raw, err := getLlamaAdapters(ctx, b.client, b.rootURL)
	if err != nil {
		return ObservedState{ServerIdentity: serverID, BaseModel: b.inv.BaseModel, Healthy: false}, err
	}
	slots, matched, err := bindLlamaSlots(raw, b.inv)
	if err != nil {
		return ObservedState{
			ServerIdentity:   serverID,
			BaseModel:        b.inv.BaseModel,
			BaseDigestSHA256: b.inv.BaseDigestSHA256,
			Healthy:          healthy,
			Ambiguous:        true,
			AmbiguityReason:  err.Error(),
		}, nil
	}
	var activeSlots []llamaAdapterEntry
	for _, entry := range raw {
		if math.Abs(entry.Scale) > scaleEpsilon {
			activeSlots = append(activeSlots, entry)
		}
	}
	obs := ObservedState{
		ServerIdentity:     serverID,
		BaseModel:          b.inv.BaseModel,
		BaseDigestSHA256:   b.inv.BaseDigestSHA256,
		ActiveRequestModel: b.inv.BaseModel,
		Slots:              slots,
		Healthy:            healthy,
	}
	switch len(activeSlots) {
	case 0:
		obs.ActiveIsBase = true
	case 1:
		s := activeSlots[0]
		if math.Abs(s.Scale-1.0) > scaleEpsilon {
			obs.Ambiguous = true
			obs.AmbiguityReason = fmt.Sprintf("slot %d has non-binary scale %v", s.ID, s.Scale)
			return obs, nil
		}
		rec := matched[s.ID]
		artSHA := rec.ManifestSHA256
		if artSHA == "" {
			artSHA = rec.GGUFSHA256
		}
		obs.ActiveIsBase = false
		obs.ActiveArtifactSHA = artSHA
	default:
		obs.Ambiguous = true
		obs.AmbiguityReason = fmt.Sprintf("%d preloaded lora slots active simultaneously", len(activeSlots))
	}
	return obs, nil
}

func (b *LlamaPreloadedBackend) Verify(ctx context.Context, binding BackendBinding) error {
	obs, err := b.Observe(ctx)
	if err != nil {
		return err
	}
	if obs.Ambiguous {
		return fmt.Errorf("%w: %s", ErrBackendAmbiguous, obs.AmbiguityReason)
	}
	if !obs.Healthy {
		return errors.New("llama-server is unhealthy")
	}
	if obs.ActiveIsBase != binding.IsBase {
		return fmt.Errorf("verified base flag mismatch: observed=%t expected=%t", obs.ActiveIsBase, binding.IsBase)
	}
	if !binding.IsBase && obs.ActiveArtifactSHA != binding.ArtifactSHA256 {
		return fmt.Errorf("verified artifact mismatch: observed=%q expected=%q", obs.ActiveArtifactSHA, binding.ArtifactSHA256)
	}
	model := binding.RequestModel
	if model == "" {
		model = b.inv.BaseModel
	}
	return runCompletionSmokeProbe(ctx, b.client, b.rootURL, model)
}

func (b *LlamaPreloadedBackend) Retire(_ context.Context, _ BackendBinding) error {
	return nil
}

// LlamaBlueGreenBackend switches atomically between two resident llama-server instances
// for continuous admission when host RAM accommodates two servers.
// Callers wiring this backend into LifecycleManager must provide an endpoint-specific
// LifecycleConfig.ClientFactory because binding.Endpoint switches between instances.
type LlamaBlueGreenBackend struct {
	mu      sync.Mutex
	blue    *LlamaPreloadedBackend
	green   *LlamaPreloadedBackend
	active  *LlamaPreloadedBackend
	standby *LlamaPreloadedBackend
}

func validateBlueGreenPair(blueInv, greenInv *ServingInventory) error {
	if strings.TrimSpace(blueInv.InstanceID) == strings.TrimSpace(greenInv.InstanceID) {
		return errors.New("blue and green instances must have distinct instance_id values")
	}
	same, err := config.SameOrigin(blueInv.Endpoint, greenInv.Endpoint)
	if err != nil {
		return fmt.Errorf("invalid blue/green endpoint comparison: %w", err)
	}
	if same {
		return errors.New("blue and green instances must have distinct endpoints")
	}
	if blueInv.BaseDigestSHA256 != greenInv.BaseDigestSHA256 {
		return fmt.Errorf("blue/green base_digest_sha256 mismatch: blue=%s green=%s", blueInv.BaseDigestSHA256, greenInv.BaseDigestSHA256)
	}
	if blueInv.ExecutableBuild != greenInv.ExecutableBuild {
		return fmt.Errorf("blue/green executable_build mismatch: blue=%q green=%q", blueInv.ExecutableBuild, greenInv.ExecutableBuild)
	}
	if blueInv.BaseModel != greenInv.BaseModel {
		return fmt.Errorf("blue/green base_model mismatch: blue=%q green=%q", blueInv.BaseModel, greenInv.BaseModel)
	}
	return nil
}

// NewLlamaBlueGreenBackend builds a dual-instance blue/green llama-server backend.
func NewLlamaBlueGreenBackend(blueInv, greenInv *ServingInventory, apiKey string, timeout time.Duration) (*LlamaBlueGreenBackend, error) {
	blue, err := NewLlamaPreloadedBackend(blueInv, apiKey, timeout)
	if err != nil {
		return nil, fmt.Errorf("invalid blue instance: %w", err)
	}
	green, err := NewLlamaPreloadedBackend(greenInv, apiKey, timeout)
	if err != nil {
		return nil, fmt.Errorf("invalid green instance: %w", err)
	}
	if err := validateBlueGreenPair(blueInv, greenInv); err != nil {
		return nil, err
	}
	return &LlamaBlueGreenBackend{
		blue:    blue,
		green:   green,
		active:  blue,
		standby: green,
	}, nil
}

func (b *LlamaBlueGreenBackend) instanceForEndpoint(endpoint string) *LlamaPreloadedBackend {
	if same, err := config.SameOrigin(b.blue.inv.Endpoint, endpoint); err == nil && same {
		return b.blue
	}
	if same, err := config.SameOrigin(b.green.inv.Endpoint, endpoint); err == nil && same {
		return b.green
	}
	return nil
}

func (b *LlamaBlueGreenBackend) Inspect(ctx context.Context) (ServerState, error) {
	b.mu.Lock()
	act := b.active
	b.mu.Unlock()
	st, err := act.Inspect(ctx)
	if err != nil {
		return ServerState{}, err
	}
	st.Capabilities.GlobalScaleSwitch = false
	st.Capabilities.ConcurrentResidency = true
	return st, nil
}

func (b *LlamaBlueGreenBackend) Prepare(ctx context.Context, spec DeploymentSpec) (BackendBinding, error) {
	b.mu.Lock()
	active := b.active
	standby := b.standby
	b.mu.Unlock()
	if err := validateBlueGreenPair(active.inv, standby.inv); err != nil {
		return BackendBinding{}, fmt.Errorf("blue/green standby incompatible with active instance: %w", err)
	}
	obs, err := standby.Observe(ctx)
	if err != nil || !obs.Healthy || obs.Ambiguous {
		return BackendBinding{}, fmt.Errorf("%w: standby llama-server unavailable or ambiguous", ErrRequiresStaging)
	}
	if obs.ActiveIsBase != spec.IsBase {
		return BackendBinding{}, fmt.Errorf("%w: standby base flag mismatch", ErrRequiresStaging)
	}
	if !spec.IsBase && obs.ActiveArtifactSHA != spec.ArtifactSHA256 {
		return BackendBinding{}, fmt.Errorf("%w: standby does not serve candidate artifact %s", ErrRequiresStaging, spec.ArtifactSHA256)
	}
	return BackendBinding{
		DeploymentID:   spec.DeploymentID,
		ArtifactSHA256: spec.ArtifactSHA256,
		IsBase:         spec.IsBase,
		BackendKind:    standby.inv.BackendKind,
		ServerIdentity: standby.inv.ComputeServerIdentity(),
		PhysicalSlot:   standby.inv.InstanceID,
		RequestModel:   standby.inv.BaseModel,
		BaseModel:      standby.inv.BaseModel,
		AdapterID:      spec.AdapterID,
		Endpoint:       standby.inv.Endpoint,
	}, nil
}

func (b *LlamaBlueGreenBackend) Verify(ctx context.Context, binding BackendBinding) error {
	inst := b.instanceForEndpoint(binding.Endpoint)
	if inst == nil {
		return fmt.Errorf("unknown blue/green endpoint %q", binding.Endpoint)
	}
	return inst.Verify(ctx, binding)
}

func (b *LlamaBlueGreenBackend) Activate(ctx context.Context, binding BackendBinding) error {
	target := b.instanceForEndpoint(binding.Endpoint)
	if target == nil {
		return fmt.Errorf("unknown blue/green endpoint %q", binding.Endpoint)
	}
	healthy, err := checkLlamaHealth(ctx, target.client, target.rootURL)
	if err != nil || !healthy {
		return fmt.Errorf("standby health check failed before blue/green swap: %w", err)
	}
	b.mu.Lock()
	if b.active != target {
		b.standby = b.active
		b.active = target
	}
	b.mu.Unlock()
	return nil
}

func (b *LlamaBlueGreenBackend) Observe(ctx context.Context) (ObservedState, error) {
	b.mu.Lock()
	act, stby := b.active, b.standby
	b.mu.Unlock()
	obs, err := act.Observe(ctx)
	if err != nil {
		return obs, err
	}
	if stbyObs, sErr := stby.Observe(ctx); sErr == nil && stbyObs.Healthy && !stbyObs.Ambiguous {
		obs.Slots = append(obs.Slots, SlotState{
			SlotID:         stby.inv.InstanceID,
			ModelName:      stbyObs.ActiveRequestModel,
			ArtifactSHA256: stbyObs.ActiveArtifactSHA,
			Active:         false,
		})
	}
	return obs, nil
}

func (b *LlamaBlueGreenBackend) Retire(_ context.Context, _ BackendBinding) error {
	return nil
}

// LaunchSpec captures exact reproducible launch parameters for external supervisor recycle (contract only; [B-017]).
type LaunchSpec struct {
	BaseModel        string   `json:"base_model"`
	BaseGGUFPath     string   `json:"base_gguf_path"`
	BaseDigestSHA256 string   `json:"base_digest_sha256"`
	AdapterGGUFPath  string   `json:"adapter_gguf_path,omitempty"`
	AdapterSHA256    string   `json:"adapter_sha256,omitempty"`
	ManifestSHA256   string   `json:"manifest_sha256,omitempty"`
	ExecutableBuild  string   `json:"executable_build"`
	ExtraArgs        []string `json:"extra_args,omitempty"`
}

// SupervisorStatus reports live state of an externally supervised llama-server instance.
type SupervisorStatus struct {
	Running    bool              `json:"running"`
	InstanceID string            `json:"instance_id"`
	LaunchSpec LaunchSpec        `json:"launch_spec"`
	Inventory  *ServingInventory `json:"inventory,omitempty"`
}

// ExternalServerSupervisor defines the typed contract implemented by an external process supervisor.
// Built-in supervisor helper implementation is deferred to [B-017].
type ExternalServerSupervisor interface {
	Status(ctx context.Context) (SupervisorStatus, error)
	Stop(ctx context.Context) error
	Start(ctx context.Context, spec LaunchSpec) (SupervisorStatus, error)
}

// LlamaSupervisedRecycleBackend implements the contract-only single-host constrained-RAM recycle mode
// using drain-before-stop, fresh instance-ID checks, and exact prior LaunchSpec rollback.
type LlamaSupervisedRecycleBackend struct {
	mu                  sync.Mutex
	supervisor          ExternalServerSupervisor
	specs               map[string]LaunchSpec
	priorByDep          map[string]LaunchSpec
	baseSpec            LaunchSpec
	activeInstanceID    string
	activeInvInstanceID string
	activateFailReason  string
	apiKey              string
	httpTimeout         time.Duration
}

// supervisedTargetIdentity returns a stable logical identity for the supervised endpoint
// across legitimate restarts that emit fresh InstanceIDs, while activeInstanceID /
// activeInvInstanceID enforce freshness on Activate and detect unexpected restarts in Observe.
func supervisedTargetIdentity(inv *ServingInventory) string {
	if inv == nil {
		return ""
	}
	base := inv.BaseDigestSHA256
	if len(base) > 16 {
		base = base[:16]
	}
	return fmt.Sprintf("%s:supervised:%s", strings.TrimSpace(inv.BackendKind), base)
}

func cloneLaunchSpec(s LaunchSpec) LaunchSpec {
	out := s
	if s.ExtraArgs != nil {
		out.ExtraArgs = append([]string(nil), s.ExtraArgs...)
	}
	return out
}

// NewLlamaSupervisedRecycleBackend constructs a contract-only supervised recycle backend.
func NewLlamaSupervisedRecycleBackend(sup ExternalServerSupervisor, apiKey string, timeout time.Duration) (*LlamaSupervisedRecycleBackend, error) {
	if sup == nil {
		return nil, errors.New("external server supervisor is required")
	}
	return &LlamaSupervisedRecycleBackend{
		supervisor:  sup,
		specs:       make(map[string]LaunchSpec),
		priorByDep:  make(map[string]LaunchSpec),
		apiKey:      apiKey,
		httpTimeout: timeout,
	}, nil
}

func (b *LlamaSupervisedRecycleBackend) Inspect(ctx context.Context) (ServerState, error) {
	st, err := b.supervisor.Status(ctx)
	if err != nil {
		return ServerState{}, err
	}
	if st.Inventory == nil {
		return ServerState{}, errors.New("supervisor status missing trusted serving inventory")
	}
	if err := ValidateServingInventory(st.Inventory); err != nil {
		return ServerState{}, err
	}
	b.mu.Lock()
	if st.LaunchSpec.AdapterGGUFPath == "" && st.LaunchSpec.ManifestSHA256 == "" {
		b.baseSpec = cloneLaunchSpec(st.LaunchSpec)
	}
	if b.activeInstanceID == "" {
		b.activeInstanceID = st.InstanceID
		b.activeInvInstanceID = st.Inventory.InstanceID
	}
	b.mu.Unlock()
	serverID := supervisedTargetIdentity(st.Inventory)
	return ServerState{
		BackendKind:      st.Inventory.BackendKind,
		Endpoint:         st.Inventory.Endpoint,
		ServerIdentity:   serverID,
		ExecutableBuild:  st.Inventory.ExecutableBuild,
		BaseModel:        st.Inventory.BaseModel,
		BaseDigestSHA256: st.Inventory.BaseDigestSHA256,
		Quantization:     st.Inventory.Quantization,
		Capabilities: ServerCapabilities{
			ArtifactFormat:      "gguf",
			DynamicLoad:         true,
			PerRequestSelect:    false,
			GlobalScaleSwitch:   true,
			ConcurrentResidency: false,
			ServerIdentity:      serverID,
		},
		Healthy: st.Running,
	}, nil
}

func (b *LlamaSupervisedRecycleBackend) Prepare(ctx context.Context, spec DeploymentSpec) (BackendBinding, error) {
	cur, err := b.supervisor.Status(ctx)
	if err != nil {
		return BackendBinding{}, err
	}
	if cur.Inventory == nil {
		return BackendBinding{}, errors.New("supervisor status missing serving inventory")
	}
	if err := ValidateServingInventory(cur.Inventory); err != nil {
		return BackendBinding{}, err
	}
	if !spec.IsBase && strings.TrimSpace(spec.GGUFPath) == "" {
		return BackendBinding{}, fmt.Errorf("%w: GGUF path required for supervised recycle", ErrRequiresStaging)
	}

	var ggufSHA string
	if !spec.IsBase {
		sha, sErr := fileSHA256Hex(spec.GGUFPath)
		if sErr != nil {
			return BackendBinding{}, fmt.Errorf("failed to hash GGUF for supervised recycle: %w", sErr)
		}
		ggufSHA = sha
	}

	b.mu.Lock()
	var desired LaunchSpec
	if spec.IsBase {
		if b.baseSpec.BaseModel != "" {
			desired = cloneLaunchSpec(b.baseSpec)
		} else {
			desired = cloneLaunchSpec(cur.LaunchSpec)
			desired.AdapterGGUFPath = ""
			desired.AdapterSHA256 = ""
			desired.ManifestSHA256 = ""
		}
	} else {
		if prevSpec, ok := b.specs[spec.DeploymentID]; ok && prevSpec.ManifestSHA256 == spec.ArtifactSHA256 {
			if prevSpec.AdapterSHA256 != "" && prevSpec.AdapterSHA256 != ggufSHA {
				b.mu.Unlock()
				return BackendBinding{}, fmt.Errorf("prepared GGUF digest mismatch for deployment %s", spec.DeploymentID)
			}
			desired = cloneLaunchSpec(prevSpec)
		} else {
			foundPrior := false
			for _, p := range b.priorByDep {
				if p.ManifestSHA256 == spec.ArtifactSHA256 && p.ManifestSHA256 != "" {
					if p.AdapterSHA256 != "" && p.AdapterSHA256 != ggufSHA {
						b.mu.Unlock()
						return BackendBinding{}, fmt.Errorf("prior LaunchSpec GGUF digest mismatch for deployment %s", spec.DeploymentID)
					}
					desired = cloneLaunchSpec(p)
					foundPrior = true
					break
				}
			}
			if !foundPrior {
				desired = cloneLaunchSpec(cur.LaunchSpec)
				desired.AdapterGGUFPath = spec.GGUFPath
				desired.AdapterSHA256 = ggufSHA
				desired.ManifestSHA256 = spec.ArtifactSHA256
			}
		}
	}
	// Preserve exact prior LaunchSpec for rollback without overwriting on repeat prepare.
	if _, has := b.priorByDep[spec.DeploymentID]; !has {
		b.priorByDep[spec.DeploymentID] = cloneLaunchSpec(cur.LaunchSpec)
	}
	b.specs[spec.DeploymentID] = cloneLaunchSpec(desired)
	b.mu.Unlock()

	return BackendBinding{
		DeploymentID:   spec.DeploymentID,
		ArtifactSHA256: spec.ArtifactSHA256,
		IsBase:         spec.IsBase,
		BackendKind:    cur.Inventory.BackendKind,
		ServerIdentity: supervisedTargetIdentity(cur.Inventory),
		PhysicalSlot:   "recycle",
		RequestModel:   cur.Inventory.BaseModel,
		BaseModel:      cur.Inventory.BaseModel,
		AdapterID:      spec.AdapterID,
		Endpoint:       cur.Inventory.Endpoint,
	}, nil
}

func (b *LlamaSupervisedRecycleBackend) Activate(ctx context.Context, binding BackendBinding) error {
	before, err := b.supervisor.Status(ctx)
	if err != nil {
		return err
	}
	b.mu.Lock()
	desired, ok := b.specs[binding.DeploymentID]
	if !ok && binding.IsBase && b.baseSpec.BaseModel != "" {
		desired = cloneLaunchSpec(b.baseSpec)
		ok = true
	}
	if !ok {
		for _, p := range b.priorByDep {
			if !binding.IsBase && p.ManifestSHA256 == binding.ArtifactSHA256 {
				desired = cloneLaunchSpec(p)
				ok = true
				break
			}
		}
	}
	b.mu.Unlock()
	if !ok {
		return fmt.Errorf("missing prepared launch spec for deployment %s", binding.DeploymentID)
	}
	if err := b.supervisor.Stop(ctx); err != nil {
		return fmt.Errorf("supervisor stop failed: %w", err)
	}
	after, err := b.supervisor.Start(ctx, cloneLaunchSpec(desired))
	if err != nil {
		return fmt.Errorf("supervisor start failed: %w", err)
	}
	setFail := func(msg string) error {
		b.mu.Lock()
		b.activateFailReason = msg
		b.mu.Unlock()
		return errors.New(msg)
	}
	if after.InstanceID == "" || after.InstanceID == before.InstanceID {
		return setFail(fmt.Sprintf("supervisor did not report a fresh instance ID after recycle (before=%q after=%q)", before.InstanceID, after.InstanceID))
	}
	if !after.Running || after.Inventory == nil {
		return setFail("restarted supervisor instance is not running or missing inventory")
	}
	if err := ValidateServingInventory(after.Inventory); err != nil {
		return setFail(fmt.Sprintf("restarted supervisor inventory invalid: %v", err))
	}
	if before.Inventory != nil {
		if after.Inventory.InstanceID == before.Inventory.InstanceID {
			return setFail(fmt.Sprintf("supervisor inventory did not report a fresh instance_id after recycle (before=%q after=%q)", before.Inventory.InstanceID, after.Inventory.InstanceID))
		}
		if after.Inventory.BaseDigestSHA256 != before.Inventory.BaseDigestSHA256 {
			return setFail("restarted supervisor base_digest_sha256 changed during recycle")
		}
		if after.Inventory.BackendKind != before.Inventory.BackendKind {
			return setFail("restarted supervisor backend_kind changed during recycle")
		}
		if after.Inventory.BaseModel != before.Inventory.BaseModel {
			return setFail("restarted supervisor base_model changed during recycle")
		}
	}
	if binding.IsBase {
		if after.LaunchSpec.AdapterGGUFPath != "" || after.LaunchSpec.ManifestSHA256 != "" {
			return setFail("restarted base supervisor launch spec unexpectedly includes adapter fields")
		}
	} else {
		if after.LaunchSpec.ManifestSHA256 != binding.ArtifactSHA256 {
			return setFail("restarted supervisor launch spec manifest_sha256 mismatch")
		}
		if desired.AdapterSHA256 != "" && after.LaunchSpec.AdapterSHA256 != desired.AdapterSHA256 {
			return setFail("restarted supervisor launch spec adapter_sha256 mismatch")
		}
	}
	b.mu.Lock()
	b.activeInstanceID = after.InstanceID
	b.activeInvInstanceID = after.Inventory.InstanceID
	b.activateFailReason = ""
	b.mu.Unlock()
	return nil
}

func (b *LlamaSupervisedRecycleBackend) Observe(ctx context.Context) (ObservedState, error) {
	st, err := b.supervisor.Status(ctx)
	if err != nil {
		return ObservedState{}, err
	}
	if st.Inventory == nil {
		return ObservedState{Ambiguous: true, AmbiguityReason: "missing supervisor inventory"}, nil
	}
	b.mu.Lock()
	expInst := b.activeInstanceID
	expInvInst := b.activeInvInstanceID
	failReason := b.activateFailReason
	b.mu.Unlock()
	isBase := st.LaunchSpec.ManifestSHA256 == "" && st.LaunchSpec.AdapterGGUFPath == ""
	obs := ObservedState{
		ServerIdentity:     supervisedTargetIdentity(st.Inventory),
		BaseModel:          st.Inventory.BaseModel,
		BaseDigestSHA256:   st.Inventory.BaseDigestSHA256,
		ActiveIsBase:       isBase,
		ActiveArtifactSHA:  st.LaunchSpec.ManifestSHA256,
		ActiveRequestModel: st.Inventory.BaseModel,
		Healthy:            st.Running,
	}
	if failReason != "" {
		obs.Ambiguous = true
		obs.AmbiguityReason = failReason
		return obs, nil
	}
	if (expInst != "" && st.InstanceID != expInst) || (expInvInst != "" && st.Inventory.InstanceID != expInvInst) {
		obs.Ambiguous = true
		obs.AmbiguityReason = "supervisor instance_id changed unexpectedly"
	}
	return obs, nil
}

func (b *LlamaSupervisedRecycleBackend) Verify(ctx context.Context, binding BackendBinding) error {
	obs, err := b.Observe(ctx)
	if err != nil {
		return err
	}
	if !obs.Healthy || obs.Ambiguous {
		return errors.New("supervised llama-server unhealthy or ambiguous")
	}
	if obs.ActiveIsBase != binding.IsBase {
		return fmt.Errorf("supervised base flag mismatch: observed=%t expected=%t", obs.ActiveIsBase, binding.IsBase)
	}
	if !binding.IsBase && obs.ActiveArtifactSHA != binding.ArtifactSHA256 {
		return fmt.Errorf("supervised artifact mismatch: observed=%q expected=%q", obs.ActiveArtifactSHA, binding.ArtifactSHA256)
	}
	return nil
}

func (b *LlamaSupervisedRecycleBackend) Retire(_ context.Context, _ BackendBinding) error {
	return nil
}
