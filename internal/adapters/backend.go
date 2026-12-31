package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

const maxServingInventoryBytes = 1 * 1024 * 1024

var (
	// ErrRequiresStaging indicates the backend cannot load the artifact from its current path
	// without staging into backend-managed storage or recycling the server.
	ErrRequiresStaging = errors.New("backend requires staging before activation")
	// ErrUnsupportedBackendOp indicates the backend does not support the requested operation.
	ErrUnsupportedBackendOp = errors.New("operation unsupported by adapter backend")
	// ErrDrainTimeout indicates active leases did not drain within the deadline before switching.
	ErrDrainTimeout = errors.New("timed out draining active leases before adapter switch")
	// ErrBackendAmbiguous indicates observed server state could not be unambiguously matched to a deployment.
	ErrBackendAmbiguous = errors.New("observed backend state is ambiguous")
)

// ServerCapabilities explicitly advertises what a serving backend supports.
type ServerCapabilities struct {
	ArtifactFormat      string `json:"artifact_format"`
	DynamicLoad         bool   `json:"dynamic_load"`
	PerRequestSelect    bool   `json:"per_request_select"`
	GlobalScaleSwitch   bool   `json:"global_scale_switch"`
	ConcurrentResidency bool   `json:"concurrent_residency"`
	ServerIdentity      string `json:"server_identity"`
}

// SlotState describes a single resident adapter slot or loaded model name reported by the backend.
type SlotState struct {
	SlotID         string  `json:"slot_id,omitempty"`
	ModelName      string  `json:"model_name,omitempty"`
	ArtifactSHA256 string  `json:"artifact_sha256,omitempty"`
	Path           string  `json:"path,omitempty"`
	Scale          float64 `json:"scale"`
	Active         bool    `json:"active"`
}

// ServerState summarizes inspected backend identity, base digest, capabilities, and resident slots.
type ServerState struct {
	BackendKind      string             `json:"backend_kind"`
	Endpoint         string             `json:"endpoint,omitempty"`
	ServerIdentity   string             `json:"server_identity"`
	ExecutableBuild  string             `json:"executable_build,omitempty"`
	BaseModel        string             `json:"base_model"`
	BaseDigestSHA256 string             `json:"base_digest_sha256,omitempty"`
	Quantization     string             `json:"quantization,omitempty"`
	Capabilities     ServerCapabilities `json:"capabilities"`
	Slots            []SlotState        `json:"slots,omitempty"`
	Healthy          bool               `json:"healthy"`
}

// DeploymentSpec describes the exact desired deployment to prepare, verify, and activate.
type DeploymentSpec struct {
	DeploymentID   string  `json:"deployment_id"`
	ArtifactSHA256 string  `json:"artifact_sha256,omitempty"`
	IsBase         bool    `json:"is_base"`
	AdapterID      string  `json:"adapter_id,omitempty"`
	BaseModel      string  `json:"base_model"`
	RequestModel   string  `json:"request_model"`
	PhysicalSlot   string  `json:"physical_slot,omitempty"`
	StagedPath     string  `json:"staged_path,omitempty"`
	GGUFPath       string  `json:"gguf_path,omitempty"`
	PEFTDir        string  `json:"peft_dir,omitempty"`
	Scale          float64 `json:"scale,omitempty"`
}

// BackendBinding is the concrete server binding returned by Prepare and passed to Verify/Activate/Retire.
type BackendBinding struct {
	DeploymentID   string `json:"deployment_id"`
	ArtifactSHA256 string `json:"artifact_sha256,omitempty"`
	IsBase         bool   `json:"is_base"`
	BackendKind    string `json:"backend_kind"`
	ServerIdentity string `json:"server_identity"`
	PhysicalSlot   string `json:"physical_slot,omitempty"`
	RequestModel   string `json:"request_model"`
	BaseModel      string `json:"base_model"`
	AdapterID      string `json:"adapter_id,omitempty"`
	Endpoint       string `json:"endpoint,omitempty"`
}

// ObservedState captures the live state read back from the serving backend after mutations or on startup.
type ObservedState struct {
	ServerIdentity     string      `json:"server_identity"`
	BaseModel          string      `json:"base_model"`
	BaseDigestSHA256   string      `json:"base_digest_sha256,omitempty"`
	ActiveDeploymentID string      `json:"active_deployment_id,omitempty"`
	ActiveArtifactSHA  string      `json:"active_artifact_sha256,omitempty"`
	ActiveIsBase       bool        `json:"active_is_base"`
	ActiveRequestModel string      `json:"active_request_model,omitempty"`
	Slots              []SlotState `json:"slots,omitempty"`
	Healthy            bool        `json:"healthy"`
	Ambiguous          bool        `json:"ambiguous,omitempty"`
	AmbiguityReason    string      `json:"ambiguity_reason,omitempty"`
}

// AdapterBackend separates serving deployment lifecycle from the generic LLM chat client.
type AdapterBackend interface {
	Inspect(ctx context.Context) (ServerState, error)
	Prepare(ctx context.Context, spec DeploymentSpec) (BackendBinding, error)
	Verify(ctx context.Context, binding BackendBinding) error
	Activate(ctx context.Context, binding BackendBinding) error
	Observe(ctx context.Context) (ObservedState, error)
	Retire(ctx context.Context, binding BackendBinding) error
}

// PreloadedSlotRecord binds a physical serving slot (e.g. llama-server --lora) to immutable digests.
type PreloadedSlotRecord struct {
	SlotID         int    `json:"slot_id"`
	Path           string `json:"path"`
	GGUFSHA256     string `json:"gguf_sha256,omitempty"`
	ManifestSHA256 string `json:"manifest_sha256,omitempty"`
	AdapterID      string `json:"adapter_id,omitempty"`
}

// ServingInventory is the trusted operator/launcher record binding a serving instance
// to its exact executable build, base model digest, quantization, startup arguments, and preloaded slots.
type ServingInventory struct {
	BackendKind      string                `json:"backend_kind"`
	InstanceID       string                `json:"instance_id"`
	Endpoint         string                `json:"endpoint"`
	ExecutableBuild  string                `json:"executable_build"`
	BaseModel        string                `json:"base_model"`
	BaseDigestSHA256 string                `json:"base_digest_sha256,omitempty"`
	HFModelID        string                `json:"hf_model_id,omitempty"`
	HFRevision       string                `json:"hf_revision,omitempty"`
	Quantization     string                `json:"quantization,omitempty"`
	StartupArgs      []string              `json:"startup_args,omitempty"`
	PreloadedSlots   []PreloadedSlotRecord `json:"preloaded_slots,omitempty"`
}

// ComputeServerIdentity derives a deterministic instance identity binding backend kind, instance ID,
// and base weights digest (or HF model@revision).
func (inv *ServingInventory) ComputeServerIdentity() string {
	if inv == nil {
		return ""
	}
	base := inv.BaseDigestSHA256
	if base != "" && len(base) > 16 {
		base = base[:16]
	} else if base == "" && inv.HFModelID != "" {
		rev := inv.HFRevision
		if len(rev) > 12 {
			rev = rev[:12]
		}
		base = inv.HFModelID + "@" + rev
	}
	return fmt.Sprintf("%s:%s:%s", strings.TrimSpace(inv.BackendKind), strings.TrimSpace(inv.InstanceID), base)
}

// ValidateServingInventory checks that required inventory identity and digest fields are well-formed.
func ValidateServingInventory(inv *ServingInventory) error {
	if inv == nil {
		return errors.New("serving inventory is required")
	}
	kind := strings.ToLower(strings.TrimSpace(inv.BackendKind))
	if kind == "" {
		return errors.New("serving inventory backend_kind is required")
	}
	if strings.TrimSpace(inv.InstanceID) == "" {
		return errors.New("serving inventory instance_id is required")
	}
	if strings.TrimSpace(inv.ExecutableBuild) == "" {
		return errors.New("serving inventory executable_build is required")
	}
	if strings.TrimSpace(inv.BaseModel) == "" {
		return errors.New("serving inventory base_model is required")
	}
	if err := validateServingEndpoint(inv.Endpoint); err != nil {
		return err
	}
	switch kind {
	case "llama-server", "llamacpp", "gguf", "vulkan":
		if _, err := requireSHA256(inv.BaseDigestSHA256, "base_digest_sha256"); err != nil {
			return err
		}
		seenSlot := make(map[int]struct{})
		for i, s := range inv.PreloadedSlots {
			if s.SlotID < 0 {
				return fmt.Errorf("preloaded_slots[%d].slot_id must be >= 0", i)
			}
			if _, dup := seenSlot[s.SlotID]; dup {
				return fmt.Errorf("duplicate preloaded slot_id %d", s.SlotID)
			}
			seenSlot[s.SlotID] = struct{}{}
			if strings.TrimSpace(s.Path) == "" {
				return fmt.Errorf("preloaded_slots[%d].path is required", i)
			}
			if s.GGUFSHA256 == "" && s.ManifestSHA256 == "" {
				return fmt.Errorf("preloaded_slots[%d] requires gguf_sha256 or manifest_sha256", i)
			}
			if s.GGUFSHA256 != "" {
				if _, err := requireSHA256(s.GGUFSHA256, fmt.Sprintf("preloaded_slots[%d].gguf_sha256", i)); err != nil {
					return err
				}
			}
			if s.ManifestSHA256 != "" {
				if _, err := requireSHA256(s.ManifestSHA256, fmt.Sprintf("preloaded_slots[%d].manifest_sha256", i)); err != nil {
					return err
				}
			}
		}
	case "vllm":
		if strings.TrimSpace(inv.HFModelID) == "" {
			return errors.New("vllm serving inventory hf_model_id is required")
		}
		if !rev40Re.MatchString(strings.TrimSpace(inv.HFRevision)) {
			return errors.New("vllm serving inventory hf_revision must be a 40-char lowercase hex commit")
		}
	default:
		return fmt.Errorf("unsupported serving inventory backend_kind %q", inv.BackendKind)
	}
	return nil
}

func validateServingEndpoint(raw string) error {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return errors.New("serving inventory endpoint is required")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return fmt.Errorf("invalid serving inventory endpoint: %w", err)
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return fmt.Errorf("serving inventory endpoint scheme must be http or https, got %q", u.Scheme)
	}
	if u.Host == "" || u.Hostname() == "" {
		return errors.New("serving inventory endpoint host is required")
	}
	if u.User != nil {
		return errors.New("serving inventory endpoint must not contain userinfo credentials")
	}
	if u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.Contains(trimmed, "#") {
		return errors.New("serving inventory endpoint must not contain query parameters or fragments")
	}
	if strings.HasSuffix(u.Host, ":") {
		return errors.New("serving inventory endpoint must not have an empty port")
	}
	if port := u.Port(); port != "" {
		n, pErr := strconv.Atoi(port)
		if pErr != nil || n < 1 || n > 65535 {
			return fmt.Errorf("serving inventory endpoint has invalid port %q", port)
		}
	}
	return nil
}

// LoadServingInventory reads and strictly validates a daemon-owned ServingInventory JSON file
// using an O_NOFOLLOW file descriptor to avoid TOCTOU races between checks and reading.
func LoadServingInventory(path string) (*ServingInventory, error) {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return nil, errors.New("serving inventory path is required")
	}
	clean := filepath.Clean(trimmed)
	fd, err := unix.Open(clean, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, fmt.Errorf("serving inventory file open failed: %w", err)
	}
	f := os.NewFile(uintptr(fd), clean)
	defer func() { _ = f.Close() }()

	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return nil, fmt.Errorf("serving inventory file stat failed: %w", err)
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG {
		return nil, fmt.Errorf("serving inventory file must be a regular file: %s", clean)
	}
	if int(st.Uid) != os.Geteuid() {
		return nil, fmt.Errorf("unsafe ownership on %s: uid=%d expected=%d", clean, st.Uid, os.Geteuid())
	}
	if st.Mode&0o077 != 0 {
		return nil, fmt.Errorf("unsafe permissions on %s: mode=%#o (must have no group/other bits)", clean, st.Mode&0o777)
	}

	raw, err := io.ReadAll(io.LimitReader(f, maxServingInventoryBytes+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > maxServingInventoryBytes {
		return nil, fmt.Errorf("serving inventory file exceeded %d bytes", maxServingInventoryBytes)
	}
	// Reject duplicate JSON keys and non-finite numbers via strictParseJSON.
	if _, err := strictParseJSON(raw, "serving_inventory"); err != nil {
		return nil, err
	}
	var inv ServingInventory
	if err := json.Unmarshal(raw, &inv); err != nil {
		return nil, fmt.Errorf("failed to parse serving inventory: %w", err)
	}
	if err := ValidateServingInventory(&inv); err != nil {
		return nil, err
	}
	return &inv, nil
}
