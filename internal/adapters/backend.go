package adapters

import (
	"context"
	"errors"
)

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
	DeploymentID   string `json:"deployment_id"`
	ArtifactSHA256 string `json:"artifact_sha256,omitempty"`
	IsBase         bool   `json:"is_base"`
	AdapterID      string `json:"adapter_id,omitempty"`
	BaseModel      string `json:"base_model"`
	RequestModel   string `json:"request_model"`
	PhysicalSlot   string `json:"physical_slot,omitempty"`
	StagedPath     string `json:"staged_path,omitempty"`
	GGUFPath       string `json:"gguf_path,omitempty"`
	PEFTDir        string `json:"peft_dir,omitempty"`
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
