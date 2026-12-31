package adapters

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// VLLMBackend manages dynamic PEFT LoRA adapters on vLLM via POST /v1/load_lora_adapter
// and /v1/unload_lora_adapter using immutable digest-derived unique model names.
type VLLMBackend struct {
	mu           sync.Mutex
	inv          *ServingInventory
	rootURL      string
	client       *backendHTTPClient
	activeModel  string
	activeSHA    string
	activeIsBase bool
	loadedByName map[string]string // lora_name -> manifest_sha256
}

// NewVLLMBackend validates inv and returns a vLLM PEFT runtime AdapterBackend.
func NewVLLMBackend(inv *ServingInventory, apiKey string, timeout time.Duration) (*VLLMBackend, error) {
	if err := ValidateServingInventory(inv); err != nil {
		return nil, err
	}
	if !strings.EqualFold(strings.TrimSpace(inv.BackendKind), "vllm") {
		return nil, fmt.Errorf("expected backend_kind 'vllm', got %q", inv.BackendKind)
	}
	return &VLLMBackend{
		inv:          inv,
		rootURL:      normalizeRootURL(inv.Endpoint),
		client:       newBackendHTTPClient(apiKey, timeout),
		activeModel:  inv.BaseModel,
		activeIsBase: true,
		loadedByName: make(map[string]string),
	}, nil
}

func vllmLoRAModelName(manifestSHA string) string {
	short := manifestSHA
	if len(short) > 16 {
		short = short[:16]
	}
	return "peso_lora_" + short
}

func (v *VLLMBackend) listModels(ctx context.Context) (map[string]bool, error) {
	var resp struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if _, err := v.client.doJSON(ctx, http.MethodGet, v.rootURL+"/v1/models", nil, &resp); err != nil {
		return nil, err
	}
	models := make(map[string]bool, len(resp.Data))
	for _, m := range resp.Data {
		models[strings.TrimSpace(m.ID)] = true
	}
	return models, nil
}

func (v *VLLMBackend) Inspect(ctx context.Context) (ServerState, error) {
	models, err := v.listModels(ctx)
	if err != nil {
		return ServerState{}, fmt.Errorf("vllm /v1/models inspection failed: %w", err)
	}
	serverID := v.inv.ComputeServerIdentity()
	v.mu.Lock()
	var slots []SlotState
	for name, sha := range v.loadedByName {
		if !models[name] {
			delete(v.loadedByName, name)
			continue
		}
		slots = append(slots, SlotState{
			SlotID:         name,
			ModelName:      name,
			ArtifactSHA256: sha,
			Active:         name == v.activeModel,
		})
	}
	v.mu.Unlock()
	return ServerState{
		BackendKind:     "vllm",
		Endpoint:        v.inv.Endpoint,
		ServerIdentity:  serverID,
		ExecutableBuild: v.inv.ExecutableBuild,
		BaseModel:       v.inv.BaseModel,
		Capabilities: ServerCapabilities{
			ArtifactFormat:      "peft",
			DynamicLoad:         true,
			PerRequestSelect:    true,
			GlobalScaleSwitch:   false,
			ConcurrentResidency: true,
			ServerIdentity:      serverID,
		},
		Slots:   slots,
		Healthy: models[v.inv.BaseModel],
	}, nil
}

func (v *VLLMBackend) Prepare(ctx context.Context, spec DeploymentSpec) (BackendBinding, error) {
	serverID := v.inv.ComputeServerIdentity()
	if spec.IsBase {
		models, err := v.listModels(ctx)
		if err != nil {
			return BackendBinding{}, err
		}
		if !models[v.inv.BaseModel] {
			return BackendBinding{}, fmt.Errorf("vllm base model %q not listed in /v1/models", v.inv.BaseModel)
		}
		return BackendBinding{
			DeploymentID:   spec.DeploymentID,
			IsBase:         true,
			BackendKind:    "vllm",
			ServerIdentity: serverID,
			PhysicalSlot:   v.inv.BaseModel,
			RequestModel:   v.inv.BaseModel,
			BaseModel:      v.inv.BaseModel,
			Endpoint:       v.inv.Endpoint,
		}, nil
	}

	sha, err := requireSHA256(spec.ArtifactSHA256, "artifact_sha256")
	if err != nil {
		return BackendBinding{}, err
	}
	peftDir := strings.TrimSpace(spec.PEFTDir)
	if peftDir == "" {
		return BackendBinding{}, fmt.Errorf("%w: PEFT directory is required for vLLM", ErrRequiresStaging)
	}
	for _, fname := range []string{"adapter_config.json", "adapter_model.safetensors"} {
		if _, err := os.Stat(filepath.Join(peftDir, fname)); err != nil {
			return BackendBinding{}, fmt.Errorf("vllm PEFT artifact %s missing: %w", fname, err)
		}
	}
	loraName := vllmLoRAModelName(sha)
	models, err := v.listModels(ctx)
	if err != nil {
		return BackendBinding{}, err
	}
	if models[loraName] {
		// Never adopt an untracked or conflicting pre-existing model name as weight provenance.
		v.mu.Lock()
		loadedSHA, tracked := v.loadedByName[loraName]
		v.mu.Unlock()
		if !tracked || loadedSHA != sha {
			return BackendBinding{}, fmt.Errorf("%w: vllm model %q already listed without matching tracked provenance", ErrBackendAmbiguous, loraName)
		}
	} else {
		payload := map[string]string{
			"lora_name": loraName,
			"lora_path": peftDir,
		}
		if _, err := v.client.doJSON(ctx, http.MethodPost, v.rootURL+"/v1/load_lora_adapter", payload, nil); err != nil {
			return BackendBinding{}, fmt.Errorf("vllm load_lora_adapter failed: %w", err)
		}
		models, err = v.listModels(ctx)
		if err != nil {
			return BackendBinding{}, err
		}
		if !models[loraName] {
			return BackendBinding{}, fmt.Errorf("vllm did not list loaded adapter %q in /v1/models", loraName)
		}
	}
	v.mu.Lock()
	v.loadedByName[loraName] = sha
	v.mu.Unlock()
	return BackendBinding{
		DeploymentID:   spec.DeploymentID,
		ArtifactSHA256: sha,
		IsBase:         false,
		BackendKind:    "vllm",
		ServerIdentity: serverID,
		PhysicalSlot:   loraName,
		RequestModel:   loraName,
		BaseModel:      v.inv.BaseModel,
		AdapterID:      spec.AdapterID,
		Endpoint:       v.inv.Endpoint,
	}, nil
}

func (v *VLLMBackend) Verify(ctx context.Context, binding BackendBinding) error {
	models, err := v.listModels(ctx)
	if err != nil {
		return err
	}
	modelName := binding.RequestModel
	if modelName == "" {
		modelName = v.inv.BaseModel
	}
	if !models[modelName] {
		if !binding.IsBase {
			v.mu.Lock()
			delete(v.loadedByName, modelName)
			v.mu.Unlock()
		}
		return fmt.Errorf("vllm model %q is not resident in /v1/models", modelName)
	}
	if !binding.IsBase {
		v.mu.Lock()
		loadedSHA, tracked := v.loadedByName[modelName]
		v.mu.Unlock()
		if !tracked || loadedSHA != binding.ArtifactSHA256 {
			return fmt.Errorf("%w: vllm model %q lacks matching tracked provenance", ErrBackendAmbiguous, modelName)
		}
	}
	return runCompletionSmokeProbe(ctx, v.client, v.rootURL, modelName)
}

func (v *VLLMBackend) Activate(ctx context.Context, binding BackendBinding) error {
	models, err := v.listModels(ctx)
	if err != nil {
		return err
	}
	modelName := binding.RequestModel
	if modelName == "" {
		modelName = v.inv.BaseModel
	}
	if !models[modelName] {
		return fmt.Errorf("cannot activate vllm model %q: not resident in /v1/models", modelName)
	}
	if !binding.IsBase {
		v.mu.Lock()
		loadedSHA, tracked := v.loadedByName[modelName]
		v.mu.Unlock()
		if !tracked || loadedSHA != binding.ArtifactSHA256 {
			return fmt.Errorf("%w: cannot activate vllm model %q without matching tracked provenance", ErrBackendAmbiguous, modelName)
		}
	}
	v.mu.Lock()
	v.activeModel = modelName
	v.activeSHA = binding.ArtifactSHA256
	v.activeIsBase = binding.IsBase
	v.mu.Unlock()
	return nil
}

func (v *VLLMBackend) Observe(ctx context.Context) (ObservedState, error) {
	serverID := v.inv.ComputeServerIdentity()
	models, err := v.listModels(ctx)
	if err != nil {
		return ObservedState{ServerIdentity: serverID, BaseModel: v.inv.BaseModel, Healthy: false}, err
	}
	v.mu.Lock()
	actModel := v.activeModel
	actSHA := v.activeSHA
	actIsBase := v.activeIsBase
	var slots []SlotState
	if models[v.inv.BaseModel] {
		slots = append(slots, SlotState{
			SlotID:    v.inv.BaseModel,
			ModelName: v.inv.BaseModel,
			Active:    actIsBase,
		})
	}
	for name, sha := range v.loadedByName {
		if !models[name] {
			// Evict vanished adapters so an externally reintroduced name cannot inherit stale provenance.
			delete(v.loadedByName, name)
			continue
		}
		slots = append(slots, SlotState{
			SlotID:         name,
			ModelName:      name,
			ArtifactSHA256: sha,
			Active:         name == actModel,
		})
	}
	actTrackedSHA, actTracked := v.loadedByName[actModel]
	v.mu.Unlock()

	if !actIsBase && !models[actModel] {
		// Server restarted or dropped the active LoRA; report mismatch so reconciliation fails closed to degraded.
		return ObservedState{
			ServerIdentity:     serverID,
			BaseModel:          v.inv.BaseModel,
			ActiveIsBase:       true,
			ActiveRequestModel: v.inv.BaseModel,
			Slots:              slots,
			Healthy:            models[v.inv.BaseModel],
		}, nil
	}
	if !actIsBase && (!actTracked || actTrackedSHA != actSHA) {
		// Active model name appeared without matching tracked provenance; fail closed as ambiguous.
		return ObservedState{
			ServerIdentity:     serverID,
			BaseModel:          v.inv.BaseModel,
			ActiveRequestModel: actModel,
			Slots:              slots,
			Healthy:            false,
			Ambiguous:          true,
			AmbiguityReason:    fmt.Sprintf("active vllm model %q lacks matching tracked provenance", actModel),
		}, nil
	}
	return ObservedState{
		ServerIdentity:     serverID,
		BaseModel:          v.inv.BaseModel,
		ActiveIsBase:       actIsBase,
		ActiveArtifactSHA:  actSHA,
		ActiveRequestModel: actModel,
		Slots:              slots,
		Healthy:            models[actModel],
	}, nil
}

func (v *VLLMBackend) Retire(ctx context.Context, binding BackendBinding) error {
	if binding.IsBase {
		return nil
	}
	modelName := binding.RequestModel
	if modelName == "" {
		return nil
	}
	if _, err := v.client.doJSON(ctx, http.MethodPost, v.rootURL+"/v1/unload_lora_adapter", map[string]string{"lora_name": modelName}, nil); err != nil {
		return fmt.Errorf("vllm unload_lora_adapter failed: %w", err)
	}
	v.mu.Lock()
	delete(v.loadedByName, modelName)
	v.mu.Unlock()
	return nil
}
