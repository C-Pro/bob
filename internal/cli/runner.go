package cli

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"runtime"
	"strings"
	"time"

	openai "github.com/sashabaranov/go-openai"

	"bob/internal/agentapi"
	"bob/internal/bootstrap"
	"bob/internal/knowledge"
	"bob/internal/llm"
	"bob/internal/prompt"
	"bob/internal/sandbox"
	"bob/internal/tools"
)

// SandboxSpec defines the parameters for provisioning a CLI execution sandbox.
type SandboxSpec struct {
	WorkspaceDir   string
	ReadOnly       bool
	Driver         string
	DockerImage    string
	NetworkMode    string
	AllowedDomains []string
	ExtraPaths     []string
	ProtectedPaths []string
}

// Options configures one-shot CLI execution.
type Options struct {
	Prompt           string
	Stdin            string
	Model            string
	Tier             string
	CLIExplicitTier2 bool
	MaxIterations    int
	Sandbox          *SandboxSpec
	Quiet            bool
	Timeout          time.Duration
	EvalSkillVersion string
	EvalSkillHash    string
}

type evalSkillManifestEntry struct {
	VersionID                            string `json:"version_id"`
	ItemID                               string `json:"item_id"`
	Revision                             int    `json:"revision"`
	Name                                 string `json:"name"`
	ContentHash                          string `json:"content_hash"`
	ExposureMode                         string `json:"exposure_mode"`
	CanonicalSkillFreeSystemPrompt       string `json:"canonical_skill_free_system_prompt"`
	CanonicalSkillFreeSystemPromptSHA256 string `json:"canonical_skill_free_system_prompt_sha256"`
}

type evalSkillContextManifest struct {
	SkillVersions []string               `json:"skill_versions"`
	EvalSkill     evalSkillManifestEntry `json:"eval_skill"`
}

func resolveEvalSkill(ctx context.Context, rt *bootstrap.Runtime, versionID, expectedHash string) (*prompt.CLIEvalSkill, error) {
	versionID = strings.TrimSpace(versionID)
	expectedHash = strings.TrimSpace(expectedHash)
	itemID, rev, err := knowledge.ParseVersionID(versionID)
	if err != nil {
		return nil, fmt.Errorf("invalid --eval-skill-version: %w", err)
	}
	if !strings.HasPrefix(itemID, knowledge.PrefixSkill) {
		return nil, fmt.Errorf("invalid --eval-skill-version %q: item ID must start with %q", versionID, knowledge.PrefixSkill)
	}
	if rt.StoreProvider == nil {
		return nil, errors.New("knowledge store provider is unavailable")
	}
	kStore, err := rt.StoreProvider.GetKnowledgeStore(ctx, "cli", true)
	if err != nil || kStore == nil {
		return nil, fmt.Errorf("failed to open cli knowledge store: %w", err)
	}
	item, err := kStore.GetItem(ctx, itemID)
	if err != nil {
		return nil, fmt.Errorf("skill item %q not found: %w", itemID, err)
	}
	ver, err := kStore.GetSkillVersion(ctx, versionID)
	if err != nil {
		return nil, fmt.Errorf("skill version %q not found: %w", versionID, err)
	}
	if item.Kind != knowledge.KindSkill {
		return nil, fmt.Errorf("item %q has kind %q, expected %q", item.ID, item.Kind, knowledge.KindSkill)
	}
	if item.Status != knowledge.ItemStatusActive {
		return nil, fmt.Errorf("skill item %q status is %q, expected %q", item.ID, item.Status, knowledge.ItemStatusActive)
	}
	if item.ChatID != "cli" || item.UserID != "local" {
		return nil, fmt.Errorf("skill item %q scope (%s/%s) is not cli/local", item.ID, item.ChatID, item.UserID)
	}
	if item.ActiveVersionID != ver.ID {
		return nil, fmt.Errorf("skill version %q is not active version %q", ver.ID, item.ActiveVersionID)
	}
	if ver.ID != versionID || ver.ItemID != item.ID || ver.Revision != rev {
		return nil, fmt.Errorf("skill version metadata mismatch for %q", versionID)
	}
	if ver.Status != knowledge.VersionStatusApproved {
		return nil, fmt.Errorf("skill version %q status is %q, expected %q", ver.ID, ver.Status, knowledge.VersionStatusApproved)
	}
	if ver.Provenance.ChatID != "cli" || ver.Provenance.UserID != "local" {
		return nil, fmt.Errorf("skill version %q provenance scope (%s/%s) is not cli/local", ver.ID, ver.Provenance.ChatID, ver.Provenance.UserID)
	}
	if strings.TrimSpace(ver.InstructionsMarkdown) == "" {
		return nil, fmt.Errorf("skill version %q has empty instructions_markdown", ver.ID)
	}
	computedHash := knowledge.ComputeContentHash(ver.InstructionsMarkdown)
	storedHash := strings.ToLower(strings.TrimSpace(ver.Provenance.ContentHash))
	if storedHash == "" || computedHash != storedHash {
		return nil, fmt.Errorf("skill version %q content_hash mismatch: computed=%s stored=%s", ver.ID, computedHash, storedHash)
	}
	if expectedHash != "" && !strings.EqualFold(computedHash, expectedHash) {
		return nil, fmt.Errorf("skill version %q content_hash %s does not match --eval-skill-hash %s", ver.ID, computedHash, expectedHash)
	}
	return &prompt.CLIEvalSkill{
		VersionID:            ver.ID,
		ItemID:               item.ID,
		Revision:             ver.Revision,
		Name:                 ver.Name,
		Description:          ver.Description,
		ContentHash:          computedHash,
		InstructionsMarkdown: ver.InstructionsMarkdown,
	}, nil
}

func handleContextError(ctx context.Context, err error, timeout time.Duration, stderr io.Writer) (int, bool) {
	if ctx.Err() != nil {
		if errors.Is(ctx.Err(), context.Canceled) {
			return 130, true
		}
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			if timeout > 0 {
				_, _ = fmt.Fprintf(stderr, "Error: execution timed out after %v (--timeout)\n", timeout)
			} else {
				_, _ = fmt.Fprintln(stderr, "Error: execution timed out")
			}
			return 1, true
		}
	}
	if errors.Is(err, context.Canceled) {
		return 130, true
	}
	return 0, false
}

func generateRunID() string {
	b := make([]byte, 8)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("run_%d_%d", time.Now().UnixNano(), time.Now().Unix())
	}
	return fmt.Sprintf("run_%d_%x", time.Now().Unix(), b)
}

// Run executes a one-shot CLI turn and returns an exit code:
// 0: success
// 1: runtime failure (tool error, LLM failure, sandbox provisioning error, etc.)
// 2: usage / validation error (empty prompt, invalid parameters)
// 130: interrupted / canceled (SIGINT / SIGTERM / context cancellation)
func Run(ctx context.Context, rt *bootstrap.Runtime, opts Options, stdout, stderr io.Writer) int {
	if stdout == nil || stderr == nil {
		return 1
	}
	if rt == nil || rt.AgentEngine == nil || rt.ToolsRegistry == nil {
		_, _ = fmt.Fprintln(stderr, "Error: runtime is not initialized")
		return 1
	}

	userPrompt := opts.Prompt
	if userPrompt == "-" {
		userPrompt = opts.Stdin
	} else if opts.Stdin != "" {
		fence := "```"
		for strings.Contains(opts.Stdin, fence) {
			fence += "`"
		}
		if userPrompt != "" {
			userPrompt = userPrompt + "\n\n" + fence + "\n" + opts.Stdin + "\n" + fence
		} else {
			userPrompt = fence + "\n" + opts.Stdin + "\n" + fence
		}
	}

	if strings.TrimSpace(userPrompt) == "" {
		_, _ = fmt.Fprintln(stderr, "Error: prompt cannot be empty")
		return 2
	}

	if rt.Config != nil && rt.Config.MaxAttachmentSizeBytes > 0 && int64(len(opts.Stdin)) > rt.Config.MaxAttachmentSizeBytes {
		_, _ = fmt.Fprintf(stderr, "Error: stdin exceeds maximum allowed size (%d bytes)\n", rt.Config.MaxAttachmentSizeBytes)
		return 2
	}

	outWriter := NewOutputWriter(stdout)
	progress := NewProgressRenderer(outWriter, opts.Quiet)
	defer progress.Close()

	// Authorize knowledge tools for CLI session
	rt.ToolsRegistry.SetDMAuthorizer(func(ctx context.Context, chatID, userID string) error {
		return nil
	})

	runID := generateRunID()

	var execTool *tools.ExecTool
	var effectiveDriver string
	var effectiveNet string
	var effectiveImage string
	if opts.Sandbox != nil {
		if rt.SandboxManager == nil {
			_, _ = fmt.Fprintln(stderr, "Error: sandbox manager is not enabled or available")
			return 1
		}

		effectiveDriver = opts.Sandbox.Driver
		if effectiveDriver == "" && rt.Config != nil {
			effectiveDriver = rt.Config.SandboxDefaultDriver
		}
		if effectiveDriver == "" {
			effectiveDriver = "bwrap"
		}
		effectiveImage = opts.Sandbox.DockerImage
		if effectiveImage == "" && rt.Config != nil {
			effectiveImage = rt.Config.SandboxDockerImage
		}
		effectiveNet = opts.Sandbox.NetworkMode
		if effectiveNet == "" {
			effectiveNet = "none"
		}
		lifetime := 30 * time.Minute
		if rt.Config != nil && rt.Config.SandboxMaxLifetime > 0 {
			lifetime = rt.Config.SandboxMaxLifetime
		}
		if opts.Timeout > lifetime {
			lifetime = opts.Timeout
		}

		params := sandbox.ProvisionParams{
			Driver:            sandbox.DriverType(effectiveDriver),
			DockerImage:       effectiveImage,
			NetworkMode:       sandbox.NetworkMode(effectiveNet),
			AllowedDomains:    opts.Sandbox.AllowedDomains,
			WorkspaceDir:      opts.Sandbox.WorkspaceDir,
			WorkspaceReadOnly: opts.Sandbox.ReadOnly,
			Lifetime:          lifetime,
			ExtraPaths:        opts.Sandbox.ExtraPaths,
			ProtectedPaths:    opts.Sandbox.ProtectedPaths,
			RunID:             runID,
			IsDM:              true,
		}

		_, err := rt.SandboxManager.Provision(ctx, "local", "cli", params)
		if err != nil {
			if code, handled := handleContextError(ctx, err, opts.Timeout, stderr); handled {
				return code
			}
			_, _ = fmt.Fprintf(stderr, "Error provisioning sandbox: %v\n", err)
			return 1
		}
		defer func() {
			if rt.SandboxManager != nil {
				destroyCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer cancel()
				if err := rt.SandboxManager.Destroy(destroyCtx, "local"); err != nil {
					slog.Warn("error destroying sandbox during cleanup", "error", err)
				}
			}
			_ = sandbox.RemoveRunCache(runID)
		}()

		defaultTimeout := 1 * time.Minute
		if rt.Config != nil && rt.Config.SandboxDefaultExecTimeout > 0 {
			defaultTimeout = rt.Config.SandboxDefaultExecTimeout
		}
		maxTimeout := 10 * time.Minute
		if rt.Config != nil && rt.Config.SandboxMaxExecTimeout > 0 {
			maxTimeout = rt.Config.SandboxMaxExecTimeout
		}
		mountMode := "ro"
		if !opts.Sandbox.ReadOnly {
			mountMode = "rw"
		}
		execTool = tools.NewExecTool(rt.SandboxManager, "local", tools.ExecToolInfo{
			Driver:             effectiveDriver,
			WorkspaceMount:     mountMode,
			Network:            effectiveNet,
			DefaultExecTimeout: defaultTimeout,
			MaxExecTimeout:     maxTimeout,
		})
	}

	fe := NewFrontend(rt.ToolsRegistry, rt.SandboxManager, execTool, progress, effectiveNet)
	if err := rt.RegisterFrontend("cli", fe); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error registering frontend: %v\n", err)
		return 1
	}

	model := opts.Model
	if model == "" && rt.Config != nil {
		model = rt.Config.OpenAIModel
	}
	maxIter := opts.MaxIterations
	if maxIter <= 0 {
		if rt.Config != nil && rt.Config.CLIMaxIterations > 0 {
			maxIter = rt.Config.CLIMaxIterations
		} else {
			maxIter = 20
		}
	}

	runDesc := agentapi.RunDescriptor{
		RunID: runID,
		Session: agentapi.SessionRef{
			FrontendID: "cli",
			SessionID:  "cli",
			ScopeID:    "cli",
			IsDM:       true,
		},
		Actor: agentapi.Actor{
			ID: "local",
		},
		Kind:             agentapi.Interactive,
		Model:            model,
		MaxIterations:    maxIter,
		RequestedTier:    strings.ToLower(strings.TrimSpace(opts.Tier)),
		CLIExplicitTier2: opts.CLIExplicitTier2 && strings.EqualFold(strings.TrimSpace(opts.Tier), "tier2"),
		Metadata: map[string]string{
			"disable_volatile_fallback": "true",
		},
	}

	bindings, err := fe.Bind(ctx, runDesc)
	if err != nil {
		if code, handled := handleContextError(ctx, err, opts.Timeout, stderr); handled {
			return code
		}
		_, _ = fmt.Fprintf(stderr, "Error binding frontend: %v\n", err)
		return 1
	}

	toolDefs, err := bindings.Tools.Definitions(ctx)
	if err != nil {
		if code, handled := handleContextError(ctx, err, opts.Timeout, stderr); handled {
			return code
		}
		_, _ = fmt.Fprintf(stderr, "Error getting tool definitions: %v\n", err)
		return 1
	}

	var sbInfo *prompt.CLISandboxInfo
	if opts.Sandbox != nil {
		sbInfo = &prompt.CLISandboxInfo{
			HostWorkspace:     opts.Sandbox.WorkspaceDir,
			WorkspaceReadOnly: opts.Sandbox.ReadOnly,
			Driver:            effectiveDriver,
			Network:           effectiveNet,
		}
	}

	var kInfo *prompt.CLIKnowledgeInfo
	if rt.StoreProvider != nil {
		if kStore, err := rt.StoreProvider.GetKnowledgeStore(ctx, "cli", true); err == nil && kStore != nil {
			if counts, err := kStore.ActiveCountsForOwner(ctx, "cli", "local"); err == nil {
				var skillCatalog []prompt.CLISkillSummary
				if entries, err := kStore.ListActiveSkillCatalog(ctx, "cli", "local", prompt.MaxCLISkillCatalogItems); err == nil {
					skillCatalog = make([]prompt.CLISkillSummary, 0, len(entries))
					for _, e := range entries {
						skillCatalog = append(skillCatalog, prompt.CLISkillSummary{
							ItemID:      e.ItemID,
							Name:        e.Name,
							Description: e.Description,
							Triggers:    e.Triggers,
						})
					}
				} else {
					slog.Warn("failed to load active skill catalog for CLI prompt", "error", err)
				}
				kInfo = &prompt.CLIKnowledgeInfo{
					MemoryCount: counts.MemoryCount,
					SkillCount:  counts.SkillCount,
					Skills:      skillCatalog,
				}
			}
		}
	}
	if kInfo == nil {
		kInfo = &prompt.CLIKnowledgeInfo{
			MemoryCount: 0,
			SkillCount:  0,
		}
	}

	var evalSkill *prompt.CLIEvalSkill
	if strings.TrimSpace(opts.EvalSkillVersion) != "" {
		var skillErr error
		evalSkill, skillErr = resolveEvalSkill(ctx, rt, opts.EvalSkillVersion, opts.EvalSkillHash)
		if skillErr != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %v\n", skillErr)
			return 1
		}
	}

	now := time.Now()
	zone, _ := now.Zone()
	promptCtx := prompt.CLIPromptContext{
		Now:       now,
		TZ:        zone,
		OS:        runtime.GOOS,
		Tools:     toolDefs,
		Sandbox:   sbInfo,
		Knowledge: kInfo,
		EvalSkill: evalSkill,
	}
	sysPrompt := prompt.RenderCLI(promptCtx)

	if evalSkill != nil {
		skillFreePrompt := prompt.RenderCLIWithoutEvalSkill(promptCtx)
		skillFreeHash := knowledge.ComputeContentHash(skillFreePrompt)
		manifest := evalSkillContextManifest{
			SkillVersions: []string{evalSkill.VersionID},
			EvalSkill: evalSkillManifestEntry{
				VersionID:                            evalSkill.VersionID,
				ItemID:                               evalSkill.ItemID,
				Revision:                             evalSkill.Revision,
				Name:                                 evalSkill.Name,
				ContentHash:                          evalSkill.ContentHash,
				ExposureMode:                         "eval_skill_injected",
				CanonicalSkillFreeSystemPrompt:       skillFreePrompt,
				CanonicalSkillFreeSystemPromptSHA256: skillFreeHash,
			},
		}
		manifestBytes, marshalErr := json.Marshal(manifest)
		if marshalErr != nil {
			_, _ = fmt.Fprintf(stderr, "Error marshaling eval skill context manifest: %v\n", marshalErr)
			return 1
		}
		runDesc.Metadata["context_manifest"] = string(manifestBytes)
		runDesc.Metadata["active_skills"] = evalSkill.VersionID
	}

	turn := agentapi.Turn{
		Run:          runDesc,
		SystemPrompt: sysPrompt,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleUser,
				Content: userPrompt,
			},
		},
		Deliver: false,
	}

	res, err := rt.AgentEngine.Run(ctx, turn)
	if err != nil {
		if code, handled := handleContextError(ctx, err, opts.Timeout, stderr); handled {
			return code
		}
		var timeoutErr *llm.TimeoutError
		if errors.As(err, &timeoutErr) {
			_, _ = fmt.Fprintf(stderr, "Error: %v\n", timeoutErr)
			return 1
		}
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}

	if err := outWriter.WriteFinalAnswer(res.Content); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error writing output: %v\n", err)
		return 1
	}
	if err := outWriter.Err(); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error writing output: %v\n", err)
		return 1
	}

	return 0
}
