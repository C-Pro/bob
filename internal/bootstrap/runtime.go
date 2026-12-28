package bootstrap

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"bob/internal/agent"
	"bob/internal/agentapi"
	"bob/internal/agentstore"
	"bob/internal/config"
	"bob/internal/fsm"
	"bob/internal/llm"
	"bob/internal/memory"
	"bob/internal/sandbox"
	"bob/internal/sandbox/bwrap"
	"bob/internal/sandbox/docker"
	"bob/internal/sleep"
	"bob/internal/tools"
	"bob/internal/tools/tavily"
	"bob/internal/tools/websearch"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
)

// Options configures runtime initialization and optional subsystem overrides.
type Options struct {
	LLMClient       *llm.Client
	TeacherClient   *llm.Client
	LLMRouter       *llm.Router
	SystemOneClient *llm.SystemOneClient
	HTTPClient      *http.Client
	SessionLocker   *agent.SessionLocker
	EnableSandbox   *bool // If set, explicitly overrides cfg.SandboxEnabled
	Frontends       map[string]agentapi.Frontend
	Embedder        cortexdb.Embedder // Optional custom embedder (e.g. for testing)
}

// Runtime contains the shared core agent subsystems instantiated and wired together.
type Runtime struct {
	Config           *config.Config
	HTTPClient       *http.Client
	LLMClient        *llm.Client
	LLMRouter        *llm.Router
	SystemOneClient  *llm.SystemOneClient
	MemoryManager    *memory.Manager
	StoreProvider    *agentstore.MemoryStoreProvider
	ToolsRegistry    *tools.Registry
	WebSearchService *websearch.Service
	SandboxManager   *sandbox.Manager
	FSMEngine        *fsm.Engine
	AgentEngine      *agent.Engine
	SessionLocker    *agent.SessionLocker
	SleepAdapter     *SleepTargetAdapter
	SleepEngine      *sleep.Engine

	closeOnce sync.Once
	closeErr  error
}

// New creates and wires a new Runtime according to the provided configuration and options.
func New(cfg *config.Config, opts Options) (*Runtime, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}

	if cfg.DataDir != "" {
		if err := os.MkdirAll(cfg.DataDir, 0755); err != nil {
			return nil, fmt.Errorf("failed to create data directory %s: %w", cfg.DataDir, err)
		}
	}

	httpClient := opts.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 15 * time.Second}
	}

	llmClient := opts.LLMClient
	if llmClient == nil && cfg.PrimaryLLMConfigured() {
		llmClient = llm.NewClient(cfg, httpClient)
	}

	systemOneClient := opts.SystemOneClient
	if systemOneClient == nil && cfg.SystemOneEnabled() {
		var err error
		systemOneClient, err = llm.NewSystemOneClient(cfg, opts.HTTPClient)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize system1 client: %w", err)
		}
	}

	// Determine embedder
	embedder := opts.Embedder
	if embedder == nil {
		var err error
		embedder, err = ResolveEmbedder(cfg, httpClient, llmClient, systemOneClient)
		if err != nil {
			return nil, err
		}
	}

	memoryManager := memory.NewManager(cfg, embedder)
	if systemOneClient != nil {
		memoryManager.SetSystemOneConfig(systemOneClient, cfg.SystemOneEpisodesEnabled, cfg.SystemOneFallbackOnError)
	}
	storeProvider := agentstore.NewMemoryStoreProvider(memoryManager, cfg.DataDir)
	if cfg.KnowledgeMaxDiscoveryLimit > 0 {
		storeProvider.SetMaxDiscoveryLimit(cfg.KnowledgeMaxDiscoveryLimit)
	}
	if cfg.TrajectoryFlushDelay > 0 {
		storeProvider.SetTrajectoryFlushDelay(cfg.TrajectoryFlushDelay)
	}

	// Determine effective sandbox enablement
	enableSandbox := cfg.SandboxEnabled
	if opts.EnableSandbox != nil {
		enableSandbox = *opts.EnableSandbox
	}

	var sandboxManager *sandbox.Manager
	if enableSandbox {
		sbxCfg := cfg.SandboxConfig()
		sbxCfg.Enabled = true
		if cfg.DataDir != "" {
			sbxCfg.ProtectedPaths = append(sbxCfg.ProtectedPaths, filepath.Join(cfg.DataDir, "adapters"))
		}
		if sockPath, sErr := cfg.EffectiveAdapterSocketPath(); sErr == nil && sockPath != "" {
			sbxCfg.ProtectedPaths = append(sbxCfg.ProtectedPaths, sockPath, filepath.Dir(sockPath))
		}

		bwrapDriver := bwrap.NewDriverWithConfig(bwrap.Config{
			CPULimit:          sbxCfg.CPULimit,
			MemoryLimitMB:     sbxCfg.MemoryLimitMB,
			TasksMax:          sbxCfg.TasksMax,
			DataDir:           sbxCfg.DataDir,
			ProxyFwdPath:      sbxCfg.ProxyFwdPath,
			AllowRuntimeBuild: sbxCfg.AllowRuntimeBuild,
		})
		dockerDriver := docker.NewDriver(docker.Config{
			SocketPath:        sbxCfg.DockerSocket,
			AllowedImages:     sbxCfg.AllowedImages,
			RegistryAuth:      sbxCfg.RegistryAuth,
			CPULimit:          sbxCfg.CPULimit,
			MemoryLimitMB:     sbxCfg.MemoryLimitMB,
			TasksMax:          sbxCfg.TasksMax,
			DataDir:           sbxCfg.DataDir,
			HostDataDir:       sbxCfg.HostDataDir,
			ProxyFwdPath:      sbxCfg.ProxyFwdPath,
			AllowRuntimeBuild: sbxCfg.AllowRuntimeBuild,
		})
		sandboxManager = sandbox.NewManager(sbxCfg, []sandbox.Driver{bwrapDriver, dockerDriver})
	}

	var tavilyClient *tavily.Client
	if apiKey := strings.TrimSpace(cfg.TavilyAPIKey); apiKey != "" {
		tavilyClient = tavily.NewClient(apiKey, cfg.TavilyBaseURL, httpClient)
	}

	webSearchService := buildWebSearchService(cfg, tavilyClient, httpClient)

	toolsRegistry := tools.NewRegistry(tavilyClient, memoryManager, sandboxManager)
	toolsRegistry.SetWebSearchService(webSearchService)
	toolsRegistry.SetSchedulerStoreProvider(storeProvider)
	toolsRegistry.SetKnowledgeStoreProvider(storeProvider)
	toolsRegistry.SetKnowledgeSearcherProvider(storeProvider)
	if cfg.FSMCompactionEnabled {
		toolsRegistry.SetTaskHistoryProvider(storeProvider)
	}
	toolsRegistry.SetSchedulerLimits(
		cfg.SchedulerMinRunTimeout,
		cfg.SchedulerMaxRunTimeout,
		cfg.SchedulerMinMaxTurns,
		cfg.SchedulerMaxMaxTurns,
	)
	toolsRegistry.SetKnowledgeLimits(tools.KnowledgeBudgetLimits{
		MaxLoadedMemories:    cfg.KnowledgeMaxLoadedMemories,
		MaxLoadedMemoryBytes: cfg.KnowledgeMaxLoadedMemoryBytes,
		MaxLoadedSkills:      cfg.KnowledgeMaxLoadedSkills,
		MaxLoadedSkillBytes:  cfg.KnowledgeMaxLoadedSkillBytes,
	}, cfg.KnowledgeDefaultDiscoveryLimit, cfg.KnowledgeMaxDiscoveryLimit)
	toolsRegistry.SetMaxAttachmentSize(cfg.MaxAttachmentSizeBytes)

	sessionLocker := opts.SessionLocker
	if sessionLocker == nil {
		sessionLocker = agent.NewSessionLocker()
	}

	var fsmEngine *fsm.Engine
	var agentEngine *agent.Engine
	llmRouter := opts.LLMRouter

	if llmClient != nil {
		if llmRouter == nil {
			var rErr error
			if opts.TeacherClient != nil {
				llmRouter, rErr = llm.NewRouter(cfg, llmClient, opts.TeacherClient)
			} else {
				llmRouter, rErr = llm.NewRouterFromConfig(cfg, llmClient, httpClient)
			}
			if rErr != nil {
				if sandboxManager != nil {
					_ = sandboxManager.Close()
				}
				_ = memoryManager.Close()
				return nil, fmt.Errorf("failed to initialize LLM router: %w", rErr)
			}
		}
		fsmOpts := []fsm.EngineOption{
			fsm.WithDefaultModel(cfg.OpenAIModel),
			fsm.WithPollInterval(2 * time.Second),
			fsm.WithKnowledgeBudgetLimits(tools.KnowledgeBudgetLimits{
				MaxLoadedMemories:    cfg.KnowledgeMaxLoadedMemories,
				MaxLoadedMemoryBytes: cfg.KnowledgeMaxLoadedMemoryBytes,
				MaxLoadedSkills:      cfg.KnowledgeMaxLoadedSkills,
				MaxLoadedSkillBytes:  cfg.KnowledgeMaxLoadedSkillBytes,
			}),
			fsm.WithCompactionConfig(fsm.CompactionConfig{
				Enabled:            cfg.FSMCompactionEnabled,
				MinIterations:      cfg.FSMCompactionMinIterations,
				IntervalIterations: cfg.FSMCompactionIntervalIterations,
				TailIterations:     cfg.FSMCompactionTailIterations,
				SoftThresholdBytes: cfg.FSMCompactionSoftThresholdBytes,
				HardThresholdBytes: cfg.FSMCompactionHardThresholdBytes,
				ProbeTimeout:       cfg.FSMCompactionProbeTimeout,
				PressureOnly:       cfg.FSMCompactionPressureOnly,
			}),
			fsm.WithRunFinalizer(func(ctx context.Context, run *fsm.FSMRun) error {
				var errs []error
				if err := sandbox.RemoveRunCache(run.ID); err != nil {
					errs = append(errs, err)
				}
				if storeProvider != nil {
					isDM := run.ChatID != "townhall"
					tStore, err := storeProvider.GetTrajectoryStore(ctx, run.ChatID, isDM)
					if err != nil {
						slog.Warn("failed to resolve trajectory store in finalizer", "run_id", run.ID, "chatID", run.ChatID, "error", err)
						errs = append(errs, fmt.Errorf("failed to get trajectory store: %w", err))
					} else if tStore != nil {
						if err := tStore.ReconcileTerminalRuns(ctx); err != nil {
							slog.Warn("failed to reconcile terminal runs in finalizer", "run_id", run.ID, "error", err)
							errs = append(errs, fmt.Errorf("trajectory reconciliation error: %w", err))
						}
					}
				}
				return errors.Join(errs...)
			}),
		}
		if systemOneClient != nil {
			fsmOpts = append(fsmOpts,
				fsm.WithSystemOneClient(systemOneClient),
				fsm.WithSystemOneConfig(fsm.SystemOneControlConfig{
					CompactionEnabled:        cfg.SystemOneCompactionEnabled,
					CompactionDeferThreshold: cfg.SystemOneCompactionDeferThreshold,
					LoopGuardMode:            cfg.SystemOneLoopGuardMode,
					LoopGuardStallThreshold:  cfg.SystemOneLoopGuardStallThreshold,
					FallbackOnError:          cfg.SystemOneFallbackOnError,
				}),
			)
		}
		fsmEngine = fsm.NewEngine(storeProvider, llmRouter, toolsRegistry, fsmOpts...)

		var err error
		agentEngine, err = agent.NewEngine(agent.Dependencies{
			Config: agent.Config{
				DefaultModel:  cfg.OpenAIModel,
				MaxIterations: cfg.TownhallToolMaxIterations,
				LockTimeout:   30 * time.Second,
			},
			LLMClient:          llmRouter,
			FSMEngine:          fsmEngine,
			SessionLocker:      sessionLocker,
			Frontends:          opts.Frontends,
			TrajectoryProvider: storeProvider,
			TrajectoryDelay:    cfg.TrajectoryFlushDelay,
		})
		if err != nil {
			if sandboxManager != nil {
				_ = sandboxManager.Close()
			}
			_ = memoryManager.Close()
			return nil, fmt.Errorf("failed to initialize agent engine: %w", err)
		}

		// Register any provided frontends on fsmEngine
		for id, fe := range opts.Frontends {
			fsmEngine.RegisterFrontend(id, fe)
		}
	}

	if storeProvider != nil {
		reapCtx, reapCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer reapCancel()
		checker := func(ctx context.Context, meta sandbox.RunCacheMetadata) (bool, error) {
			if meta.DataDir != "" && meta.DataDir != cfg.DataDir {
				return false, nil
			}
			status, found, err := storeProvider.LookupRunStatus(ctx, meta.ChatID, meta.IsDM, meta.RunID)
			if err != nil {
				return false, err
			}
			if !found {
				return false, nil
			}
			return status.IsTerminal(), nil
		}
		if reaped, err := sandbox.ReapStaleCaches(reapCtx, checker, 24*time.Hour); err != nil {
			slog.Warn("failed to reap stale sandbox caches on startup", "error", err)
		} else if reaped > 0 {
			slog.Info("reaped stale sandbox caches on startup", "count", reaped)
		}
	}

	var sleepAdapter *SleepTargetAdapter
	var sleepEngine *sleep.Engine
	if storeProvider != nil {
		sleepAdapter = NewSleepTargetAdapter(storeProvider)
		var proposer sleep.Proposer
		llmProposer, propErr := sleep.NewLLMProposer(cfg, httpClient)
		if propErr != nil {
			if cfg.SleepEnabled {
				if agentEngine != nil {
					_ = agentEngine.Close()
				}
				if fsmEngine != nil {
					fsmEngine.Stop()
				}
				if sandboxManager != nil {
					_ = sandboxManager.Close()
				}
				_ = memoryManager.Close()
				return nil, fmt.Errorf("failed to initialize sleep proposer: %w", propErr)
			}
			slog.Debug("sleep proposer unconfigured; sleep engine initialized without proposer", "error", propErr)
		} else {
			proposer = llmProposer
			if cfg.SleepCrossOriginPrivateBlocked() {
				slog.Warn("sleep proposer uses a distinct origin without sleep.proposer_allow_cross_origin_private; DM reflection groups will be denied by privacy policy",
					"proposer_origin", cfg.SleepProposerOrigin(),
				)
			}
		}
		sleepEngine = sleep.NewEngine(cfg, sleepAdapter, proposer)
	}

	return &Runtime{
		Config:           cfg,
		HTTPClient:       httpClient,
		LLMClient:        llmClient,
		LLMRouter:        llmRouter,
		SystemOneClient:  systemOneClient,
		MemoryManager:    memoryManager,
		StoreProvider:    storeProvider,
		ToolsRegistry:    toolsRegistry,
		WebSearchService: webSearchService,
		SandboxManager:   sandboxManager,
		FSMEngine:        fsmEngine,
		AgentEngine:      agentEngine,
		SessionLocker:    sessionLocker,
		SleepAdapter:     sleepAdapter,
		SleepEngine:      sleepEngine,
	}, nil
}

// NewSleepWorker constructs a scheduled sleep Worker wired to the runtime's target adapter,
// engine, and interactive SessionLocker courtesy checker.
func (r *Runtime) NewSleepWorker(notifier sleep.DMNotifier) (*sleep.Worker, error) {
	if r == nil {
		return nil, errors.New("runtime cannot be nil")
	}
	return sleep.NewWorker(r.Config, r.SleepEngine, r.SleepAdapter, notifier, r.SessionLocker)
}

// ResolveEmbedder builds the configured embedder (remote LLM, System1, lazy local, or nil when disabled),
// matching bootstrap.New embedder selection semantics.
func ResolveEmbedder(cfg *config.Config, httpClient *http.Client, llmClient *llm.Client, systemOneClient *llm.SystemOneClient) (cortexdb.Embedder, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 15 * time.Second}
	}
	if llmClient == nil && cfg.PrimaryLLMConfigured() {
		llmClient = llm.NewClient(cfg, httpClient)
	}
	if systemOneClient == nil && cfg.SystemOneEnabled() {
		var err error
		systemOneClient, err = llm.NewSystemOneClient(cfg, httpClient)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize system1 client: %w", err)
		}
	}

	modelSetting := strings.ToLower(strings.TrimSpace(cfg.EmbeddingModel))
	switch {
	case modelSetting == "none" || modelSetting == "disabled" || modelSetting == "off":
		return nil, nil
	case modelSetting != "":
		embClient, err := llm.NewEmbeddingClient(cfg, httpClient, llmClient)
		if err != nil {
			return nil, err
		}
		if embClient == nil {
			return nil, nil
		}
		return llm.NewEmbedder(embClient, cfg.EmbeddingModel), nil
	case systemOneClient != nil && cfg.SystemOneEmbeddingsEnabled:
		sysEmb, err := llm.NewSystemOneEmbedder(systemOneClient, cfg.SystemOneEmbeddingDims, cfg.SystemOneMaxSeqLen, cfg.SystemOneFallbackOnError)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize system1 embedder: %w", err)
		}
		return sysEmb, nil
	default:
		if flag.Lookup("test.v") != nil && os.Getenv("BOB_MODELS_DIR") == "" && !memory.HasLocalModelInDir(cfg.DataDir) {
			return nil, nil
		}
		return llm.NewLazyLocalEmbedder(cfg), nil
	}
}

// ResolveManagementEmbedder resolves the configured embedder for live CLI/maintenance writes and fails
// loudly when a remote embedding_model is configured without an API key, preventing ready-with-NULL vectors.
func ResolveManagementEmbedder(cfg *config.Config, httpClient *http.Client) (cortexdb.Embedder, error) {
	emb, err := ResolveEmbedder(cfg, httpClient, nil, nil)
	if err != nil {
		return nil, err
	}
	modelSetting := strings.ToLower(strings.TrimSpace(cfg.EmbeddingModel))
	if modelSetting != "" && modelSetting != "none" && modelSetting != "disabled" && modelSetting != "off" && emb == nil {
		return nil, fmt.Errorf("embedding_model %q requires EMBEDDING_API_KEY or OpenAI/Gemini API credentials for live index updates", cfg.EmbeddingModel)
	}
	return emb, nil
}

// RegisterFrontend registers a frontend binding with both the AgentEngine and the FSMEngine.
func (r *Runtime) RegisterFrontend(id string, fe agentapi.Frontend) error {
	normID := strings.ToLower(strings.TrimSpace(id))
	if normID == "" {
		return errors.New("frontend ID cannot be empty")
	}
	if fe == nil {
		return errors.New("frontend cannot be nil")
	}

	if r.AgentEngine != nil {
		if err := r.AgentEngine.RegisterFrontend(normID, fe); err != nil {
			return err
		}
	}
	if r.FSMEngine != nil {
		r.FSMEngine.RegisterFrontend(normID, fe)
	}
	return nil
}

// Close gracefully stops runtime components in reverse dependency order:
// 1. Agent Engine (marks closed, rejects new runs)
// 2. FSM Engine (stops background loops)
// 3. Sandbox Manager (destroys active sandboxes)
// 4. Memory Manager (closes embedders and open SQLite databases)
func (r *Runtime) Close() error {
	r.closeOnce.Do(func() {
		var errs []error

		if r.AgentEngine != nil {
			if err := r.AgentEngine.Close(); err != nil {
				errs = append(errs, fmt.Errorf("error closing agent engine: %w", err))
			}
		}

		if r.FSMEngine != nil {
			r.FSMEngine.Stop()
		}

		if r.SandboxManager != nil {
			if err := r.SandboxManager.Close(); err != nil {
				errs = append(errs, fmt.Errorf("error closing sandbox manager: %w", err))
			}
		}

		if r.MemoryManager != nil {
			if err := r.MemoryManager.Close(); err != nil {
				errs = append(errs, fmt.Errorf("error closing memory manager: %w", err))
			}
		}

		if len(errs) > 0 {
			r.closeErr = errors.Join(errs...)
		}
	})
	return r.closeErr
}

func buildWebSearchService(cfg *config.Config, tavilyClient *tavily.Client, httpClient *http.Client) *websearch.Service {
	providerNames := cfg.WebSearchProviders
	if providerNames == nil {
		// Uninitialized Config structs (e.g. raw struct literals in unit tests) only wire
		// explicitly configured keyed/self-hosted providers instead of reaching live public fallbacks.
		// Production/CLI configs loaded via Defaults(), LoadFromEnv(), LoadFromFile(), or Validate()
		// populate WebSearchProviders explicitly.
		providerNames = []string{
			config.WebSearchProviderExa,
			config.WebSearchProviderTavily,
			config.WebSearchProviderParallel,
			config.WebSearchProviderSearXNG,
		}
	}

	providers := make([]websearch.SearchProvider, 0, len(providerNames))
	for _, rawName := range providerNames {
		switch strings.ToLower(strings.TrimSpace(rawName)) {
		case config.WebSearchProviderExa:
			if apiKey := strings.TrimSpace(cfg.ExaAPIKey); apiKey != "" {
				providers = append(providers, websearch.NewExaProvider(websearch.ExaConfig{
					APIKey:            apiKey,
					BaseURL:           cfg.ExaBaseURL,
					HTTPClient:        httpClient,
					QuotaCooldown:     cfg.TavilyQuotaCooldown,
					RateLimitCooldown: cfg.TavilyRateLimitCooldown,
				}))
			}
		case config.WebSearchProviderTavily:
			if tavilyClient != nil {
				providers = append(providers, websearch.NewTavilyProvider(tavilyClient, websearch.TavilyProviderConfig{
					QuotaCooldown:     cfg.TavilyQuotaCooldown,
					RateLimitCooldown: cfg.TavilyRateLimitCooldown,
				}))
			}
		case config.WebSearchProviderParallel:
			if apiKey := strings.TrimSpace(cfg.ParallelAPIKey); apiKey != "" {
				providers = append(providers, websearch.NewParallelProvider(websearch.ParallelConfig{
					APIKey:            apiKey,
					BaseURL:           cfg.ParallelBaseURL,
					HTTPClient:        httpClient,
					QuotaCooldown:     cfg.TavilyQuotaCooldown,
					RateLimitCooldown: cfg.TavilyRateLimitCooldown,
				}))
			}
		case config.WebSearchProviderSearXNG:
			if baseURL := strings.TrimSpace(cfg.SearXNGURL); baseURL != "" {
				providers = append(providers, websearch.NewSearXNGProvider(websearch.SearXNGConfig{
					BaseURL:    baseURL,
					HTTPClient: httpClient,
				}))
			}
		case config.WebSearchProviderWikipedia:
			providers = append(providers, websearch.NewWikipediaProvider(websearch.WikipediaConfig{
				HTTPClient: httpClient,
			}))
		}
	}

	return websearch.NewService(providers, websearch.ServiceConfig{})
}
