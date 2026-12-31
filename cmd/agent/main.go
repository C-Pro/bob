package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"bob/internal/adapters"
	"bob/internal/agentstore"
	"bob/internal/backup"
	"bob/internal/bootstrap"
	"bob/internal/config"
	"bob/internal/gateway"
	"bob/internal/geoip"
	"bob/internal/llm"
	"bob/internal/memory"
	"bob/internal/objectstore"
	"bob/internal/sleep"
	"bob/internal/store"
	"bob/internal/trajectory"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
)

const mainDBFname = "bob.db"

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	regenerateFlag := flag.Bool("regenerate-vectors", false, "Regenerate vector embeddings for all memory chunks across all chat databases in DATA_DIR and exit")
	reembedFlag := flag.Bool("reembed", false, "Alias for -regenerate-vectors")
	initDBFlag := flag.Bool("init-db", false, "Skip S3 database recovery on startup and initialize fresh empty databases")
	backupFlag := flag.Bool("backup", false, "Trigger an immediate full backup of all databases to S3 and exit")
	verifyBackupFlag := flag.Bool("verify-backup", false, "Download, decrypt, and integrity-check the latest S3 backup generation and exit")
	restoreBackupDirFlag := flag.String("restore-backup-dir", "", "With -verify-backup, write verified decrypted databases into an empty target directory")
	sleepFlag := flag.Bool("sleep", false, "Run a one-shot non-parametric sleep consolidation and maintenance pass across active databases and exit")
	sleepDryRunFlag := flag.Bool("sleep-dry-run", false, "Run read-only sleep inspection without writing to any database or invoking an LLM")
	sleepRetryFailedFlag := flag.Bool("sleep-retry-failed", false, "With -sleep (or -sleep-dry-run), reset failed consolidation trajectories for retry")
	sleepChatFlag := flag.String("sleep-chat", "", "Limit -sleep / -sleep-dry-run / -sleep-prune-graph to a specific canonical chat ID")
	sleepPruneGraphFlag := flag.Bool("sleep-prune-graph", false, "Prune junk entities from CortexDB knowledge graphs across targeted databases and exit")
	dataDirFlag := flag.String("data-dir", "", "Override DATA_DIR directory path")
	flag.Parse()

	cfg, err := config.LoadFromEnv()
	if err != nil {
		slog.Error("failed to load configuration", "error", err)
		os.Exit(1)
	}
	if *dataDirFlag != "" {
		cfg.DataDir = *dataDirFlag
	}

	if *regenerateFlag || *reembedFlag {
		slog.Info("running vector regeneration tool")
		embedder, modelName, cleanup, embErr := resolveRegenerateEmbedder(cfg, nil)
		if embErr != nil {
			slog.Error("failed to initialize embedder for vector regeneration", "error", embErr)
			os.Exit(1)
		}
		defer cleanup()

		slog.Info("starting vector regeneration", "dataDir", cfg.DataDir, "model", modelName, "dim", embedder.Dim())
		report, err := memory.RegenerateAllVectors(ctx, cfg, embedder, llm.SystemOneMaxBatchSize)
		if err != nil {
			slog.Error("vector regeneration failed", "error", err)
			os.Exit(1)
		}
		slog.Info("vector regeneration completed",
			"databases", report.TotalDatabases,
			"chunks", report.TotalChunks,
			"reembedded", report.Reembedded,
			"failed", report.Failed,
		)
		if report.Failed > 0 {
			slog.Warn("some memory chunks failed to re-embed", "errors", report.Errors)
			os.Exit(1)
		}
		return
	}

	if *sleepFlag || *sleepDryRunFlag || *sleepPruneGraphFlag {
		if *sleepRetryFailedFlag && !*sleepFlag && !*sleepDryRunFlag {
			slog.Error("-sleep-retry-failed requires -sleep or -sleep-dry-run")
			os.Exit(2)
		}
		opts := sleepCLIOptions{
			RunSleep:    *sleepFlag,
			DryRun:      *sleepDryRunFlag,
			RetryFailed: *sleepRetryFailedFlag,
			ChatFilter:  strings.TrimSpace(*sleepChatFlag),
			PruneGraph:  *sleepPruneGraphFlag,
		}
		if err := runSleepCLI(ctx, cfg, nil, opts, os.Stdout); err != nil {
			slog.Error("sleep CLI pass failed", "error", err)
			os.Exit(1)
		}
		return
	}
	if strings.TrimSpace(*sleepChatFlag) != "" {
		slog.Error("-sleep-chat requires -sleep, -sleep-dry-run, or -sleep-prune-graph")
		os.Exit(2)
	}
	if *sleepRetryFailedFlag {
		slog.Error("-sleep-retry-failed requires -sleep or -sleep-dry-run")
		os.Exit(2)
	}

	// Initialize S3 object storage client if configured
	var objClient *objectstore.Client
	if cfg.S3Enabled() {
		objClient, err = objectstore.New(objectstore.Config{
			Endpoint:  cfg.S3Endpoint,
			Region:    cfg.S3Region,
			Bucket:    cfg.S3Bucket,
			AccessKey: cfg.S3AccessKey,
			SecretKey: cfg.S3SecretKey,
			PathStyle: cfg.S3PathStyle,
		})
		if err != nil {
			slog.Error("failed to initialize object storage client", "error", err)
			os.Exit(1)
		}
	}

	// Initialize S3 object storage client for trajectory export if enabled
	var trajObjClient *objectstore.Client
	if cfg.TrajectoryEnabled {
		trajBucket := cfg.TrajectoryBucket()
		trajObjClient, err = objectstore.New(objectstore.Config{
			Endpoint:  cfg.S3Endpoint,
			Region:    cfg.S3Region,
			Bucket:    trajBucket,
			AccessKey: cfg.S3AccessKey,
			SecretKey: cfg.S3SecretKey,
			PathStyle: cfg.S3PathStyle,
		})
		if err != nil {
			slog.Error("failed to initialize trajectory object storage client", "error", err)
			os.Exit(1)
		}
	}

	if strings.TrimSpace(*restoreBackupDirFlag) != "" && !*verifyBackupFlag {
		slog.Error("-restore-backup-dir requires -verify-backup")
		os.Exit(2)
	}

	// On-demand backup verification / offline restore via CLI flag
	if *verifyBackupFlag {
		if objClient == nil {
			slog.Error("S3 object storage is not configured; cannot verify database backup")
			os.Exit(1)
		}
		if err := cfg.Validate(false); err != nil {
			slog.Error("configuration validation failed for backup verification", "error", err)
			os.Exit(1)
		}

		slog.Info("verifying latest database backup generation in object storage", "bucket", cfg.S3Bucket, "prefix", cfg.S3BackupPrefix)
		manifest, err := backup.VerifyBackup(ctx, cfg, objClient, strings.TrimSpace(*restoreBackupDirFlag))
		if err != nil {
			slog.Error("backup verification failed", "error", err)
			os.Exit(1)
		}
		slog.Info("backup verification completed successfully",
			"revision", manifest.Revision,
			"generation", manifest.CurrentGeneration,
			"databases", len(manifest.Generations[0].Databases),
		)
		return
	}

	// On-demand backup execution via CLI flag
	if *backupFlag {
		if objClient == nil {
			slog.Error("S3 object storage is not configured; cannot take database backup")
			os.Exit(1)
		}
		if err := cfg.Validate(false); err != nil {
			slog.Error("configuration validation failed for backup", "error", err)
			os.Exit(1)
		}

		slog.Info("executing on-demand database backup to object storage", "bucket", cfg.S3Bucket, "prefix", cfg.S3BackupPrefix)
		scheduler := backup.NewScheduler(cfg, objClient, nil)
		if err := scheduler.DoBackup(ctx); err != nil {
			slog.Error("on-demand backup failed", "error", err)
			os.Exit(1)
		}
		slog.Info("on-demand database backup completed successfully")
		return
	}

	slog.Info("starting Besedka AI Agent service")

	if err := cfg.ValidateBesedka(true); err != nil {
		slog.Error("configuration validation failed", "error", err)
		os.Exit(1)
	}

	usableSearchProviders := cfg.UsableWebSearchProviders()
	slog.Info("configuration loaded",
		"botHandle", cfg.BotHandle,
		"besedkaURL", cfg.BesedkaURL,
		"openAIModel", cfg.OpenAIModel,
		"openAIBaseURL", cfg.OpenAIBaseURL,
		"reasoningEffort", cfg.LLMReasoningEffort,
		"embeddingModel", cfg.EmbeddingModel,
		"dedicatedEmbeddingEndpoint", cfg.HasDedicatedEmbeddingEndpoint(),
		"system1Enabled", cfg.SystemOneEnabled(),
		"system1Protocol", cfg.EffectiveSystemOneProtocol(),
		"webSearchEnabled", len(usableSearchProviders) > 0,
		"webSearchProviders", usableSearchProviders,
		"townhallMaxParagraphs", cfg.TownhallMaxParagraphs,
		"dmMaxParagraphs", cfg.DMMaxParagraphs,
		"msgRingBufferSize", cfg.MsgRingBufferSize,
		"dataDir", cfg.DataDir,
		"dbPath", cfg.DBPath(mainDBFname),
		"s3Enabled", cfg.S3Enabled(),
		"schedulerMinRunTimeout", cfg.SchedulerMinRunTimeout,
		"schedulerMaxRunTimeout", cfg.SchedulerMaxRunTimeout,
		"schedulerMinMaxTurns", cfg.SchedulerMinMaxTurns,
		"schedulerMaxMaxTurns", cfg.SchedulerMaxMaxTurns,
	)

	// Recover databases from object storage if missing locally (or enforce pending restore journal)
	if objClient != nil {
		recovered, err := backup.RecoverDBsIfMissing(ctx, cfg, objClient, *initDBFlag)
		if err != nil {
			slog.Error("database recovery from object storage failed", "error", err)
			os.Exit(1)
		} else if recovered {
			slog.Info("database recovery from object storage completed", "dataDir", cfg.DataDir)
		}
	} else if err := backup.CheckNoPendingRestoreJournal(cfg.DataDir); err != nil {
		slog.Error("pending restore journal blocks startup without S3 configuration", "error", err)
		os.Exit(1)
	}

	// Initialize SQLite database storage
	st, err := store.OpenOrCreate(cfg.DBPath(mainDBFname))
	if err != nil {
		slog.Error("failed to initialize SQLite database", "error", err)
		os.Exit(1)
	}
	defer func() {
		if err := st.Close(); err != nil {
			slog.Error("error closing SQLite database", "error", err)
		}
	}()

	schemaVer, err := st.GetSchemaVersion(ctx)
	if err != nil {
		slog.Error("failed to query database schema version", "error", err)
		os.Exit(1)
	}
	slog.Info("database storage initialized", "path", cfg.DBPath(mainDBFname), "schemaVersion", schemaVer)

	httpClient := &http.Client{Timeout: 15 * time.Second}

	// Query server GEOIP location on startup (random round-robin across providers, up to 3 attempts)
	loc, err := geoip.FetchLocation(ctx, httpClient)
	if err != nil {
		slog.Warn("could not determine server location via GEOIP", "error", err)
	} else if loc != nil {
		slog.Info("server location determined via GEOIP", "lat", loc.Lat, "lng", loc.Lng)
	}

	rt, err := bootstrap.New(cfg, bootstrap.Options{
		HTTPClient: httpClient,
	})
	if err != nil {
		slog.Error("failed to initialize runtime", "error", err)
		os.Exit(1)
	}
	defer func() { _ = rt.Close() }()

	// Reconcile host-local adapter lifecycle state strictly BEFORE background workers, FSM recovery, or gateway traffic.
	var adapterReg *adapters.Registry
	var adapterMgr *adapters.LifecycleManager
	var adapterIPC *adapters.IPCServer
	if cfg.AdapterIPCEnabled {
		sockPath, sockErr := cfg.EffectiveAdapterSocketPath()
		if sockErr != nil {
			slog.Error("invalid adapter IPC socket configuration", "error", sockErr)
			_ = rt.Close()
			os.Exit(1)
		}
		adapterReg, err = adapters.OpenRegistry(ctx, cfg.DataDir)
		if err != nil {
			slog.Error("failed to open adapter lifecycle registry", "error", err)
			_ = rt.Close()
			os.Exit(1)
		}
		defer func() { _ = adapterReg.Close() }()
		adapterStore, stgErr := adapters.NewStagingStore(cfg.DataDir)
		if stgErr != nil {
			slog.Error("failed to open adapter staging store", "error", stgErr)
			_ = adapterReg.Close()
			_ = rt.Close()
			os.Exit(1)
		}
		var activeRunsFn adapters.ActiveRunsProvider
		if rt.FSMEngine != nil {
			activeRunsFn = rt.FSMEngine.ActivePinnedDeploymentIDs
		}
		adapterMgr, err = adapters.NewLifecycleManager(adapters.LifecycleConfig{
			DataDir:            cfg.DataDir,
			Backend:            unconfiguredBackend{baseModel: cfg.OpenAIModel},
			Registry:           adapterReg,
			Staging:            adapterStore,
			Router:             rt.LLMRouter,
			ActiveRunsProvider: activeRunsFn,
		})
		if err != nil {
			slog.Error("failed to initialize adapter lifecycle manager", "error", err)
			_ = adapterReg.Close()
			_ = rt.Close()
			os.Exit(1)
		}
		defer func() { _ = adapterMgr.Close() }()
		if recErr := adapterMgr.ReconcileStartup(ctx); recErr != nil {
			slog.Error("adapter startup reconciliation failed closed to degraded mode", "error", recErr)
		}
		adapterIPC, err = adapters.NewIPCServer(sockPath, adapterMgr)
		if err != nil {
			slog.Error("failed to initialize adapter IPC server", "error", err)
			_ = adapterMgr.Close()
			_ = adapterReg.Close()
			_ = rt.Close()
			os.Exit(1)
		}
		if startErr := adapterIPC.Start(); startErr != nil {
			slog.Error("failed to start adapter IPC server", "error", startErr)
			_ = adapterMgr.Close()
			_ = adapterReg.Close()
			_ = rt.Close()
			os.Exit(1)
		}
		defer func() {
			stopCtx, stopCancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer stopCancel()
			if stopErr := adapterIPC.Stop(stopCtx); stopErr != nil {
				slog.Warn("failed to stop adapter IPC server cleanly", "error", stopErr)
			}
		}()
		slog.Info("adapter lifecycle IPC server started", "socket", sockPath)
	} else {
		// Even when IPC is disabled, enforce fail-closed lifecycle safety whenever registry.db exists or cannot be inspected.
		regPath := cfg.DBPath("adapters/registry.db")
		_, statErr := os.Lstat(regPath)
		switch {
		case os.IsNotExist(statErr):
			// No managed adapter registry on this host.
		case statErr != nil:
			slog.Error("adapter registry stat failed; failing closed to degraded", "error", statErr)
			if rt.LLMRouter != nil {
				rt.LLMRouter.SetPrimaryDegraded("adapter registry stat failed")
			}
		default:
			roReg, openErr := adapters.OpenRegistry(ctx, cfg.DataDir)
			if openErr != nil {
				slog.Error("persisted adapter registry could not be opened safely; failing closed to degraded", "error", openErr)
				if rt.LLMRouter != nil {
					rt.LLMRouter.SetPrimaryDegraded("adapter registry unreadable")
				}
			} else {
				rs, rsErr := roReg.GetRoutingState(ctx, adapters.DefaultTargetName)
				if rsErr != nil && !errors.Is(rsErr, adapters.ErrNotFound) {
					slog.Error("persisted adapter routing_state unreadable; failing closed to degraded", "error", rsErr)
					if rt.LLMRouter != nil {
						rt.LLMRouter.SetPrimaryDegraded("adapter routing state unreadable")
					}
				} else if rsErr == nil {
					if rs.Degraded {
						slog.Error("persisted adapter registry is degraded; blocking primary traffic", "reason", rs.DegradedReason)
						if rt.LLMRouter != nil {
							rt.LLMRouter.SetPrimaryDegraded(rs.DegradedReason)
						}
					} else if rs.CommittingOpID != "" {
						slog.Error("unfinished adapter operation requires reconciliation before serving; failing closed to degraded", "op_id", rs.CommittingOpID)
						if rt.LLMRouter != nil {
							rt.LLMRouter.SetPrimaryDegraded("unfinished adapter operation requires reconciliation")
						}
					} else if dep, depErr := roReg.GetDeployment(ctx, rs.ActiveDeploymentID); depErr != nil || !dep.IsBase {
						slog.Error("managed non-base adapter deployment requires backend reconciliation; failing closed to degraded", "deployment_id", rs.ActiveDeploymentID)
						if rt.LLMRouter != nil {
							rt.LLMRouter.SetPrimaryDegraded("managed adapter deployment requires backend reconciliation")
						}
					}
				}
				_ = roReg.Close()
			}
		}
	}

	gw := gateway.NewGatewayWithRuntime(cfg, rt)
	if loc != nil {
		gw.SetLocation(loc)
	}

	// Start periodic backup scheduler if S3 is enabled
	var scheduler *backup.Scheduler
	var schedCancel context.CancelFunc
	var schedulerDone chan struct{}
	if objClient != nil {
		activeDBsProvider := func() map[string]*sql.DB {
			active := map[string]*sql.DB{
				mainDBFname: st.DB(),
			}
			if gw.MemoryManager() != nil {
				for name, db := range gw.MemoryManager().ActiveDBs() {
					active[name] = db
				}
			}
			return active
		}
		var schedCtx context.Context
		schedCtx, schedCancel = context.WithCancel(ctx)
		schedulerDone = make(chan struct{})
		scheduler = backup.NewScheduler(cfg, objClient, activeDBsProvider)
		go func() {
			defer close(schedulerDone)
			if err := scheduler.Run(schedCtx); err != nil && !errors.Is(err, context.Canceled) {
				slog.Error("backup scheduler stopped with error", "error", err)
			}
		}()
	}

	// Start asynchronous trajectory exporter if enabled
	var trajExporter *trajectory.Exporter
	if cfg.TrajectoryEnabled && trajObjClient != nil {
		exporterCfg := trajectory.ExporterConfig{
			Enabled:      true,
			Bucket:       cfg.TrajectoryBucket(),
			Prefix:       cfg.TrajectoryS3Prefix,
			FlushDelay:   cfg.TrajectoryFlushDelay,
			AllowPrivate: cfg.TrajectoryAllowPrivate,
			PruneAge:     time.Duration(cfg.FSMRetentionDays) * 24 * time.Hour,
		}
		trajExporter = trajectory.NewExporter(exporterCfg, gw.StoreProvider(), trajObjClient)
		trajExporter.Start(ctx)
		slog.Info("trajectory exporter started", "bucket", cfg.TrajectoryBucket(), "prefix", cfg.TrajectoryS3Prefix)
	}

	// Start scheduled non-parametric sleep worker if enabled
	var sleepWorker *sleep.Worker
	if cfg.SleepEnabled {
		notifier := sleepDMNotifierFunc(func(notifyCtx context.Context, chatID, msg string) error {
			return gw.SendMessageContext(notifyCtx, chatID, msg)
		})
		sleepWorker, err = rt.NewSleepWorker(notifier)
		if err != nil {
			slog.Error("failed to initialize sleep worker", "error", err)
			_ = rt.Close()
			os.Exit(1)
		}
		sleepWorker.Start(ctx)
	}

	slog.Info("starting agent gateway event loop")
	if err := gw.Start(ctx); err != nil && !errors.Is(err, context.Canceled) {
		slog.Error("gateway exited with error", "error", err)
	}

	slog.Info("shutdown signal received, stopping agent gateway...")
	gw.Stop()

	// Stop and join sleep worker BEFORE trajectory exporter, S3 backup, and runtime close
	if sleepWorker != nil {
		slog.Info("stopping sleep worker...")
		sleepWorker.Stop()
	}

	// Stop trajectory exporter and run bounded final flush before database backup and close
	if trajExporter != nil {
		slog.Info("stopping trajectory exporter and flushing eligible staged trajectories...")
		flushCtx, flushCancel := context.WithTimeout(context.Background(), 15*time.Second)
		if err := trajExporter.Stop(flushCtx); err != nil && !errors.Is(err, context.Canceled) {
			slog.Warn("trajectory exporter final flush encountered errors", "error", err)
		} else {
			slog.Info("trajectory exporter final flush completed")
		}
		flushCancel()
	}

	// Stop background scheduler and perform final database backup on shutdown
	if scheduler != nil {
		slog.Info("stopping background backup scheduler...")
		schedCancel()
		<-schedulerDone

		slog.Info("performing final database backup on shutdown...")
		bCtx, bCancel := context.WithTimeout(context.Background(), 30*time.Second)
		if err := scheduler.DoShutdownBackup(bCtx); err != nil {
			slog.Error("final shutdown database backup failed", "error", err)
		} else {
			slog.Info("final shutdown database backup completed")
		}
		bCancel()
	}

	slog.Info("agent service stopped gracefully")
}

func resolveRegenerateEmbedder(cfg *config.Config, httpClient *http.Client) (cortexdb.Embedder, string, func(), error) {
	if cfg == nil {
		return nil, "", func() {}, errors.New("configuration is required")
	}

	modelSetting := strings.ToLower(strings.TrimSpace(cfg.EmbeddingModel))
	switch {
	case modelSetting == "none" || modelSetting == "disabled" || modelSetting == "off":
		return nil, "", func() {}, fmt.Errorf("cannot regenerate vectors when embedding_model is disabled (%q)", cfg.EmbeddingModel)
	case modelSetting != "":
		embClient, err := llm.NewEmbeddingClient(cfg, httpClient, nil)
		if err != nil {
			return nil, "", func() {}, err
		}
		if embClient == nil {
			baseURL, _, effErr := cfg.EffectiveEmbeddingConfig()
			if effErr == nil && config.IsLoopbackURL(baseURL) {
				embClient, err = llm.NewUnauthenticatedLoopbackEmbeddingClient(cfg, httpClient, baseURL)
				if err != nil {
					return nil, "", func() {}, err
				}
			}
		}
		if embClient == nil {
			return nil, "", func() {}, fmt.Errorf("embedding_model %q requires EMBEDDING_API_KEY or OpenAI/Gemini API credentials", cfg.EmbeddingModel)
		}
		return llm.NewEmbedder(embClient, cfg.EmbeddingModel), cfg.EmbeddingModel, func() {}, nil
	case cfg.SystemOneEnabled() && cfg.SystemOneEmbeddingsEnabled:
		sysClient, err := llm.NewSystemOneClient(cfg, httpClient)
		if err != nil {
			return nil, "", func() {}, err
		}
		sysEmb, err := llm.NewSystemOneEmbedder(sysClient, cfg.SystemOneEmbeddingDims, cfg.SystemOneMaxSeqLen, cfg.SystemOneFallbackOnError)
		if err != nil {
			return nil, "", func() {}, err
		}
		return sysEmb, sysEmb.Model(), func() {}, nil
	default:
		localEmb, err := llm.NewLocalEmbedder(cfg)
		if err != nil {
			return nil, "", func() {}, err
		}
		return localEmb, llm.DefaultLocalModel, func() { _ = localEmb.Close() }, nil
	}
}

type sleepDMNotifierFunc func(ctx context.Context, chatID, message string) error

func (f sleepDMNotifierFunc) NotifyDM(ctx context.Context, chatID, message string) error {
	return f(ctx, chatID, message)
}

type unconfiguredBackend struct {
	baseModel string
}

func (b unconfiguredBackend) Inspect(_ context.Context) (adapters.ServerState, error) {
	return adapters.ServerState{
		BackendKind:    "unconfigured",
		ServerIdentity: "unconfigured:" + b.baseModel,
		BaseModel:      b.baseModel,
		Healthy:        false,
	}, nil
}

func (b unconfiguredBackend) Observe(_ context.Context) (adapters.ObservedState, error) {
	return adapters.ObservedState{}, adapters.ErrUnsupportedBackendOp
}

func (b unconfiguredBackend) Prepare(_ context.Context, _ adapters.DeploymentSpec) (adapters.BackendBinding, error) {
	return adapters.BackendBinding{}, adapters.ErrUnsupportedBackendOp
}

func (b unconfiguredBackend) Verify(_ context.Context, _ adapters.BackendBinding) error {
	return adapters.ErrUnsupportedBackendOp
}

func (b unconfiguredBackend) Activate(_ context.Context, _ adapters.BackendBinding) error {
	return adapters.ErrUnsupportedBackendOp
}

func (b unconfiguredBackend) Retire(_ context.Context, _ adapters.BackendBinding) error {
	return nil
}

type sleepCLIOptions struct {
	RunSleep    bool
	DryRun      bool
	RetryFailed bool
	ChatFilter  string
	PruneGraph  bool
}

type sleepCLIOutput struct {
	DryRun      bool                                  `json:"dry_run"`
	ChatFilter  string                                `json:"chat_filter,omitempty"`
	Targets     int                                   `json:"targets"`
	Reports     []*sleep.RunReport                    `json:"reports,omitempty"`
	GraphPruned map[string]*cortexdb.GraphPruneReport `json:"graph_pruned,omitempty"`
	Notes       []string                              `json:"notes,omitempty"`
	Errors      []string                              `json:"errors,omitempty"`
}

func runSleepCLI(ctx context.Context, cfg *config.Config, httpClient *http.Client, opts sleepCLIOptions, stdout io.Writer) error {
	if cfg == nil {
		return errors.New("configuration is required")
	}
	if !opts.RunSleep && !opts.DryRun && !opts.PruneGraph {
		return errors.New("at least one sleep operation flag must be set")
	}
	if err := cfg.ValidateSleep(); err != nil {
		return fmt.Errorf("invalid sleep configuration: %w", err)
	}

	var proposer sleep.Proposer
	if opts.RunSleep && !opts.DryRun {
		llmProposer, err := sleep.NewLLMProposer(cfg, httpClient)
		if err != nil {
			return fmt.Errorf("initialize sleep proposer: %w", err)
		}
		proposer = llmProposer
		if cfg.SleepCrossOriginPrivateBlocked() {
			slog.Warn("sleep proposer uses a distinct origin without sleep.proposer_allow_cross_origin_private; DM reflection groups will be denied by privacy policy",
				"proposer_origin", cfg.SleepProposerOrigin(),
			)
		}
	}

	var embedder cortexdb.Embedder
	if !opts.DryRun {
		var embErr error
		embedder, embErr = bootstrap.ResolveManagementEmbedder(cfg, httpClient)
		if embErr != nil {
			return fmt.Errorf("initialize sleep embedder: %w", embErr)
		}
	}

	memMgr := memory.NewManager(cfg, embedder)
	defer func() {
		if closeErr := memMgr.Close(); closeErr != nil {
			slog.Warn("failed to close memory manager after sleep CLI", "error", closeErr)
		}
	}()

	storeProvider := agentstore.NewMemoryStoreProvider(memMgr, cfg.DataDir)
	adapter := bootstrap.NewSleepTargetAdapter(storeProvider)
	engine := sleep.NewEngine(cfg, adapter, proposer)

	targets, err := adapter.DiscoverSleepTargets(ctx)
	if err != nil {
		return fmt.Errorf("discover sleep targets: %w", err)
	}

	if opts.ChatFilter != "" {
		var filtered []sleep.ChatTarget
		for _, t := range targets {
			if t.ChatID == opts.ChatFilter {
				filtered = append(filtered, t)
			}
		}
		if len(filtered) == 0 {
			return fmt.Errorf("no sleep target found matching -sleep-chat %q", opts.ChatFilter)
		}
		targets = filtered
	}

	out := sleepCLIOutput{
		DryRun:     opts.DryRun,
		ChatFilter: opts.ChatFilter,
		Targets:    len(targets),
	}

	chatTimeout := 3 * time.Minute
	if cfg.SleepChatTimeout > 0 {
		chatTimeout = cfg.SleepChatTimeout
	}

	if opts.DryRun && opts.PruneGraph {
		out.Notes = append(out.Notes, "graph prune skipped in strict read-only dry-run")
	}

	prunedDBs := make(map[string]bool)
	for _, target := range targets {
		if ctx.Err() != nil {
			out.Errors = append(out.Errors, ctx.Err().Error())
			break
		}

		if opts.RunSleep || opts.DryRun {
			runCtx, cancel := context.WithTimeout(ctx, chatTimeout)
			rep, runErr := engine.RunChat(runCtx, target, sleep.RunOptions{
				Trigger:     sleep.TriggerCLI,
				DryRun:      opts.DryRun,
				RetryFailed: opts.RetryFailed,
			})
			cancel()
			if runErr != nil {
				out.Errors = append(out.Errors, fmt.Sprintf("%s: %v", target.ChatID, runErr))
			} else if rep != nil {
				out.Reports = append(out.Reports, rep)
			}
		}

		if opts.PruneGraph && !opts.DryRun {
			dbKey := target.DBPath
			if dbKey == "" {
				dbKey = fmt.Sprintf("%v:%s", target.IsDM, target.ChatID)
			}
			if !prunedDBs[dbKey] {
				prunedDBs[dbKey] = true
				cdb, dbErr := memMgr.GetDB(ctx, target.ChatID, target.IsDM)
				if dbErr != nil {
					out.Errors = append(out.Errors, fmt.Sprintf("%s graph open: %v", target.ChatID, dbErr))
					continue
				}
				pruneRep, pruneErr := cdb.PruneJunkEntities(ctx, cortexdb.GraphMaintenanceOptions{DryRun: false})
				if pruneErr != nil {
					out.Errors = append(out.Errors, fmt.Sprintf("%s graph prune: %v", target.ChatID, pruneErr))
					continue
				}
				if out.GraphPruned == nil {
					out.GraphPruned = make(map[string]*cortexdb.GraphPruneReport)
				}
				out.GraphPruned[target.ChatID] = pruneRep
			}
		}
	}

	if stdout != nil {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if encErr := enc.Encode(out); encErr != nil {
			out.Errors = append(out.Errors, fmt.Sprintf("encode output: %v", encErr))
		}
	}

	if len(out.Errors) > 0 {
		return errors.New(strings.Join(out.Errors, "; "))
	}
	return nil
}
