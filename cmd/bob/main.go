package main

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
	"github.com/mattn/go-isatty"

	"bob/internal/agentapi"
	"bob/internal/agentstore"
	"bob/internal/bootstrap"
	"bob/internal/cli"
	"bob/internal/commands"
	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/llm"
	"bob/internal/memory"
	"bob/internal/sandbox"
	"bob/internal/sleep"
)

type stringSliceFlag []string

func (s *stringSliceFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *stringSliceFlag) Set(v string) error {
	if strings.TrimSpace(v) == "" {
		return errors.New("flag value cannot be empty")
	}
	for _, part := range strings.Split(v, ",") {
		trimmed := strings.TrimSpace(part)
		if trimmed == "" {
			return errors.New("flag value contains empty element")
		}
		*s = append(*s, trimmed)
	}
	return nil
}

type runtimeFactoryFunc func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error)

func isValidHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	return runWithFactory(args, stdin, stdout, stderr, bootstrap.New)
}

func runWithFactory(args []string, stdin io.Reader, stdout, stderr io.Writer, factory runtimeFactoryFunc) int {
	if len(args) > 0 && args[0] == "adapters" {
		return runAdaptersCommand(args[1:], stdout, stderr)
	}
	var (
		promptVal         string
		quietVal          bool
		verboseVal        bool
		initConfigVal     bool
		purgeCachesVal    bool
		configVal         string
		mountVal          string
		sandboxVal        string
		netVal            string
		imageVal          string
		modelVal          string
		tierVal           string
		maxIterVal        int
		timeoutVal        time.Duration
		allowDomains      stringSliceFlag
		extraPaths        stringSliceFlag
		autoToolchainsVal bool
		sleepVal          bool
		dryRunVal         bool
		retryFailedVal    bool
		skillVal          bool
		memoryVal         bool
		checkModelsVal      bool
		smokeVal            bool
		evalSkillVersionVal string
		evalSkillHashVal    string
	)

	fs := flag.NewFlagSet("bob", flag.ContinueOnError)
	fs.SetOutput(stderr)

	fs.StringVar(&promptVal, "p", "", "Prompt to execute")
	fs.StringVar(&promptVal, "prompt", "", "Prompt to execute")
	fs.BoolVar(&quietVal, "q", false, "Quiet mode; suppress intermediate steps")
	fs.BoolVar(&quietVal, "quiet", false, "Quiet mode; suppress intermediate steps")
	fs.BoolVar(&verboseVal, "v", false, "Verbose debug logging on stderr")
	fs.BoolVar(&verboseVal, "verbose", false, "Verbose debug logging on stderr")
	fs.BoolVar(&initConfigVal, "init-config", false, "Initialize config template and exit")
	fs.BoolVar(&purgeCachesVal, "purge-caches", false, "Purge all sandbox cache directories and exit")
	fs.StringVar(&configVal, "config", "", "Path to configuration file")
	fs.StringVar(&mountVal, "mount", "", "Workspace mount spec (PATH[:ro|:rw])")
	fs.StringVar(&sandboxVal, "sandbox", "", "Sandbox driver ('bwrap' or 'docker')")
	fs.StringVar(&sandboxVal, "driver", "", "Sandbox driver alias ('bwrap' or 'docker')")
	fs.StringVar(&netVal, "net", "", "Sandbox network mode ('none', 'restricted', 'full')")
	fs.StringVar(&imageVal, "image", "", "Docker container image")
	fs.StringVar(&modelVal, "model", "", "LLM model override")
	fs.StringVar(&tierVal, "tier", "", "Model routing tier ('auto', 'tier1', or 'tier2'). WARNING: 'tier2' explicitly authorizes transmitting prompts, tool outputs, and workspace data to the configured teacher endpoint.")
	fs.IntVar(&maxIterVal, "max-iterations", 0, "Maximum tool iterations (default 20)")
	fs.DurationVar(&timeoutVal, "timeout", 1*time.Hour, "Overall execution timeout")
	fs.Var(&allowDomains, "allow-domain", "Allowed domain in restricted network mode (repeatable)")
	fs.Var(&extraPaths, "extra-path", "Extra host directory to mount read-only and add to sandbox $PATH (repeatable)")
	fs.BoolVar(&autoToolchainsVal, "auto-toolchains", false, "Automatically discover host toolchains (e.g. mise, pyenv, cargo) and mount read-only")
	fs.BoolVar(&autoToolchainsVal, "discover-toolchains", false, "Alias for --auto-toolchains")
	fs.BoolVar(&sleepVal, "sleep", false, "Run Phase 2 non-parametric sleep consolidation and maintenance on local dm_cli.db and exit")
	fs.BoolVar(&dryRunVal, "dry-run", false, "With --sleep, inspect local dm_cli.db read-only without writing or calling an LLM")
	fs.BoolVar(&retryFailedVal, "retry-failed", false, "With --sleep, reset failed consolidation trajectories for retry")
	fs.BoolVar(&skillVal, "skill", false, "Manage local CLI skills in dm_cli.db (list|show|approve|reject|disable|enable|archive|delete)")
	fs.BoolVar(&memoryVal, "memory", false, "Manage local CLI memories in dm_cli.db (list|show|approve|reject|forget)")
	fs.BoolVar(&checkModelsVal, "check-models", false, "Probe configured model endpoints (tier0, tier1, tier2) and print sanitized diagnostics")
	fs.BoolVar(&smokeVal, "smoke", false, "With --check-models, run a minimal synthetic completion and structured tool-call check")
	fs.StringVar(&evalSkillVersionVal, "eval-skill-version", "", "Approved active skill version ID (skill_<id>@<revision>) to inject deterministically for evaluation")
	fs.StringVar(&evalSkillHashVal, "eval-skill-hash", "", "Optional expected 64-char hex SHA-256 content hash for --eval-skill-version")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "p", "prompt":
			visited["prompt"] = true
		case "q", "quiet":
			visited["quiet"] = true
		case "v", "verbose":
			visited["verbose"] = true
		case "init-config":
			visited["init-config"] = true
		case "purge-caches":
			visited["purge-caches"] = true
		case "config":
			visited["config"] = true
		case "mount":
			visited["mount"] = true
		case "sandbox", "driver":
			visited["sandbox"] = true
		case "net":
			visited["net"] = true
		case "image":
			visited["image"] = true
		case "model":
			visited["model"] = true
		case "tier":
			visited["tier"] = true
		case "max-iterations":
			visited["max-iterations"] = true
		case "timeout":
			visited["timeout"] = true
		case "allow-domain":
			visited["allow-domain"] = true
		case "extra-path":
			visited["extra-path"] = true
		case "auto-toolchains", "discover-toolchains":
			visited["auto-toolchains"] = true
		case "sleep":
			visited["sleep"] = true
		case "dry-run":
			visited["dry-run"] = true
		case "retry-failed":
			visited["retry-failed"] = true
		case "skill":
			visited["skill"] = true
		case "memory":
			visited["memory"] = true
		case "check-models":
			visited["check-models"] = true
		case "smoke":
			visited["smoke"] = true
		case "eval-skill-version":
			visited["eval-skill-version"] = true
		case "eval-skill-hash":
			visited["eval-skill-hash"] = true
		}
	})

	checkModelsMode := visited["check-models"] && checkModelsVal
	smokeMode := visited["smoke"] && smokeVal
	if smokeMode && !checkModelsMode {
		_, _ = fmt.Fprintln(stderr, "Error: --smoke requires --check-models")
		return 2
	}
	if visited["eval-skill-hash"] && !visited["eval-skill-version"] {
		_, _ = fmt.Fprintln(stderr, "Error: --eval-skill-hash requires --eval-skill-version")
		return 2
	}
	hasEvalSkill := visited["eval-skill-version"] || visited["eval-skill-hash"]
	if hasEvalSkill {
		if checkModelsMode || (visited["sleep"] && sleepVal) || (visited["skill"] && skillVal) ||
			(visited["memory"] && memoryVal) || visited["init-config"] || (visited["purge-caches"] && purgeCachesVal) {
			_, _ = fmt.Fprintln(stderr, "Error: --eval-skill-version is mutually exclusive with --check-models, --sleep, --skill, --memory, --init-config, and --purge-caches")
			return 2
		}
		itemID, _, parseErr := knowledge.ParseVersionID(strings.TrimSpace(evalSkillVersionVal))
		if parseErr != nil || !strings.HasPrefix(itemID, knowledge.PrefixSkill) {
			_, _ = fmt.Fprintf(stderr, "Error: invalid --eval-skill-version %q (expected skill_<id>@<revision>)\n", evalSkillVersionVal)
			return 2
		}
		if visited["eval-skill-hash"] && !isValidHexSHA256(strings.TrimSpace(evalSkillHashVal)) {
			_, _ = fmt.Fprintf(stderr, "Error: invalid --eval-skill-hash %q (expected 64-char hex SHA-256)\n", evalSkillHashVal)
			return 2
		}
	}

	if checkModelsMode {
		if (visited["purge-caches"] && purgeCachesVal) || visited["init-config"] ||
			(visited["sleep"] && sleepVal) || (visited["skill"] && skillVal) || (visited["memory"] && memoryVal) ||
			visited["prompt"] || (visited["dry-run"] && dryRunVal) || (visited["retry-failed"] && retryFailedVal) {
			_, _ = fmt.Fprintln(stderr, "Error: --check-models is mutually exclusive with -p, --sleep, --skill, --memory, --init-config, and --purge-caches")
			return 2
		}
		if visited["mount"] || visited["sandbox"] || visited["net"] || visited["image"] ||
			visited["allow-domain"] || visited["extra-path"] || visited["auto-toolchains"] ||
			visited["max-iterations"] || visited["model"] || visited["tier"] {
			_, _ = fmt.Fprintln(stderr, "Error: --check-models cannot be combined with sandbox or model execution flags")
			return 2
		}
		if len(fs.Args()) > 0 {
			_, _ = fmt.Fprintf(stderr, "Error: unexpected argument %q\n", fs.Args()[0])
			return 2
		}
		if visited["timeout"] && timeoutVal <= 0 {
			_, _ = fmt.Fprintln(stderr, "Error: --timeout must be greater than 0")
			return 2
		}
		return runCheckModelsMode(configVal, visited["config"], smokeMode, timeoutVal, visited["timeout"], stdout, stderr)
	}

	// 1. Handle --purge-caches
	if visited["purge-caches"] && purgeCachesVal {
		count, err := sandbox.PurgeAllCaches()
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error purging sandbox caches: %v\n", err)
			return 1
		}
		_, _ = fmt.Fprintf(stdout, "Purged %d cache(s).\n", count)
		return 0
	}

	// 2. Handle --init-config
	if visited["init-config"] {
		targetPath := configVal
		if !visited["config"] || targetPath == "" {
			defaultCfg, _, _ := config.DefaultPaths()
			targetPath = defaultCfg
		}
		if err := config.WriteTemplate(targetPath); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error writing config template: %v\n", err)
			return 1
		}
		_, _ = fmt.Fprintf(stdout, "Initialized configuration template at %s\n", targetPath)
		return 0
	}

	sleepMode := visited["sleep"] && sleepVal
	skillMode := visited["skill"] && skillVal
	memoryMode := visited["memory"] && memoryVal

	if visited["dry-run"] && dryRunVal && !sleepMode {
		_, _ = fmt.Fprintln(stderr, "Error: --dry-run can only be used with --sleep")
		return 2
	}
	if visited["retry-failed"] && retryFailedVal && !sleepMode {
		_, _ = fmt.Fprintln(stderr, "Error: --retry-failed can only be used with --sleep")
		return 2
	}

	modeCount := 0
	for _, active := range []bool{sleepMode, skillMode, memoryMode, visited["prompt"]} {
		if active {
			modeCount++
		}
	}
	if modeCount > 1 {
		_, _ = fmt.Fprintln(stderr, "Error: --sleep, --skill, --memory, and -p are mutually exclusive")
		return 2
	}

	if sleepMode || skillMode || memoryMode {
		if visited["mount"] || visited["sandbox"] || visited["net"] || visited["image"] ||
			visited["allow-domain"] || visited["extra-path"] || visited["auto-toolchains"] ||
			visited["max-iterations"] || visited["model"] || visited["tier"] {
			_, _ = fmt.Fprintln(stderr, "Error: --sleep, --skill, and --memory cannot be combined with -p or sandbox/model execution flags")
			return 2
		}
		if sleepMode && len(fs.Args()) > 0 {
			_, _ = fmt.Fprintf(stderr, "Error: unexpected argument %q\n", fs.Args()[0])
			return 2
		}
		if visited["timeout"] && timeoutVal <= 0 {
			_, _ = fmt.Fprintln(stderr, "Error: --timeout must be greater than 0")
			return 2
		}
		return runLocalManagementMode(configVal, visited["config"], verboseVal, timeoutVal, sleepMode, dryRunVal, retryFailedVal, skillMode, fs.Args(), stdout, stderr)
	}

	if len(fs.Args()) > 0 {
		_, _ = fmt.Fprintf(stderr, "Error: unexpected argument %q\n", fs.Args()[0])
		return 2
	}

	// 3. Validate prompt presence
	if !visited["prompt"] {
		_, _ = fmt.Fprintln(stderr, "Usage: bob -p <prompt> [options]")
		_, _ = fmt.Fprintln(stderr, "Error: interactive mode is not implemented yet; provide -p <prompt>")
		return 2
	}
	if strings.TrimSpace(promptVal) == "" && promptVal != "-" {
		_, _ = fmt.Fprintln(stderr, "Error: prompt cannot be empty")
		return 2
	}

	// 3. Validate flag combinations before loading config
	if visited["mount"] && strings.TrimSpace(mountVal) == "" {
		_, _ = fmt.Fprintln(stderr, "Error: --mount path cannot be empty")
		return 2
	}
	if !visited["mount"] {
		if visited["sandbox"] {
			_, _ = fmt.Fprintln(stderr, "Error: --sandbox requires --mount")
			return 2
		}
		if visited["net"] {
			_, _ = fmt.Fprintln(stderr, "Error: --net requires --mount")
			return 2
		}
		if visited["image"] {
			_, _ = fmt.Fprintln(stderr, "Error: --image requires --mount")
			return 2
		}
	}
	if visited["allow-domain"] && (!visited["net"] || netVal != "restricted") {
		_, _ = fmt.Fprintln(stderr, "Error: --allow-domain requires --net restricted")
		return 2
	}
	if visited["sandbox"] && sandboxVal != "bwrap" && sandboxVal != "docker" {
		_, _ = fmt.Fprintf(stderr, "Error: invalid sandbox driver %q (must be 'bwrap' or 'docker')\n", sandboxVal)
		return 2
	}
	if visited["net"] && netVal != "none" && netVal != "restricted" && netVal != "full" {
		_, _ = fmt.Fprintf(stderr, "Error: invalid network mode %q (must be 'none', 'restricted', or 'full')\n", netVal)
		return 2
	}
	if visited["max-iterations"] && maxIterVal <= 0 {
		_, _ = fmt.Fprintln(stderr, "Error: --max-iterations must be greater than 0")
		return 2
	}
	if visited["timeout"] && timeoutVal <= 0 {
		_, _ = fmt.Fprintln(stderr, "Error: --timeout must be greater than 0")
		return 2
	}
	if visited["model"] && strings.TrimSpace(modelVal) == "" {
		_, _ = fmt.Fprintln(stderr, "Error: --model cannot be empty")
		return 2
	}
	normTier := ""
	if visited["tier"] {
		normTier = strings.ToLower(strings.TrimSpace(tierVal))
		switch normTier {
		case config.TierAuto, config.Tier1, config.Tier2:
		default:
			_, _ = fmt.Fprintf(stderr, "Error: invalid --tier %q (must be 'auto', 'tier1', or 'tier2')\n", tierVal)
			return 2
		}
	}

	// 4. Resolve and load configuration
	cfgPath := configVal
	if !visited["config"] || cfgPath == "" {
		defaultCfg, _, _ := config.DefaultPaths()
		cfgPath = defaultCfg
	}

	cfg, err := config.LoadFromFile(cfgPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			_, _ = fmt.Fprintf(stderr, "Error: configuration file not found at %s. Run 'bob --init-config' to create one.\n", cfgPath)
		} else {
			_, _ = fmt.Fprintf(stderr, "Error loading configuration: %v\n", err)
		}
		return 2
	}

	if err := cfg.ValidateCLI(); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: invalid configuration: %v\n", err)
		return 2
	}

	// Apply CLI overrides to configuration
	if visited["model"] {
		cfg.OpenAIModel = modelVal
	}
	if visited["max-iterations"] {
		cfg.CLIMaxIterations = maxIterVal
	}
	if timeoutVal > cfg.SandboxMaxLifetime {
		cfg.SandboxMaxLifetime = timeoutVal
	}

	effectiveDriver := cfg.SandboxDefaultDriver
	if effectiveDriver == "" {
		effectiveDriver = "bwrap"
	}
	if visited["sandbox"] {
		effectiveDriver = sandboxVal
	}

	if visited["image"] && effectiveDriver != "docker" {
		_, _ = fmt.Fprintln(stderr, "Error: --image requires docker driver")
		return 2
	}

	// 5. Setup Logging
	logLevel := slog.LevelWarn
	if verboseVal {
		logLevel = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(stderr, &slog.HandlerOptions{Level: logLevel}))
	slog.SetDefault(logger)
	if visited["tier"] && normTier == config.Tier2 {
		slog.Warn("explicit --tier tier2 enabled: prompts, tool outputs, and workspace data may be sent to the configured teacher endpoint")
	}

	// 6. Signal handling and execution timeout
	sigCtx, stopSignal := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignal()

	go func() {
		<-sigCtx.Done()
		stopSignal() // Unregister signal handler so a second signal terminates process immediately
	}()

	ctx, cancelTimeout := context.WithTimeout(sigCtx, timeoutVal)
	defer cancelTimeout()

	// 7. Parse Mount Spec if requested
	if visited["extra-path"] && !visited["mount"] {
		_, _ = fmt.Fprintln(stderr, "Error: --extra-path requires --mount (workspace must be mounted)")
		return 2
	}
	if visited["auto-toolchains"] && !visited["mount"] {
		_, _ = fmt.Fprintln(stderr, "Error: --auto-toolchains requires --mount (workspace must be mounted)")
		return 2
	}

	var sbSpec *cli.SandboxSpec
	if visited["mount"] {
		cwd, err := os.Getwd()
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error resolving current working directory: %v\n", err)
			return 1
		}

		expCfgPath, err := config.ExpandPath(cfgPath)
		if err != nil {
			expCfgPath = cfgPath
		}
		realCfgPath, err := filepath.EvalSymlinks(expCfgPath)
		if err != nil {
			realCfgPath = expCfgPath
		}
		cfgDir := filepath.Dir(expCfgPath)
		realCfgDir := filepath.Dir(realCfgPath)
		realDataDir, err := filepath.EvalSymlinks(cfg.DataDir)
		if err != nil {
			realDataDir = cfg.DataDir
		}
		protected := append(sandbox.DefaultSensitivePaths(), cfgDir, realCfgDir, cfg.DataDir, realDataDir,
			filepath.Join(cfg.DataDir, "adapters"), filepath.Join(realDataDir, "adapters"))
		if sockPath, sErr := cfg.EffectiveAdapterSocketPath(); sErr == nil && sockPath != "" {
			protected = append(protected, sockPath, filepath.Dir(sockPath))
		}

		mountSpec, err := cli.ParseMountSpec(mountVal, cwd, protected)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: invalid mount specification: %v\n", err)
			return 2
		}

		effectiveNet := "none"
		if visited["net"] {
			effectiveNet = netVal
		}
		effectiveImage := cfg.SandboxDockerImage
		if visited["image"] {
			effectiveImage = imageVal
		}

		var combinedExtraPaths []string
		seenPaths := make(map[string]bool)
		for _, p := range cfg.SandboxExtraPaths {
			if !seenPaths[p] {
				seenPaths[p] = true
				combinedExtraPaths = append(combinedExtraPaths, p)
			}
		}
		if visited["extra-path"] {
			for _, p := range extraPaths {
				if !seenPaths[p] {
					seenPaths[p] = true
					combinedExtraPaths = append(combinedExtraPaths, p)
				}
			}
		}

		effectiveAutoToolchains := cfg.SandboxAutoToolchains
		if visited["auto-toolchains"] {
			effectiveAutoToolchains = autoToolchainsVal
		}
		if effectiveAutoToolchains {
			discovered := sandbox.DiscoverToolchains("", cwd, protected)
			for _, p := range discovered {
				if !seenPaths[p] {
					seenPaths[p] = true
					combinedExtraPaths = append(combinedExtraPaths, p)
				}
			}
		}

		for _, p := range combinedExtraPaths {
			if _, err := sandbox.ResolveExtraPath(p, cwd, protected); err != nil {
				_, _ = fmt.Fprintf(stderr, "Error: invalid extra path %q: %v\n", p, err)
				return 2
			}
		}

		sbSpec = &cli.SandboxSpec{
			WorkspaceDir:   mountSpec.HostPath,
			ReadOnly:       mountSpec.ReadOnly,
			Driver:         effectiveDriver,
			DockerImage:    effectiveImage,
			NetworkMode:    effectiveNet,
			AllowedDomains: allowDomains,
			ExtraPaths:     combinedExtraPaths,
			ProtectedPaths: protected,
		}
	}

	// 8. Handle Stdin
	var opts cli.Options
	opts.Quiet = quietVal
	opts.Sandbox = sbSpec
	opts.Model = modelVal
	opts.Tier = normTier
	opts.CLIExplicitTier2 = visited["tier"] && normTier == config.Tier2
	opts.MaxIterations = maxIterVal
	opts.Timeout = timeoutVal
	opts.EvalSkillVersion = strings.TrimSpace(evalSkillVersionVal)
	opts.EvalSkillHash = strings.TrimSpace(evalSkillHashVal)

	if promptVal == "-" {
		if stdin == nil {
			_, _ = fmt.Fprintln(stderr, "Error: stdin is not available")
			return 1
		}
		data, err := readAllWithContext(ctx, stdin, cfg.MaxAttachmentSizeBytes+1)
		if err != nil {
			if errors.Is(err, context.Canceled) || (sigCtx.Err() != nil && errors.Is(sigCtx.Err(), context.Canceled)) {
				return 130
			}
			if errors.Is(err, context.DeadlineExceeded) || (ctx.Err() != nil && errors.Is(ctx.Err(), context.DeadlineExceeded)) {
				_, _ = fmt.Fprintln(stderr, "Error: timed out reading stdin")
				return 1
			}
			_, _ = fmt.Fprintf(stderr, "Error reading stdin: %v\n", err)
			return 1
		}
		if int64(len(data)) > cfg.MaxAttachmentSizeBytes {
			_, _ = fmt.Fprintf(stderr, "Error: stdin exceeds maximum allowed size (%d bytes)\n", cfg.MaxAttachmentSizeBytes)
			return 2
		}
		stdinStr := string(data)
		if strings.TrimSpace(stdinStr) == "" {
			_, _ = fmt.Fprintln(stderr, "Error: prompt from stdin cannot be empty")
			return 2
		}
		opts.Prompt = stdinStr
		opts.Stdin = ""
	} else {
		opts.Prompt = promptVal
		isTTY := false
		if f, ok := stdin.(*os.File); ok {
			isTTY = isatty.IsTerminal(f.Fd()) || isatty.IsCygwinTerminal(f.Fd())
		}
		if !isTTY && stdin != nil {
			data, err := readAllWithContext(ctx, stdin, cfg.MaxAttachmentSizeBytes+1)
			if err != nil {
				if errors.Is(err, context.Canceled) || (sigCtx.Err() != nil && errors.Is(sigCtx.Err(), context.Canceled)) {
					return 130
				}
				if errors.Is(err, context.DeadlineExceeded) || (ctx.Err() != nil && errors.Is(ctx.Err(), context.DeadlineExceeded)) {
					_, _ = fmt.Fprintln(stderr, "Error: timed out reading stdin")
					return 1
				}
				_, _ = fmt.Fprintf(stderr, "Error reading stdin: %v\n", err)
				return 1
			}
			if int64(len(data)) > cfg.MaxAttachmentSizeBytes {
				_, _ = fmt.Fprintf(stderr, "Error: stdin exceeds maximum allowed size (%d bytes)\n", cfg.MaxAttachmentSizeBytes)
				return 2
			}
			opts.Stdin = string(data)
		}
	}

	// 9. Runtime creation and Turn execution
	enableSandbox := visited["mount"]
	rt, err := factory(cfg, bootstrap.Options{
		EnableSandbox: &enableSandbox,
	})
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error initializing runtime: %v\n", err)
		return 1
	}

	var closeOnce sync.Once
	var closeErr error
	closeRuntime := func() error {
		closeOnce.Do(func() {
			closeErr = rt.Close()
			if closeErr != nil {
				slog.Warn("error closing runtime", "error", closeErr)
			}
		})
		return closeErr
	}
	defer func() {
		_ = closeRuntime()
	}()

	exitCode := cli.Run(ctx, rt, opts, stdout, stderr)
	if err := closeRuntime(); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error closing runtime: %v\n", err)
		if exitCode == 0 {
			exitCode = 1
		}
	}
	if sigCtx.Err() != nil && errors.Is(sigCtx.Err(), context.Canceled) {
		return 130
	}
	if ctx.Err() != nil && errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return 1
	}
	return exitCode
}

func readAllWithContext(ctx context.Context, r io.Reader, limit int64) ([]byte, error) {
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	type readResult struct {
		data []byte
		err  error
	}
	ch := make(chan readResult, 1)
	go func() {
		lr := io.LimitReader(r, limit)
		data, err := io.ReadAll(lr)
		ch <- readResult{data: data, err: err}
	}()

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case res := <-ch:
		return res.data, res.err
	}
}

func runLocalManagementMode(
	configPath string,
	hasConfigFlag bool,
	verbose bool,
	timeout time.Duration,
	sleepMode bool,
	dryRun bool,
	retryFailed bool,
	skillMode bool,
	posArgs []string,
	stdout io.Writer,
	stderr io.Writer,
) int {
	cfgPath := configPath
	if !hasConfigFlag || cfgPath == "" {
		defaultCfg, _, _ := config.DefaultPaths()
		cfgPath = defaultCfg
	}

	cfg, err := config.LoadFromFile(cfgPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			_, _ = fmt.Fprintf(stderr, "Error: configuration file not found at %s. Run 'bob --init-config' to create one.\n", cfgPath)
		} else {
			_, _ = fmt.Fprintf(stderr, "Error loading configuration: %v\n", err)
		}
		return 2
	}

	logLevel := slog.LevelWarn
	if verbose {
		logLevel = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(stderr, &slog.HandlerOptions{Level: logLevel}))
	slog.SetDefault(logger)

	sigCtx, stopSignal := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignal()

	if timeout <= 0 {
		timeout = 5 * time.Minute
	}
	ctx, cancelTimeout := context.WithTimeout(sigCtx, timeout)
	defer cancelTimeout()

	subcmd := ""
	var subArgs []string
	if len(posArgs) > 0 {
		subcmd = posArgs[0]
		subArgs = posArgs[1:]
	}

	var embedder cortexdb.Embedder
	needsLiveEmbedder := sleepMode && !dryRun
	if !sleepMode {
		switch strings.ToLower(strings.TrimSpace(subcmd)) {
		case "approve", "enable":
			needsLiveEmbedder = true
		}
	}
	if needsLiveEmbedder {
		var embErr error
		embedder, embErr = bootstrap.ResolveManagementEmbedder(cfg, nil)
		if embErr != nil {
			_, _ = fmt.Fprintf(stderr, "Error initializing embedder: %v\n", embErr)
			return 2
		}
	}

	memMgr := memory.NewManager(cfg, embedder)
	defer func() {
		if closeErr := memMgr.Close(); closeErr != nil {
			slog.Warn("failed to close memory manager", "error", closeErr)
		}
	}()

	sp := agentstore.NewMemoryStoreProvider(memMgr, cfg.DataDir)

	if sleepMode {
		if err := cfg.ValidateSleep(); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: invalid sleep configuration: %v\n", err)
			return 2
		}

		var proposer sleep.Proposer
		if !dryRun {
			llmProposer, propErr := sleep.NewLLMProposer(cfg, nil)
			if propErr != nil {
				_, _ = fmt.Fprintf(stderr, "Error initializing sleep proposer: %v\n", propErr)
				return 2
			}
			proposer = llmProposer
			if cfg.SleepCrossOriginPrivateBlocked() {
				slog.Warn("sleep proposer uses a distinct origin without sleep.proposer_allow_cross_origin_private; DM reflection groups will be denied by privacy policy",
					"proposer_origin", cfg.SleepProposerOrigin(),
				)
			}
		}

		adapter := bootstrap.NewSleepTargetAdapter(sp)
		engine := sleep.NewEngine(cfg, adapter, proposer)
		target := sleep.ChatTarget{
			FrontendID:  "cli",
			ChatID:      "cli",
			IsDM:        true,
			DBPath:      sp.DBPath("cli", true),
			KnownActors: []string{"local"},
		}
		runCtx := ctx
		if cfg.SleepChatTimeout > 0 {
			var cancelRun context.CancelFunc
			runCtx, cancelRun = context.WithTimeout(ctx, cfg.SleepChatTimeout)
			defer cancelRun()
		}
		rep, runErr := engine.RunChat(runCtx, target, sleep.RunOptions{
			Trigger:     sleep.TriggerCLI,
			ActorID:     "local",
			DryRun:      dryRun,
			RetryFailed: retryFailed,
		})
		if runErr != nil {
			_, _ = fmt.Fprintf(stderr, "Error running sleep: %v\n", runErr)
			return 1
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error encoding sleep report: %v\n", err)
			return 1
		}
		return 0
	}

	kStore, err := sp.GetKnowledgeStore(ctx, "cli", true)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error opening CLI knowledge store: %v\n", err)
		return 1
	}
	indexer, idxErr := sp.GetKnowledgeIndexer(ctx, "cli", true)
	if idxErr != nil {
		slog.Warn("knowledge indexer unavailable for CLI command", "error", idxErr)
	}

	cmdName := "memory"
	if skillMode {
		cmdName = "skill"
	}

	req := commands.Request{
		Session: agentapi.SessionRef{
			FrontendID: "cli",
			SessionID:  "cli",
			ScopeID:    "cli",
			IsDM:       true,
		},
		Actor:      agentapi.Actor{ID: "local"},
		ActorName:  "local",
		IsDirect:   true,
		Command:    cmdName,
		Subcommand: subcmd,
		Args:       subArgs,
		RawText:    strings.TrimSpace(cmdName + " " + strings.Join(posArgs, " ")),
	}

	allowLocal := commands.AuthorizerFunc(func(context.Context, agentapi.SessionRef, agentapi.Actor, string, string) error {
		return nil
	})

	var res commands.Result
	if skillMode {
		h := commands.NewSkillHandler(kStore, indexer, allowLocal, "")
		h.SetSleepProvenanceLookup(commands.SleepProvenanceLookupFunc(func(lookupCtx context.Context, versionID string) (*commands.SleepProposalProvenance, bool, error) {
			rawDB, dbErr := sp.GetRawDB(lookupCtx, "cli", true)
			if dbErr != nil {
				return nil, false, dbErr
			}
			prov, ok, lookupErr := sleep.LookupProposalProvenance(lookupCtx, rawDB, versionID)
			if lookupErr != nil || !ok || prov == nil {
				return nil, ok, lookupErr
			}
			out := &commands.SleepProposalProvenance{
				ProposalID: prov.ProposalID,
				SleepRunID: prov.SleepRunID,
				Action:     prov.Action,
				Rationale:  prov.Rationale,
				CreatedAt:  prov.CreatedAt,
			}
			for _, src := range prov.SourceTrajectories {
				out.SourceTrajectories = append(out.SourceTrajectories, commands.SleepSourceRef{
					ID:       src.ID,
					Revision: src.Revision,
				})
			}
			return out, true, nil
		}))
		res, err = h.Handle(ctx, req)
	} else {
		h := commands.NewMemoryHandler(kStore, indexer, allowLocal, "")
		res, err = h.Handle(ctx, req)
	}
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	if strings.HasPrefix(res.Reply, "⚠️") {
		_, _ = fmt.Fprintln(stderr, res.Reply)
		return 1
	}
	_, _ = fmt.Fprintln(stdout, res.Reply)
	return 0
}

func runCheckModelsMode(configVal string, configVisited bool, smoke bool, timeout time.Duration, timeoutVisited bool, stdout, stderr io.Writer) int {
	cfgPath := configVal
	if !configVisited || cfgPath == "" {
		defaultCfg, _, _ := config.DefaultPaths()
		cfgPath = defaultCfg
	}

	cfg, err := config.LoadFromFile(cfgPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			_, _ = fmt.Fprintf(stderr, "Error: configuration file not found at %s. Run 'bob --init-config' to create one.\n", cfgPath)
		} else {
			_, _ = fmt.Fprintf(stderr, "Error loading configuration: %v\n", err)
		}
		return 2
	}
	if err := cfg.ValidateCLI(); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: invalid configuration: %v\n", err)
		return 2
	}

	probeTimeout := 10 * time.Second
	if smoke {
		probeTimeout = 60 * time.Second
	}
	if timeoutVisited && timeout > 0 {
		probeTimeout = timeout
	}

	overallTimeout := probeTimeout * 4
	if smoke {
		overallTimeout = probeTimeout * 10
	}
	ctx, cancel := context.WithTimeout(context.Background(), overallTimeout)
	defer cancel()

	var results []llm.ProbeResult
	if cfg.SystemOneEnabled() {
		results = append(results, llm.ProbeSystemOne(ctx, cfg, nil))
	}

	primaryBase := strings.TrimSpace(cfg.OpenAIBaseURL)
	if primaryBase == "" {
		primaryBase = strings.TrimSpace(cfg.GeminiBaseURL)
	}
	primaryKey := strings.TrimSpace(cfg.OpenAIAPIKey)
	if primaryKey == "" {
		primaryKey = strings.TrimSpace(cfg.GeminiAPIKey)
	}
	extraSecrets := []string{cfg.OpenAIAPIKey, cfg.GeminiAPIKey, cfg.EmbeddingAPIKey, cfg.TeacherAPIKey, cfg.SystemOneAPIKey}

	results = append(results, llm.ProbeBackend(ctx, llm.ProbeOptions{
		Role:               "tier1",
		BaseURL:            primaryBase,
		APIKey:             primaryKey,
		Model:              cfg.OpenAIModel,
		AdapterID:          cfg.LLMAdapterID,
		Smoke:              smoke,
		Timeout:            probeTimeout,
		ReasoningEffort:    cfg.LLMReasoningEffort,
		ReasoningBudget:    cfg.LLMReasoningBudgetTokens,
		ReasoningExplicit:  cfg.LLMReasoningBudgetExplicit,
		ExtraRedactSecrets: extraSecrets,
	}))

	if cfg.TeacherConfigured() {
		tc, tcErr := cfg.EffectiveTeacherConfig()
		if tcErr != nil {
			results = append(results, llm.ProbeResult{
				Role:        "tier2",
				Origin:      "[invalid-url]",
				Model:       strings.TrimSpace(cfg.TeacherModel),
				ModelListed: llm.ModelListedUnknown,
				Error:       tcErr.Error(),
			})
		} else if tc.Configured {
			results = append(results, llm.ProbeBackend(ctx, llm.ProbeOptions{
				Role:               "tier2",
				BaseURL:            tc.BaseURL,
				APIKey:             tc.APIKey,
				Model:              tc.Model,
				Smoke:              smoke,
				Timeout:            probeTimeout,
				ReasoningEffort:    tc.ReasoningEffort,
				ReasoningBudget:    tc.ReasoningBudgetTokens,
				ReasoningExplicit:  tc.ReasoningBudgetExplicit,
				ExtraRedactSecrets: extraSecrets,
			}))
		}
	}

	allOK := true
	for _, r := range results {
		_, _ = fmt.Fprintf(stdout, "[%s] origin=%s model=%s", r.Role, r.Origin, r.Model)
		if r.AdapterID != "" {
			_, _ = fmt.Fprintf(stdout, " adapter_id=%s adapter_verified=%s", r.AdapterID, r.AdapterVerified)
		}
		if r.Skipped {
			_, _ = fmt.Fprintf(stdout, " skipped=true note=%q\n", r.Note)
			continue
		}
		_, _ = fmt.Fprintf(stdout, " reachable=%t model_listed=%s", r.Reachable, r.ModelListed)
		if r.HTTPStatus > 0 {
			_, _ = fmt.Fprintf(stdout, " http_status=%d", r.HTTPStatus)
		}
		if r.ToolCallVerified != nil {
			_, _ = fmt.Fprintf(stdout, " tool_call_verified=%t", *r.ToolCallVerified)
		}
		if r.LatencyMS > 0 {
			_, _ = fmt.Fprintf(stdout, " latency_ms=%d", r.LatencyMS)
		}
		if r.Note != "" {
			_, _ = fmt.Fprintf(stdout, " note=%q", r.Note)
		}
		if r.Error != "" {
			_, _ = fmt.Fprintf(stdout, " error=%q", r.Error)
		}
		_, _ = fmt.Fprintln(stdout)
		if !r.Reachable || r.Error != "" || (smoke && r.ToolCallVerified != nil && !*r.ToolCallVerified) {
			allOK = false
		}
	}

	if !allOK {
		return 1
	}
	return 0
}
