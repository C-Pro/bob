package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"bob/internal/adapters"
	"bob/internal/config"
)

func runAdaptersCommand(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		_, _ = fmt.Fprintln(stderr, "Usage: bob adapters <status|verify|promote|rollback|history> [flags]")
		return 2
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "status":
		return runAdaptersStatus(rest, stdout, stderr)
	case "verify":
		return runAdaptersVerify(rest, stdout, stderr)
	case "promote":
		return runAdaptersPromote(rest, stdout, stderr)
	case "rollback":
		return runAdaptersRollback(rest, stdout, stderr)
	case "history":
		return runAdaptersHistory(rest, stdout, stderr)
	default:
		_, _ = fmt.Fprintf(stderr, "Error: unknown adapters subcommand %q (expected status|verify|promote|rollback|history)\n", sub)
		return 2
	}
}

func resolveAdaptersSocket(configPath, socketOverride string) (string, error) {
	if strings.TrimSpace(socketOverride) != "" {
		expanded, err := config.ExpandPath(strings.TrimSpace(socketOverride))
		if err != nil {
			return "", err
		}
		if !filepath.IsAbs(expanded) {
			return "", fmt.Errorf("socket path %q must be absolute", socketOverride)
		}
		return filepath.Clean(expanded), nil
	}
	if strings.TrimSpace(configPath) != "" {
		cfg, err := config.LoadFromFile(configPath)
		if err != nil {
			return "", err
		}
		return cfg.EffectiveAdapterSocketPath()
	}
	if envSock := strings.TrimSpace(os.Getenv("ADAPTER_IPC_SOCKET")); envSock != "" {
		expanded, err := config.ExpandPath(envSock)
		if err != nil {
			return "", err
		}
		if !filepath.IsAbs(expanded) {
			return "", fmt.Errorf("ADAPTER_IPC_SOCKET %q must be absolute", envSock)
		}
		return filepath.Clean(expanded), nil
	}
	return config.DefaultAdapterSocketPath()
}

func writePrettyJSON(w io.Writer, v any) int {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return 1
	}
	return 0
}

func runAdaptersStatus(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bob adapters status", flag.ContinueOnError)
	fs.SetOutput(stderr)
	configVal := fs.String("config", "", "Path to configuration file")
	socketVal := fs.String("socket", "", "Override adapter IPC Unix socket path")
	timeoutVal := fs.Duration("timeout", 15*time.Second, "IPC request timeout")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if len(fs.Args()) > 0 {
		_, _ = fmt.Fprintf(stderr, "Error: unexpected argument %q\n", fs.Args()[0])
		return 2
	}
	sock, err := resolveAdaptersSocket(*configVal, *socketVal)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	cli, err := adapters.NewIPCClient(sock)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeoutVal)
	defer cancel()
	st, err := cli.Status(ctx)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	return writePrettyJSON(stdout, st)
}

func reorderLeadingPositional(args []string, valueFlags map[string]bool) []string {
	var flags, positional []string
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			positional = append(positional, args[i+1:]...)
			break
		}
		if strings.HasPrefix(arg, "-") && arg != "-" {
			flags = append(flags, arg)
			name := strings.TrimLeft(arg, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		positional = append(positional, arg)
	}
	return append(flags, positional...)
}

func runAdaptersVerify(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bob adapters verify", flag.ContinueOnError)
	fs.SetOutput(stderr)
	expectedSHA := fs.String("expected-sha256", "", "Expected 64-char hex manifest SHA-256")
	backendVal := fs.String("backend", "", "Intended serving backend")
	runtimeVal := fs.String("runtime-build", "", "Intended runtime build identifier")
	baseGGUF := fs.String("base-gguf-sha256", "", "Serving base GGUF SHA-256")
	hfModel := fs.String("hf-model-id", "", "Serving HuggingFace model ID")
	hfRev := fs.String("hf-revision", "", "Serving HuggingFace revision")
	containmentRoot := fs.String("containment-root", "", "Optional containment root for relative report_path")
	reordered := reorderLeadingPositional(args, map[string]bool{
		"expected-sha256": true, "backend": true, "runtime-build": true,
		"base-gguf-sha256": true, "hf-model-id": true, "hf-revision": true, "containment-root": true,
	})
	if err := fs.Parse(reordered); err != nil {
		return 2
	}
	if len(fs.Args()) != 1 {
		_, _ = fmt.Fprintln(stderr, "Usage: bob adapters verify <manifest> [--expected-sha256 <sha>] [--backend <kind>] [--runtime-build <id>]")
		return 2
	}
	manifestPath := fs.Args()[0]
	bundle, err := adapters.VerifyBundle(manifestPath, adapters.VerifyOptions{
		ContainmentRoot: strings.TrimSpace(*containmentRoot),
	})
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: bundle verification failed: %v\n", err)
		return 1
	}
	result := map[string]any{
		"verified":        true,
		"manifest_sha256": bundle.ManifestSHA256,
		"outcome":         bundle.Outcome,
		"report_sha256":   bundle.ReportSHA256,
	}
	if strings.TrimSpace(*expectedSHA) != "" || strings.TrimSpace(*backendVal) != "" {
		// ProductionTrustPolicy() only — no test-trust bypass flags exist in CLI.
		prodPolicy := adapters.ProductionTrustPolicy()
		eligErr := adapters.CheckPromotionEligibility(bundle, adapters.PromotionCheckRequest{
			ExpectedManifestSHA256: strings.TrimSpace(*expectedSHA),
			Target: adapters.ServingTarget{
				Backend:               strings.TrimSpace(*backendVal),
				ServingBaseGGUFSHA256: strings.TrimSpace(*baseGGUF),
				HFModelID:             strings.TrimSpace(*hfModel),
				HFRevision:            strings.TrimSpace(*hfRev),
				RuntimeBuild:          strings.TrimSpace(*runtimeVal),
			},
			TrustPolicy: &prodPolicy,
		})
		if eligErr != nil {
			result["promotion_eligible"] = false
			result["promotion_error"] = eligErr.Error()
			_ = writePrettyJSON(stdout, result)
			return 1
		}
		result["promotion_eligible"] = true
	}
	return writePrettyJSON(stdout, result)
}

func runAdaptersPromote(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bob adapters promote", flag.ContinueOnError)
	fs.SetOutput(stderr)
	configVal := fs.String("config", "", "Path to configuration file")
	socketVal := fs.String("socket", "", "Override adapter IPC Unix socket path")
	manifestVal := fs.String("manifest", "", "Path to adapter_manifest.json bundle to stage and verify")
	expectedGen := fs.Uint64("expected-generation", 0, "Required current routing generation for compare-and-swap")
	waitVal := fs.Bool("wait", false, "Wait for the operation to reach a terminal state")
	timeoutVal := fs.Duration("timeout", 2*time.Minute, "IPC request/wait timeout")

	reordered := reorderLeadingPositional(args, map[string]bool{
		"config": true, "socket": true, "manifest": true, "expected-generation": true, "timeout": true,
	})
	if err := fs.Parse(reordered); err != nil {
		return 2
	}
	hasGen := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "expected-generation" {
			hasGen = true
		}
	})
	if len(fs.Args()) != 1 || !hasGen {
		_, _ = fmt.Fprintln(stderr, "Usage: bob adapters promote <manifest-sha256> --expected-generation <n> [--manifest <path>] [--wait]")
		return 2
	}
	sha := strings.TrimSpace(fs.Args()[0])
	if !isValidHexSHA256(sha) {
		_, _ = fmt.Fprintf(stderr, "Error: invalid manifest SHA-256 %q\n", sha)
		return 2
	}
	sock, err := resolveAdaptersSocket(*configVal, *socketVal)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	cli, err := adapters.NewIPCClient(sock)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeoutVal)
	defer cancel()
	op, err := cli.Promote(ctx, adapters.PromoteRequest{
		ManifestPath:       strings.TrimSpace(*manifestVal),
		ManifestSHA256:     sha,
		ExpectedGeneration: *expectedGen,
	})
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	if *waitVal {
		opID := op.OperationID
		op, err = cli.WaitOperation(ctx, opID, 50*time.Millisecond)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error waiting for operation %s: %v\n", opID, err)
			return 1
		}
	}
	code := writePrettyJSON(stdout, op)
	if *waitVal && op.State != adapters.OpStateCommitted {
		return 1
	}
	return code
}

func runAdaptersRollback(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bob adapters rollback", flag.ContinueOnError)
	fs.SetOutput(stderr)
	configVal := fs.String("config", "", "Path to configuration file")
	socketVal := fs.String("socket", "", "Override adapter IPC Unix socket path")
	expectedGen := fs.Uint64("expected-generation", 0, "Required current routing generation for compare-and-swap")
	waitVal := fs.Bool("wait", false, "Wait for the operation to reach a terminal state")
	timeoutVal := fs.Duration("timeout", 2*time.Minute, "IPC request/wait timeout")

	if err := fs.Parse(args); err != nil {
		return 2
	}
	hasGen := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "expected-generation" {
			hasGen = true
		}
	})
	if len(fs.Args()) > 0 || !hasGen {
		_, _ = fmt.Fprintln(stderr, "Usage: bob adapters rollback --expected-generation <n> [--wait]")
		return 2
	}
	sock, err := resolveAdaptersSocket(*configVal, *socketVal)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	cli, err := adapters.NewIPCClient(sock)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeoutVal)
	defer cancel()
	op, err := cli.Rollback(ctx, adapters.RollbackRequest{ExpectedGeneration: *expectedGen})
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	if *waitVal {
		opID := op.OperationID
		op, err = cli.WaitOperation(ctx, opID, 50*time.Millisecond)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error waiting for operation %s: %v\n", opID, err)
			return 1
		}
	}
	code := writePrettyJSON(stdout, op)
	if *waitVal && op.State != adapters.OpStateCommitted {
		return 1
	}
	return code
}

func runAdaptersHistory(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bob adapters history", flag.ContinueOnError)
	fs.SetOutput(stderr)
	configVal := fs.String("config", "", "Path to configuration file")
	socketVal := fs.String("socket", "", "Override adapter IPC Unix socket path")
	limitVal := fs.Int("limit", 50, "Maximum number of history records")
	timeoutVal := fs.Duration("timeout", 15*time.Second, "IPC request timeout")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if len(fs.Args()) > 0 {
		_, _ = fmt.Fprintf(stderr, "Error: unexpected argument %q\n", fs.Args()[0])
		return 2
	}
	sock, err := resolveAdaptersSocket(*configVal, *socketVal)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	cli, err := adapters.NewIPCClient(sock)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeoutVal)
	defer cancel()
	hist, err := cli.History(ctx, *limitVal)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %v\n", err)
		return 1
	}
	return writePrettyJSON(stdout, hist)
}
