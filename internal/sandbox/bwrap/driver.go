package bwrap

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"bob/internal/sandbox"
)

// Driver implements sandbox.Driver using bubblewrap (/usr/bin/bwrap).
type Driver struct {
	bwrapPath          string
	cpuLimit           float64
	memoryLimitMB      int
	dataDir            string
	proxyFwdPath       string
	allowRuntimeBuild  *bool
	forwarderBinary    string
	forwarderPort      int
	tasksMax           int
	fwdMu              sync.Mutex
	mu                 sync.Mutex
	proxies            map[string]*sandbox.FilteringProxy // keyed by userID
	customBlockedCIDRs []string
}

// Config provides configuration parameters for the Bubblewrap driver.
type Config struct {
	CPULimit           float64
	MemoryLimitMB      int
	TasksMax           int
	CustomBlockedCIDRs []string
	ForwarderPort      int
	DataDir            string
	ProxyFwdPath       string
	AllowRuntimeBuild  *bool
}

// NewDriver creates a new Bubblewrap driver with default limits.
func NewDriver() *Driver {
	return NewDriverWithConfig(Config{})
}

// NewDriverWithConfig creates a new Bubblewrap driver with custom resource limits.
func NewDriverWithConfig(cfg Config) *Driver {
	path, _ := exec.LookPath("bwrap")
	mem := cfg.MemoryLimitMB
	if mem <= 0 {
		mem = 512
	}
	cpu := cfg.CPULimit
	if cpu <= 0 {
		cpu = 1.0
	}
	tasks := cfg.TasksMax
	if tasks <= 0 {
		tasks = 64
	}
	fwdPort := cfg.ForwarderPort
	if fwdPort <= 0 {
		fwdPort = sandbox.DefaultForwarderPort
	}
	dataDir := strings.TrimSpace(cfg.DataDir)
	if dataDir == "" {
		dataDir = "./data"
	}
	return &Driver{
		bwrapPath:          path,
		cpuLimit:           cpu,
		memoryLimitMB:      mem,
		tasksMax:           tasks,
		dataDir:            dataDir,
		proxyFwdPath:       cfg.ProxyFwdPath,
		allowRuntimeBuild:  cfg.AllowRuntimeBuild,
		customBlockedCIDRs: cfg.CustomBlockedCIDRs,
		forwarderPort:      fwdPort,
		proxies:            make(map[string]*sandbox.FilteringProxy),
	}
}

func (d *Driver) getForwarderBinary() (string, error) {
	d.fwdMu.Lock()
	defer d.fwdMu.Unlock()
	if d.forwarderBinary != "" {
		return d.forwarderBinary, nil
	}
	fwd, err := sandbox.EnsureForwarderBinary(sandbox.ForwarderConfig{
		DataDir:           d.dataDir,
		ProxyFwdPath:      d.proxyFwdPath,
		AllowRuntimeBuild: d.allowRuntimeBuild,
	})
	if err != nil {
		return "", fmt.Errorf("failed to ensure forwarder binary: %w", err)
	}
	d.forwarderBinary = fwd
	return d.forwarderBinary, nil
}

// Type returns the driver type.
func (d *Driver) Type() sandbox.DriverType {
	return sandbox.DriverBwrap
}

// Available checks if the bwrap binary exists on PATH.
func (d *Driver) Available(ctx context.Context) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.bwrapPath != "" {
		return true
	}
	path, err := exec.LookPath("bwrap")
	if err == nil && path != "" {
		d.bwrapPath = path
		return true
	}
	return false
}

// Create initializes workspace resources and sets up a network filtering proxy if needed.
func (d *Driver) Create(ctx context.Context, sbx *sandbox.UserSandbox, userWorkspaceDir string) error {
	if !d.Available(ctx) {
		return errors.New("bubblewrap (bwrap) is not available on host")
	}

	absWorkspace, err := filepath.Abs(userWorkspaceDir)
	if err != nil {
		return fmt.Errorf("failed to resolve user workspace directory: %w", err)
	}
	if !sbx.WorkspaceExternal {
		if err := os.MkdirAll(absWorkspace, 0o755); err != nil {
			return fmt.Errorf("failed to create user workspace directory: %w", err)
		}
	} else {
		fi, err := os.Stat(absWorkspace)
		if err != nil || !fi.IsDir() {
			return fmt.Errorf("external workspace %q does not exist or is not a directory", absWorkspace)
		}
	}
	sbx.SetWorkspaceDir(absWorkspace)

	// Harmless startup probe to verify bwrap execution
	// nosemgrep: go.lang.security.audit.dangerous-exec-command.dangerous-exec-command
	probeCmd := exec.CommandContext(ctx, d.bwrapPath, "--version")
	if out, err := probeCmd.CombinedOutput(); err != nil {
		return fmt.Errorf("bubblewrap probe failed: %w (output: %s)", err, string(out))
	}

	if sbx.Network.Mode == sandbox.NetworkRestricted {
		if _, err := d.getForwarderBinary(); err != nil {
			return fmt.Errorf("failed to ensure forwarder binary for user %s: %w", sbx.UserID, err)
		}

		h := sha256.Sum256([]byte(sbx.UserID))
		sockDir, err := os.MkdirTemp("", fmt.Sprintf("bob-p-%s-", hex.EncodeToString(h[:4])))
		if err != nil {
			return fmt.Errorf("failed to create proxy socket directory: %w", err)
		}
		sockPath := filepath.Join(sockDir, "proxy.sock")
		proxy, err := sandbox.NewFilteringProxyWithConfig(sandbox.ProxyConfig{
			Policy:        sbx.Network,
			ListenTCP:     "none",
			SocketPath:    sockPath,
			CustomBlocked: d.customBlockedCIDRs,
		})
		if err != nil {
			_ = os.RemoveAll(sockDir)
			return fmt.Errorf("failed to start filtering proxy for user %s: %w", sbx.UserID, err)
		}

		d.mu.Lock()
		if existing, ok := d.proxies[sbx.UserID]; ok {
			if err := existing.Close(); err != nil {
				slog.Warn("failed to close existing bwrap proxy", "user", sbx.UserID, "error", err)
			}
		}
		d.proxies[sbx.UserID] = proxy
		d.mu.Unlock()
	}

	return nil
}

// Exec executes a command inside the bwrap sandbox.
func (d *Driver) Exec(ctx context.Context, sbx *sandbox.UserSandbox, cmd []string, timeout time.Duration) (*sandbox.ExecResult, error) {
	if !d.Available(ctx) {
		return nil, errors.New("bubblewrap (bwrap) is not available on host")
	}
	if len(cmd) == 0 {
		return nil, errors.New("command cannot be empty")
	}

	execCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	args, err := d.buildArgs(sbx, cmd)
	if err != nil {
		return nil, err
	}

	var bwrapCmd *exec.Cmd
	if hasSystemdUserScope() {
		sysArgs := buildSystemdArgs(d.memoryLimitMB, d.cpuLimit, d.tasksMax, d.bwrapPath, args)
		// nosemgrep: go.lang.security.audit.dangerous-exec-command.dangerous-exec-command
		bwrapCmd = exec.CommandContext(execCtx, "systemd-run", sysArgs...)
	} else {
		slog.Warn("systemd-run --user not available; bwrap running without cgroup resource limits (MemoryMax/TasksMax/CPUQuota)", "user", sbx.UserID)
		// nosemgrep: go.lang.security.audit.dangerous-exec-command.dangerous-exec-command
		bwrapCmd = exec.CommandContext(execCtx, d.bwrapPath, args...)
	}

	stdout := sandbox.NewBoundedBuffer(sandbox.DefaultMaxOutputBytes)
	stderr := sandbox.NewBoundedBuffer(sandbox.DefaultMaxOutputBytes)
	bwrapCmd.Stdout = stdout
	bwrapCmd.Stderr = stderr

	startTime := time.Now()
	err = bwrapCmd.Run()
	duration := time.Since(startTime)

	if execCtx.Err() != nil {
		var timeoutMsg string
		if ctx.Err() != nil {
			timeoutMsg = "command execution cancelled: parent context deadline exceeded or cancelled"
		} else {
			timeoutMsg = fmt.Sprintf("command timed out after %v; specify a higher timeout_seconds in tool arguments if needed", timeout.Round(time.Second))
		}
		errStr := stderr.String()
		if errStr != "" {
			errStr += "\n" + timeoutMsg
		} else {
			errStr = timeoutMsg
		}
		return &sandbox.ExecResult{
			ExitCode: -1,
			Stdout:   stdout.String(),
			Stderr:   errStr,
			Duration: duration,
		}, nil
	}

	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			if status, ok := exitErr.Sys().(syscall.WaitStatus); ok {
				exitCode = status.ExitStatus()
			} else {
				exitCode = 1
			}
		} else {
			return nil, fmt.Errorf("bwrap execution failed: %w", err)
		}
	}

	return &sandbox.ExecResult{
		ExitCode: exitCode,
		Stdout:   stdout.String(),
		Stderr:   stderr.String(),
		Duration: duration,
	}, nil
}

// Destroy cleans up resources and shuts down filtering proxies associated with the user.
func (d *Driver) Destroy(ctx context.Context, sbx *sandbox.UserSandbox) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if proxy, ok := d.proxies[sbx.UserID]; ok {
		if err := proxy.Close(); err != nil {
			slog.Warn("failed to close bwrap filtering proxy on destroy", "user", sbx.UserID, "error", err)
		}
		delete(d.proxies, sbx.UserID)
	}
	return nil
}

func (d *Driver) buildArgs(sbx *sandbox.UserSandbox, cmd []string) ([]string, error) {
	args := []string{
		"--die-with-parent",
	}

	// Network configuration
	switch sbx.Network.Mode {
	case sandbox.NetworkFull:
		// Unshare namespaces except network
		args = append(args, "--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-uts")
		d.mountNetFiles(&args)

	case sandbox.NetworkRestricted:
		// Enforce kernel network namespace airgap: unshare all namespaces including network.
		// Loopback (lo) is the ONLY network interface inside the sandbox.
		// Any raw TCP/UDP socket attempt to external or LAN IPs fails immediately with ENETUNREACH.
		args = append(args, "--unshare-all")
		d.mountNetFiles(&args)

	case sandbox.NetworkNone:
		fallthrough
	default:
		// Isolate everything including network
		args = append(args, "--unshare-all")
	}

	// Collect complete protected set so every host mount source (system dirs, workspace, extra paths) is checked.
	allProtected := append(sandbox.DefaultSensitivePaths(), sbx.ProtectedPaths...)
	if d.dataDir != "" {
		allProtected = append(allProtected, d.dataDir, filepath.Join(d.dataDir, "adapters"))
	}

	// Mount essential host system directories (read-only)
	systemDirs := []string{"/usr", "/lib", "/lib64", "/bin", "/etc/alternatives"}
	for _, sysDir := range systemDirs {
		if fi, err := os.Stat(sysDir); err == nil && fi.IsDir() {
			realSys, rErr := filepath.EvalSymlinks(sysDir)
			if rErr != nil {
				realSys = sysDir
			}
			for _, p := range allProtected {
				if p == "" {
					continue
				}
				pCanon := sandbox.CanonicalizeProtected(p)
				if sandbox.IsSubpath(realSys, pCanon) && (strings.HasSuffix(pCanon, "/adapters") || strings.HasSuffix(pCanon, "/bob") || strings.HasSuffix(pCanon, ".sock")) {
					return nil, fmt.Errorf("system mount %q overlaps protected path %q", realSys, pCanon)
				}
			}
			args = append(args, "--ro-bind", sysDir, sysDir)
		}
	}

	// Mount standard pseudo filesystems
	args = append(args,
		"--proc", "/proc",
		"--dev", "/dev",
		"--tmpfs", "/tmp",
	)

	// Mount extra toolchain/user paths (read-only) and collect bin paths
	var extraBinPaths []string
	if len(sbx.ExtraPaths) > 0 {
		protected := append(sandbox.DefaultSensitivePaths(), sbx.ProtectedPaths...)
		if d.dataDir != "" {
			protected = append(protected, d.dataDir)
		}
		if sbx.GetWorkspaceDir() != "" {
			protected = append(protected, sbx.GetWorkspaceDir())
		}
		mountedExtra := make(map[string]bool)
		seenBin := make(map[string]bool)
		for _, p := range sbx.ExtraPaths {
			resolved, err := sandbox.ResolveExtraPath(p, "", protected)
			if err != nil {
				return nil, fmt.Errorf("invalid extra path %q: %w", p, err)
			}
			if !mountedExtra[resolved.HostMountPath] {
				mountedExtra[resolved.HostMountPath] = true
				args = append(args, "--ro-bind", resolved.HostMountPath, resolved.HostMountPath)
			}
			if !seenBin[resolved.SandboxBinPath] {
				seenBin[resolved.SandboxBinPath] = true
				extraBinPaths = append(extraBinPaths, resolved.SandboxBinPath)
			}
		}
	}

	// Mount user workspace directory or subdirectories
	userWorkspaceDir := sbx.GetWorkspaceDir()
	if userWorkspaceDir == "" {
		userWorkspaceDir = filepath.Clean(filepath.Join("./data/sandboxes", sbx.UserID))
	}
	absWorkspace, err := filepath.Abs(userWorkspaceDir)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve workspace directory: %w", err)
	}
	if !sbx.WorkspaceExternal {
		if err := os.MkdirAll(absWorkspace, 0o755); err != nil {
			return nil, fmt.Errorf("failed to ensure workspace directory: %w", err)
		}
	} else {
		fi, err := os.Stat(absWorkspace)
		if err != nil || !fi.IsDir() {
			return nil, fmt.Errorf("external workspace %q does not exist or is not a directory", absWorkspace)
		}
	}
	if realWS, rErr := filepath.EvalSymlinks(absWorkspace); rErr == nil {
		wsProtected := append(sandbox.DefaultSensitivePaths(), sbx.ProtectedPaths...)
		if d.dataDir != "" {
			wsProtected = append(wsProtected, filepath.Join(d.dataDir, "adapters"))
		}
		realDataDir := ""
		if d.dataDir != "" {
			realDataDir = sandbox.CanonicalizeProtected(d.dataDir)
		}
		for _, p := range wsProtected {
			if p == "" {
				continue
			}
			pCanon := sandbox.CanonicalizeProtected(p)
			// manager.go appends the workspace itself to ProtectedPaths so extraPaths cannot overlap it.
			if pCanon == realWS {
				continue
			}
			if !sbx.WorkspaceExternal && realDataDir != "" && pCanon == realDataDir {
				continue
			}
			if sandbox.IsSubpath(realWS, pCanon) || sandbox.IsSubpath(pCanon, realWS) {
				return nil, fmt.Errorf("workspace %q overlaps protected path %q", realWS, pCanon)
			}
		}
		absWorkspace = realWS
	}

	var wholeWorkspaceMount *sandbox.UserMount
	var subMounts []sandbox.UserMount

	for i := range sbx.Mounts {
		m := &sbx.Mounts[i]
		_, isWhole, err := sandbox.ValidateMountPath(absWorkspace, m.RelativePath)
		if err != nil {
			return nil, fmt.Errorf("invalid mount %q: %w", m.RelativePath, err)
		}
		if isWhole {
			if wholeWorkspaceMount == nil {
				wholeWorkspaceMount = m
			}
		} else {
			subMounts = append(subMounts, *m)
		}
	}

	if wholeWorkspaceMount != nil {
		if wholeWorkspaceMount.ReadOnly {
			args = append(args, "--ro-bind", absWorkspace, sandbox.DefaultWorkspaceMountPath)
		} else {
			args = append(args, "--bind", absWorkspace, sandbox.DefaultWorkspaceMountPath)
		}
	} else {
		// Isolate scratch workspace on tmpfs
		args = append(args, "--tmpfs", sandbox.DefaultWorkspaceMountPath)
		for _, m := range subMounts {
			hostSubpath, _, err := sandbox.ValidateMountPath(absWorkspace, m.RelativePath)
			if err != nil {
				return nil, fmt.Errorf("invalid mount %q: %w", m.RelativePath, err)
			}
			if err := os.MkdirAll(hostSubpath, 0o755); err != nil {
				return nil, fmt.Errorf("failed to prepare mount path %q: %w", hostSubpath, err)
			}
			cleanDest, err := sandbox.ValidateSandboxMountPath(m.SandboxPath)
			if err != nil {
				return nil, fmt.Errorf("invalid sandbox mount destination %q: %w", m.SandboxPath, err)
			}
			sandboxDest := cleanDest
			if sandboxDest == "" {
				sandboxDest = filepath.Join(sandbox.DefaultWorkspaceMountPath, m.RelativePath)
			}
			if m.ReadOnly {
				args = append(args, "--ro-bind", hostSubpath, sandboxDest)
			} else {
				args = append(args, "--bind", hostSubpath, sandboxDest)
			}
		}
	}

	args = append(args, "--chdir", sandbox.DefaultWorkspaceMountPath)

	var proxySockPath string
	var fwdBinary string
	if sbx.Network.Mode == sandbox.NetworkRestricted {
		d.mu.Lock()
		proxy := d.proxies[sbx.UserID]
		d.mu.Unlock()
		if proxy != nil && proxy.SocketPath() != "" {
			proxySockPath = proxy.SocketPath()
			args = append(args, "--dir", "/run", "--bind", proxySockPath, "/run/proxy.sock")

			fwd, err := d.getForwarderBinary()
			if err != nil {
				return nil, err
			}
			fwdBinary = fwd
			args = append(args, "--dir", "/run/proxy", "--ro-bind", fwdBinary, "/run/proxy/fwd")
		}
	}

	sandboxPath := "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
	if len(extraBinPaths) > 0 {
		sandboxPath = strings.Join(extraBinPaths, ":") + ":" + sandboxPath
	}

	homeDir := sandbox.DefaultWorkspaceMountPath
	if sbx.WorkspaceExternal {
		homeDir = "/tmp/bob-cache/home"
	}

	// Configure environment inside the sandbox
	args = append(args,
		"--clearenv",
		"--setenv", "PATH", sandboxPath,
		"--setenv", "HOME", homeDir,
		"--setenv", "PWD", sandbox.DefaultWorkspaceMountPath,
		"--setenv", "TERM", "dumb",
	)

	cacheDir := sbx.GetCacheDir()
	if cacheDir != "" {
		if _, err := os.Stat(cacheDir); err == nil {
			args = append(args, "--bind", cacheDir, "/tmp/bob-cache")
		} else {
			args = append(args, "--dir", "/tmp/bob-cache")
		}
	} else {
		args = append(args, "--dir", "/tmp/bob-cache")
	}
	args = append(args,
		"--dir", "/tmp/bob-cache/home",
		"--dir", "/tmp/bob-cache/go",
		"--dir", "/tmp/bob-cache/go-build",
		"--dir", "/tmp/bob-cache/golangci-lint",
		"--dir", "/tmp/bob-cache/npm",
		"--dir", "/tmp/bob-cache/pip",
		"--setenv", "GOCACHE", "/tmp/bob-cache/go-build",
		"--setenv", "GOPATH", "/tmp/bob-cache/go",
		"--setenv", "GOLANGCI_LINT_CACHE", "/tmp/bob-cache/golangci-lint",
		"--setenv", "npm_config_cache", "/tmp/bob-cache/npm",
		"--setenv", "PIP_CACHE_DIR", "/tmp/bob-cache/pip",
	)

	if sbx.Network.Mode == sandbox.NetworkRestricted {
		d.mu.Lock()
		proxy := d.proxies[sbx.UserID]
		d.mu.Unlock()
		if proxy != nil {
			proxyAddr := fmt.Sprintf("http://127.0.0.1:%d", d.forwarderPort)
			args = append(args,
				"--setenv", "http_proxy", proxyAddr,
				"--setenv", "https_proxy", proxyAddr,
				"--setenv", "HTTP_PROXY", proxyAddr,
				"--setenv", "HTTPS_PROXY", proxyAddr,
				"--setenv", "all_proxy", proxyAddr,
				"--setenv", "ALL_PROXY", proxyAddr,
				"--setenv", "no_proxy", "localhost,127.0.0.1",
				"--setenv", "NO_PROXY", "localhost,127.0.0.1",
			)
		}
	}

	// Append command
	if fwdBinary != "" {
		args = append(args, "/run/proxy/fwd", "-tcp", fmt.Sprintf("127.0.0.1:%d", d.forwarderPort), "-sock", "/run/proxy.sock", "--")
		args = append(args, cmd...)
	} else {
		args = append(args, cmd...)
	}

	return args, nil
}

func (d *Driver) mountNetFiles(args *[]string) {
	netFiles := []string{"/etc/resolv.conf", "/etc/ssl", "/etc/ca-certificates"}
	for _, f := range netFiles {
		realPath, err := filepath.EvalSymlinks(f)
		if err != nil {
			realPath = f
		}
		if _, err := os.Stat(realPath); err == nil {
			*args = append(*args, "--ro-bind", realPath, f)
		}
	}
}

func hasSystemdUserScope() bool {
	cmd := exec.Command("systemd-run", "--user", "--scope", "-q", "true")
	return cmd.Run() == nil
}

func buildSystemdArgs(memMB int, cpuLimit float64, tasksMax int, bwrapPath string, bwrapArgs []string) []string {
	if memMB <= 0 {
		memMB = 512
	}
	if tasksMax <= 0 {
		tasksMax = 64
	}
	sysArgs := []string{
		"--user", "--scope", "-q",
		"-p", fmt.Sprintf("MemoryMax=%dM", memMB),
		"-p", fmt.Sprintf("TasksMax=%d", tasksMax),
	}
	if cpuLimit > 0 {
		sysArgs = append(sysArgs, "-p", fmt.Sprintf("CPUQuota=%d%%", int(cpuLimit*100)))
	}
	sysArgs = append(sysArgs, "--", bwrapPath)
	sysArgs = append(sysArgs, bwrapArgs...)
	return sysArgs
}
