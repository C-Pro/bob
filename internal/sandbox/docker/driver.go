package docker

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"bob/internal/sandbox"
)

// Driver implements sandbox.Driver using the Docker Engine API over Unix socket.
// It is 100% pure Go and CGO-free, requiring no 3rd-party Docker SDK dependencies.
type Driver struct {
	socketPath          string
	allowedImages       []string
	registryAuth        string
	metadataTokenURL    string
	cpuLimit            float64
	memoryLimitMB       int
	tasksMax            int
	dataDir             string
	hostDataDir         string
	proxyFwdPath        string
	allowRuntimeBuild   *bool
	client              *http.Client
	mu                  sync.Mutex
	proxies             map[string]*sandbox.FilteringProxy // keyed by userID
	customBlockedCIDRs  []string
	forwarderPort       int
	resolver            *net.Resolver
	hostDataDirDetected bool
	rootlessDetected    bool
	rootless            bool
}

// Config provides configuration parameters for the Docker driver.
type Config struct {
	SocketPath         string
	AllowedImages      []string
	RegistryAuth       string
	CPULimit           float64
	MemoryLimitMB      int
	TasksMax           int
	DataDir            string
	HostDataDir        string
	ProxyFwdPath       string
	AllowRuntimeBuild  *bool
	CustomBlockedCIDRs []string
	ForwarderPort      int
	Resolver           *net.Resolver
}

// NewDriver creates a new Docker Sibling driver.
func NewDriver(cfg Config) *Driver {
	socket := cfg.SocketPath
	if socket == "" {
		socket = "/var/run/docker.sock"
	}
	cpu := cfg.CPULimit
	if cpu <= 0 {
		cpu = 1.0
	}
	mem := cfg.MemoryLimitMB
	if mem <= 0 {
		mem = 512
	}
	tasks := cfg.TasksMax
	if tasks <= 0 {
		tasks = 64
	}

	transport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "unix", socket)
		},
		DisableKeepAlives: false,
	}

	hostData := strings.TrimSpace(cfg.HostDataDir)
	if hostData != "" {
		hostData = filepath.Clean(hostData)
	}

	fwdPort := cfg.ForwarderPort
	if fwdPort <= 0 {
		fwdPort = sandbox.DefaultForwarderPort
	}

	return &Driver{
		socketPath:         socket,
		allowedImages:      cfg.AllowedImages,
		registryAuth:       strings.TrimSpace(cfg.RegistryAuth),
		cpuLimit:           cpu,
		memoryLimitMB:      mem,
		tasksMax:           tasks,
		dataDir:            strings.TrimSpace(cfg.DataDir),
		hostDataDir:        hostData,
		proxyFwdPath:       cfg.ProxyFwdPath,
		allowRuntimeBuild:  cfg.AllowRuntimeBuild,
		customBlockedCIDRs: cfg.CustomBlockedCIDRs,
		forwarderPort:      fwdPort,
		resolver:           cfg.Resolver,
		client: &http.Client{
			Transport: transport,
			Timeout:   10 * time.Minute,
		},
		proxies: make(map[string]*sandbox.FilteringProxy),
	}
}

// toHostPath translates a container-local path under dataDir to the corresponding hostDataDir path.
// If hostDataDir is empty, containerPath is resolved to an absolute host path.
// If hostDataDir is set, containerPath must be within dataDir, otherwise an error is returned.
func (d *Driver) toHostPath(containerPath string) (string, error) {
	absContainerPath, err := filepath.Abs(containerPath)
	if err != nil {
		return "", fmt.Errorf("failed to resolve container path %q: %w", containerPath, err)
	}
	if d.hostDataDir == "" {
		return absContainerPath, nil
	}
	if d.dataDir == "" {
		return "", errors.New("host data directory is configured but data directory is empty")
	}
	absData, err := filepath.Abs(d.dataDir)
	if err != nil {
		return "", fmt.Errorf("failed to resolve data directory %q: %w", d.dataDir, err)
	}
	rel, err := filepath.Rel(absData, absContainerPath)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path %q is outside data directory %q and cannot be mapped to host data directory %q", containerPath, d.dataDir, d.hostDataDir)
	}
	return filepath.Join(d.hostDataDir, rel), nil
}

// Type returns the driver type.
func (d *Driver) Type() sandbox.DriverType {
	return sandbox.DriverDocker
}

// Available pings the Docker daemon to check if the Unix socket is functional.
func (d *Driver) Available(ctx context.Context) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://localhost/_ping", nil)
	if err != nil {
		return false
	}
	resp, err := d.client.Do(req)
	if err != nil {
		return false
	}
	defer func() { _ = resp.Body.Close() }()
	return resp.StatusCode == http.StatusOK
}

func securityOptionsHasRootless(opts []string) bool {
	for _, opt := range opts {
		for _, token := range strings.Split(opt, ",") {
			trimmed := strings.TrimSpace(token)
			if trimmed == "name=rootless" || trimmed == "rootless" {
				return true
			}
		}
	}
	return false
}

// isRootlessDaemon checks and caches whether the target Docker daemon runs in rootless mode.
// On rootless daemons, container UID 0 maps to the unprivileged host user UID:GID.
func (d *Driver) isRootlessDaemon(ctx context.Context) bool {
	d.mu.Lock()
	if d.rootlessDetected {
		res := d.rootless
		d.mu.Unlock()
		return res
	}
	d.mu.Unlock()

	infoCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(infoCtx, http.MethodGet, "http://localhost/info", nil)
	if err != nil {
		return false
	}
	resp, err := d.client.Do(req)
	if err != nil {
		return false
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return false
	}

	var info struct {
		SecurityOptions []string `json:"SecurityOptions"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return false
	}

	rootless := securityOptionsHasRootless(info.SecurityOptions)
	d.mu.Lock()
	d.rootlessDetected = true
	d.rootless = rootless
	d.mu.Unlock()
	return rootless
}

// Create spawns an idle sandbox container and initializes user mounts.
func (d *Driver) Create(ctx context.Context, sbx *sandbox.UserSandbox, userWorkspaceDir string) (err error) {
	if len(sbx.ExtraPaths) > 0 {
		return errors.New("extra_paths is currently not supported with docker driver")
	}
	d.mu.Lock()
	needDetect := !d.hostDataDirDetected && d.hostDataDir == "" && d.dataDir != ""
	if needDetect {
		d.hostDataDirDetected = true
	}
	d.mu.Unlock()
	if needDetect {
		if detected := d.detectHostDataDir(ctx); detected != "" {
			d.mu.Lock()
			if d.hostDataDir == "" {
				d.hostDataDir = detected
			}
			d.mu.Unlock()
		}
	}

	image := strings.TrimSpace(sbx.DockerImage)
	if image == "" {
		if len(d.allowedImages) > 0 {
			image = d.allowedImages[0]
		} else {
			image = "alpine:latest"
		}
		sbx.DockerImage = image
	}

	if err := sandbox.ValidateImage(image, d.allowedImages); err != nil {
		return err
	}

	if !sbx.WorkspaceExternal {
		if err := os.MkdirAll(userWorkspaceDir, 0o755); err != nil {
			return fmt.Errorf("failed to create user workspace directory: %w", err)
		}
	} else {
		fi, err := os.Stat(userWorkspaceDir)
		if err != nil || !fi.IsDir() {
			return fmt.Errorf("external workspace %q does not exist or is not a directory", userWorkspaceDir)
		}
	}

	absWorkspace, err := filepath.Abs(userWorkspaceDir)
	if err != nil {
		return fmt.Errorf("failed to resolve workspace directory: %w", err)
	}
	sbx.SetWorkspaceDir(absWorkspace)

	createdProxy := false
	var restrictedBinds []string
	if sbx.Network.Mode == sandbox.NetworkRestricted {
		fwdBinary, err := sandbox.EnsureForwarderBinary(sandbox.ForwarderConfig{
			DataDir:           d.dataDir,
			ProxyFwdPath:      d.proxyFwdPath,
			AllowRuntimeBuild: d.allowRuntimeBuild,
		})
		if err != nil {
			return fmt.Errorf("failed to ensure proxy forwarder binary: %w", err)
		}

		proxyDir := d.getProxyDirForSandbox(sbx)
		if err := os.MkdirAll(proxyDir, 0o755); err != nil {
			return fmt.Errorf("failed to create proxy directory: %w", err)
		}
		if err := checkNoExec(proxyDir); err != nil {
			return fmt.Errorf("failed to prepare proxy directory: %w", err)
		}
		// Hardlink or copy real forwarder binary into proxyDir/fwd so a single bind mount
		// /run/proxy:ro contains both the forwarder binary and unix domain socket without
		// fragile overlapping mounts.
		fwdDest := filepath.Join(proxyDir, "fwd")
		_ = os.Remove(fwdDest)
		if err := os.Link(fwdBinary, fwdDest); err != nil {
			if err := sandbox.CopyFile(fwdBinary, fwdDest, 0o755); err != nil {
				return fmt.Errorf("failed to prepare forwarder binary in proxy directory: %w", err)
			}
		}
		hostProxyDir, err := d.toHostPath(proxyDir)
		if err != nil {
			return fmt.Errorf("failed to resolve host path for proxy directory: %w", err)
		}
		sockPath := filepath.Join(proxyDir, "proxy.sock")

		d.mu.Lock()
		if existing, ok := d.proxies[sbx.UserID]; ok {
			if err := existing.Close(); err != nil {
				slog.Warn("failed to close existing proxy", "user", sbx.UserID, "error", err)
			}
		}
		proxy, err := sandbox.NewFilteringProxyWithConfig(sandbox.ProxyConfig{
			Policy:        sbx.Network,
			ListenTCP:     "none",
			SocketPath:    sockPath,
			CustomBlocked: d.customBlockedCIDRs,
			Resolver:      d.resolver,
		})
		if err != nil {
			d.mu.Unlock()
			return fmt.Errorf("failed to start filtering proxy for user %s: %w", sbx.UserID, err)
		}
		if err := os.Chmod(sockPath, 0o660); err != nil {
			_ = proxy.Close()
			d.mu.Unlock()
			return fmt.Errorf("failed to chmod proxy socket: %w", err)
		}
		d.proxies[sbx.UserID] = proxy
		createdProxy = true
		d.mu.Unlock()

		restrictedBinds = append(restrictedBinds,
			fmt.Sprintf("%s:/run/proxy:ro", hostProxyDir),
		)
	}
	defer func() {
		if err != nil && createdProxy {
			d.mu.Lock()
			if p, ok := d.proxies[sbx.UserID]; ok {
				if cErr := p.Close(); cErr != nil {
					slog.Warn("error closing proxy during create rollback", "user", sbx.UserID, "error", cErr)
				}
				delete(d.proxies, sbx.UserID)
			}
			d.mu.Unlock()
			_ = os.RemoveAll(d.getProxyDirForSandbox(sbx))
		}
	}()

	var binds []string
	var mounts []map[string]interface{}
	var wholeWorkspaceMount *sandbox.UserMount
	var subMounts []sandbox.UserMount

	for i := range sbx.Mounts {
		m := &sbx.Mounts[i]
		_, isWhole, err := sandbox.ValidateMountPath(absWorkspace, m.RelativePath)
		if err != nil {
			return fmt.Errorf("invalid mount %q: %w", m.RelativePath, err)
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
		if sbx.WorkspaceExternal {
			hostMountSource := absWorkspace
			if d.hostDataDir != "" && d.dataDir != "" {
				absData, _ := filepath.Abs(d.dataDir)
				rel, relErr := filepath.Rel(absData, absWorkspace)
				if relErr == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
					translated, err := d.toHostPath(absWorkspace)
					if err != nil {
						return fmt.Errorf("failed to resolve host path for workspace: %w", err)
					}
					hostMountSource = translated
				}
			}
			mounts = append(mounts, map[string]interface{}{
				"Target":   sandbox.DefaultWorkspaceMountPath,
				"Source":   hostMountSource,
				"Type":     "bind",
				"ReadOnly": wholeWorkspaceMount.ReadOnly,
			})
		} else {
			mode := "rw"
			if wholeWorkspaceMount.ReadOnly {
				mode = "ro"
			}
			hostMountSource, err := d.toHostPath(absWorkspace)
			if err != nil {
				return fmt.Errorf("failed to resolve host path for workspace: %w", err)
			}
			binds = append(binds, fmt.Sprintf("%s:%s:%s", hostMountSource, sandbox.DefaultWorkspaceMountPath, mode))
		}
	} else {
		for _, m := range subMounts {
			hostSubpath, _, err := sandbox.ValidateMountPath(absWorkspace, m.RelativePath)
			if err != nil {
				return fmt.Errorf("invalid mount %q: %w", m.RelativePath, err)
			}
			if err := os.MkdirAll(hostSubpath, 0o755); err != nil {
				return fmt.Errorf("failed to prepare mount subpath %q: %w", hostSubpath, err)
			}
			cleanDest, err := sandbox.ValidateSandboxMountPath(m.SandboxPath)
			if err != nil {
				return fmt.Errorf("invalid sandbox mount destination %q: %w", m.SandboxPath, err)
			}
			dest := cleanDest
			if dest == "" {
				dest = filepath.Join(sandbox.DefaultWorkspaceMountPath, m.RelativePath)
			}
			mode := "rw"
			if m.ReadOnly {
				mode = "ro"
			}
			hostMountSource, err := d.toHostPath(hostSubpath)
			if err != nil {
				return fmt.Errorf("failed to resolve host path for mount %q: %w", m.RelativePath, err)
			}
			binds = append(binds, fmt.Sprintf("%s:%s:%s", hostMountSource, dest, mode))
		}
	}

	binds = append(binds, restrictedBinds...)

	networkMode := "none"
	if sbx.Network.Mode == sandbox.NetworkFull {
		networkMode = "bridge"
	}

	tasksMax := d.tasksMax
	if tasksMax <= 0 {
		tasksMax = 64
	}
	pidsLimit := int64(tasksMax)
	memBytes := int64(d.memoryLimitMB) * 1024 * 1024
	nanoCPUs := int64(d.cpuLimit * 1e9)
	hostConfig := map[string]interface{}{
		"NetworkMode": networkMode,
		"Binds":       binds,
		"Memory":      memBytes,
		"NanoCPUs":    nanoCPUs,
		"PidsLimit":   pidsLimit,
		"SecurityOpt": []string{"no-new-privileges"},
		"CapDrop":     []string{"ALL"},
		"Init":        true,
	}
	if len(mounts) > 0 {
		hostConfig["Mounts"] = mounts
	}

	containerCmd := []string{"sleep", "infinity"}
	if sbx.Network.Mode == sandbox.NetworkRestricted {
		containerCmd = []string{
			"/run/proxy/fwd",
			"-daemon",
			"-tcp", fmt.Sprintf("127.0.0.1:%d", d.forwarderPort),
			"-sock", "/run/proxy/proxy.sock",
		}
	}

	containerUser := fmt.Sprintf("%d:%d", os.Getuid(), os.Getgid())
	if d.isRootlessDaemon(ctx) {
		containerUser = "0:0"
	}

	createPayload := map[string]interface{}{
		"Image":      image,
		"Cmd":        containerCmd,
		"User":       containerUser,
		"WorkingDir": sandbox.DefaultWorkspaceMountPath,
		"HostConfig": hostConfig,
	}

	bodyJSON, err := json.Marshal(createPayload)
	if err != nil {
		return fmt.Errorf("failed to encode container payload: %w", err)
	}

	createReq, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://localhost/containers/create", bytes.NewReader(bodyJSON))
	if err != nil {
		return fmt.Errorf("failed to build container create request: %w", err)
	}
	createReq.Header.Set("Content-Type", "application/json")

	createResp, err := d.client.Do(createReq)
	if err != nil {
		return fmt.Errorf("failed to connect to docker daemon: %w", err)
	}

	if createResp.StatusCode == http.StatusNotFound {
		_ = createResp.Body.Close()
		// Image is missing locally; pull it and retry container create
		if pullErr := d.pullImage(ctx, image); pullErr != nil {
			return fmt.Errorf("image %s missing locally and pull failed: %w", image, pullErr)
		}

		retryReq, rErr := http.NewRequestWithContext(ctx, http.MethodPost, "http://localhost/containers/create", bytes.NewReader(bodyJSON))
		if rErr != nil {
			return fmt.Errorf("failed to build retry container create request: %w", rErr)
		}
		retryReq.Header.Set("Content-Type", "application/json")

		createResp, err = d.client.Do(retryReq)
		if err != nil {
			return fmt.Errorf("failed to retry container create after image pull: %w", err)
		}
	}
	defer func() { _ = createResp.Body.Close() }()

	if createResp.StatusCode != http.StatusCreated {
		respBody, _ := io.ReadAll(createResp.Body)
		return fmt.Errorf("docker container create returned status %d: %s", createResp.StatusCode, string(respBody))
	}

	var createResult struct {
		ID string `json:"Id"`
	}
	if err := json.NewDecoder(createResp.Body).Decode(&createResult); err != nil {
		return fmt.Errorf("failed to decode container create response: %w", err)
	}
	sbx.SetInternalID(createResult.ID)

	// Start container
	startURL := fmt.Sprintf("http://localhost/containers/%s/start", sbx.GetInternalID())
	startReq, err := http.NewRequestWithContext(ctx, http.MethodPost, startURL, nil)
	if err != nil {
		if dErr := d.Destroy(ctx, sbx); dErr != nil {
			slog.Warn("failed to cleanup container on start request error", "user", sbx.UserID, "error", dErr)
		}
		return fmt.Errorf("failed to build container start request: %w", err)
	}

	startResp, err := d.client.Do(startReq)
	if err != nil {
		if dErr := d.Destroy(ctx, sbx); dErr != nil {
			slog.Warn("failed to cleanup container on start error", "user", sbx.UserID, "error", dErr)
		}
		return fmt.Errorf("failed to start container: %w", err)
	}
	defer func() { _ = startResp.Body.Close() }()

	if startResp.StatusCode != http.StatusNoContent && startResp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(startResp.Body)
		if dErr := d.Destroy(ctx, sbx); dErr != nil {
			slog.Warn("failed to cleanup container on unexpected status", "user", sbx.UserID, "error", dErr)
		}
		return fmt.Errorf("docker container start returned status %d: %s", startResp.StatusCode, string(respBody))
	}

	// Verify that the container stayed running after start (e.g. entrypoint didn't exit immediately)
	const maxPollAttempts = 5
	const pollInterval = 50 * time.Millisecond

	var inspectResult struct {
		State struct {
			Status   string `json:"Status"`
			Running  bool   `json:"Running"`
			ExitCode int    `json:"ExitCode"`
			Error    string `json:"Error"`
		} `json:"State"`
	}

	for attempt := 0; attempt < maxPollAttempts; attempt++ {
		if attempt > 0 {
			time.Sleep(pollInterval)
		}

		inspectCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
		inspectURL := fmt.Sprintf("http://localhost/containers/%s/json", sbx.GetInternalID())
		inspectReq, err := http.NewRequestWithContext(inspectCtx, http.MethodGet, inspectURL, nil)
		if err != nil {
			cancel()
			if dErr := d.Destroy(ctx, sbx); dErr != nil {
				slog.Warn("failed to cleanup container on inspect request error", "user", sbx.UserID, "error", dErr)
			}
			return fmt.Errorf("failed to build container inspect request: %w", err)
		}

		inspectResp, err := d.client.Do(inspectReq)
		if err != nil {
			cancel()
			if dErr := d.Destroy(ctx, sbx); dErr != nil {
				slog.Warn("failed to cleanup container on inspect error", "user", sbx.UserID, "error", dErr)
			}
			return fmt.Errorf("failed to inspect container after start: %w", err)
		}

		if inspectResp.StatusCode != http.StatusOK {
			_ = inspectResp.Body.Close()
			cancel()
			if dErr := d.Destroy(ctx, sbx); dErr != nil {
				slog.Warn("failed to cleanup container on inspect status error", "user", sbx.UserID, "error", dErr)
			}
			return fmt.Errorf("docker container inspect returned status %d", inspectResp.StatusCode)
		}

		decodeErr := json.NewDecoder(inspectResp.Body).Decode(&inspectResult)
		_ = inspectResp.Body.Close()
		cancel()
		if decodeErr != nil {
			if dErr := d.Destroy(ctx, sbx); dErr != nil {
				slog.Warn("failed to cleanup container on inspect decode error", "user", sbx.UserID, "error", dErr)
			}
			return fmt.Errorf("failed to decode container inspect response: %w", decodeErr)
		}

		if inspectResult.State.Running {
			break
		}

		// If container has definitively crashed/exited with non-zero exit code, stop polling immediately
		if inspectResult.State.ExitCode != 0 || inspectResult.State.Status == "exited" || inspectResult.State.Status == "dead" {
			break
		}
	}

	if !inspectResult.State.Running {
		logMsg := d.fetchContainerLogs(ctx, sbx.GetInternalID())
		if dErr := d.Destroy(ctx, sbx); dErr != nil {
			slog.Warn("failed to cleanup exited container", "user", sbx.UserID, "error", dErr)
		}
		if logMsg != "" {
			return fmt.Errorf("container exited immediately (exit code %d): %s", inspectResult.State.ExitCode, logMsg)
		}
		if inspectResult.State.Error != "" {
			return fmt.Errorf("container exited immediately (exit code %d): %s", inspectResult.State.ExitCode, inspectResult.State.Error)
		}
		return fmt.Errorf("container exited immediately (exit code %d)", inspectResult.State.ExitCode)
	}

	return nil
}

// Exec executes a command inside the running sandbox container.
func (d *Driver) Exec(ctx context.Context, sbx *sandbox.UserSandbox, cmd []string, timeout time.Duration) (*sandbox.ExecResult, error) {
	internalID := sbx.GetInternalID()
	if internalID == "" {
		return nil, errors.New("container has not been created or is not running")
	}

	execCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	h := sha256.Sum256([]byte(fmt.Sprintf("%s-%d", sbx.UserID, time.Now().UnixNano())))
	execToken := hex.EncodeToString(h[:8])

	homeDir := sandbox.DefaultWorkspaceMountPath
	if sbx.WorkspaceExternal {
		homeDir = "/tmp/bob-cache/home"
	}

	var env []string
	env = append(env,
		"HOME="+homeDir,
		"PWD="+sandbox.DefaultWorkspaceMountPath,
		"BOB_EXEC_TOKEN="+execToken,
	)
	if sbx.Network.Mode == sandbox.NetworkRestricted {
		d.mu.Lock()
		proxy := d.proxies[sbx.UserID]
		d.mu.Unlock()
		if proxy != nil {
			proxyAddr := fmt.Sprintf("http://127.0.0.1:%d", d.forwarderPort)
			env = append(env,
				"http_proxy="+proxyAddr,
				"https_proxy="+proxyAddr,
				"HTTP_PROXY="+proxyAddr,
				"HTTPS_PROXY="+proxyAddr,
				"all_proxy="+proxyAddr,
				"ALL_PROXY="+proxyAddr,
				"no_proxy=localhost,127.0.0.1",
				"NO_PROXY=localhost,127.0.0.1",
			)
		}
	}

	// 1. Create exec instance
	execCreatePayload := map[string]interface{}{
		"AttachStdout": true,
		"AttachStderr": true,
		"Cmd":          cmd,
		"Env":          env,
		"WorkingDir":   sandbox.DefaultWorkspaceMountPath,
	}
	bodyJSON, _ := json.Marshal(execCreatePayload)

	createURL := fmt.Sprintf("http://localhost/containers/%s/exec", internalID)
	req, err := http.NewRequestWithContext(execCtx, http.MethodPost, createURL, bytes.NewReader(bodyJSON))
	if err != nil {
		return nil, fmt.Errorf("failed to build exec create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := d.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to create exec instance: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusCreated {
		b, _ := io.ReadAll(resp.Body)
		if resp.StatusCode == http.StatusConflict || strings.Contains(string(b), "is not running") {
			return nil, fmt.Errorf("%w: exec create returned %d: %s", sandbox.ErrContainerNotRunning, resp.StatusCode, string(b))
		}
		return nil, fmt.Errorf("exec create returned %d: %s", resp.StatusCode, string(b))
	}

	var execCreateResult struct {
		ID string `json:"Id"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&execCreateResult); err != nil {
		return nil, fmt.Errorf("failed to decode exec create response: %w", err)
	}
	execID := execCreateResult.ID

	// 2. Start exec instance and stream multiplexed stdout/stderr
	execStartPayload := map[string]interface{}{
		"Detach": false,
		"Tty":    false,
	}
	startBody, _ := json.Marshal(execStartPayload)

	startURL := fmt.Sprintf("http://localhost/exec/%s/start", execID)
	startReq, err := http.NewRequestWithContext(execCtx, http.MethodPost, startURL, bytes.NewReader(startBody))
	if err != nil {
		return nil, fmt.Errorf("failed to build exec start request: %w", err)
	}
	startReq.Header.Set("Content-Type", "application/json")

	startTime := time.Now()
	startResp, err := d.client.Do(startReq)
	if err != nil {
		if execCtx.Err() != nil {
			d.killExecProcess(internalID, execToken)
			return &sandbox.ExecResult{
				ExitCode: -1,
				Stdout:   "",
				Stderr:   "command timed out",
				Duration: time.Since(startTime),
			}, nil
		}
		return nil, fmt.Errorf("failed to start exec: %w", err)
	}
	defer func() { _ = startResp.Body.Close() }()

	stdout := sandbox.NewBoundedBuffer(sandbox.DefaultMaxOutputBytes)
	stderr := sandbox.NewBoundedBuffer(sandbox.DefaultMaxOutputBytes)
	err = demuxDockerStream(startResp.Body, stdout, stderr)
	duration := time.Since(startTime)
	if execCtx.Err() != nil {
		d.killExecProcess(internalID, execToken)
		errStr := stderr.String()
		if errStr != "" {
			errStr += "\ncommand timed out"
		} else {
			errStr = "command timed out"
		}
		return &sandbox.ExecResult{
			ExitCode: -1,
			Stdout:   stdout.String(),
			Stderr:   errStr,
			Duration: duration,
		}, nil
	}
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("error reading exec stream: %w", err)
	}

	// 3. Inspect exec instance to retrieve exit code
	inspectURL := fmt.Sprintf("http://localhost/exec/%s/json", execID)
	inspectReq, err := http.NewRequestWithContext(ctx, http.MethodGet, inspectURL, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to build exec inspect request: %w", err)
	}

	inspectResp, err := d.client.Do(inspectReq)
	if err != nil {
		return nil, fmt.Errorf("failed to inspect exec: %w", err)
	}
	defer func() { _ = inspectResp.Body.Close() }()

	var inspectResult struct {
		ExitCode int  `json:"ExitCode"`
		Running  bool `json:"Running"`
	}
	if err := json.NewDecoder(inspectResp.Body).Decode(&inspectResult); err != nil {
		return nil, fmt.Errorf("failed to decode exec inspect response: %w", err)
	}

	return &sandbox.ExecResult{
		ExitCode: inspectResult.ExitCode,
		Stdout:   stdout.String(),
		Stderr:   stderr.String(),
		Duration: duration,
	}, nil
}

// Destroy terminates and removes the Docker container and stops any filtering proxy.
func (d *Driver) Destroy(ctx context.Context, sbx *sandbox.UserSandbox) error {
	d.mu.Lock()
	if proxy, ok := d.proxies[sbx.UserID]; ok {
		if err := proxy.Close(); err != nil {
			slog.Warn("failed to close filtering proxy on destroy", "user", sbx.UserID, "error", err)
		}
		delete(d.proxies, sbx.UserID)
	}
	d.mu.Unlock()
	if d.dataDir != "" {
		_ = os.RemoveAll(d.getProxyDirForSandbox(sbx))
	}

	internalID := sbx.GetInternalID()
	if internalID == "" {
		return nil
	}

	deleteURL := fmt.Sprintf("http://localhost/containers/%s?v=1&force=true", internalID)
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, deleteURL, nil)
	if err != nil {
		return fmt.Errorf("failed to build container delete request: %w", err)
	}

	resp, err := d.client.Do(req)
	if err != nil {
		return fmt.Errorf("failed to delete container %s: %w", internalID, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusNoContent && resp.StatusCode != http.StatusNotFound {
		return fmt.Errorf("failed to delete container %s: returned status %d", internalID, resp.StatusCode)
	}

	sbx.SetInternalID("")
	return nil
}

// demuxDockerStream demultiplexes Docker's 8-byte framed stdout/stderr stream.
// Frame Header:
// byte 0: stream type (1 = stdout, 2 = stderr)
// bytes 1-3: unused
// bytes 4-7: big-endian uint32 payload length
func demuxDockerStream(r io.Reader, stdout, stderr io.Writer) error {
	header := make([]byte, 8)
	for {
		_, err := io.ReadFull(r, header)
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				return nil
			}
			return err
		}

		streamType := header[0]
		frameLen := binary.BigEndian.Uint32(header[4:8])

		var dest io.Writer
		switch streamType {
		case 1:
			dest = stdout
		case 2:
			dest = stderr
		default:
			dest = io.Discard
		}

		_, err = io.CopyN(dest, r, int64(frameLen))
		if err != nil {
			return err
		}
	}
}

func (d *Driver) killExecProcess(internalID, execToken string) {
	if internalID == "" {
		return
	}

	// 1. Attempt targeted kill of the specific exec process group via BOB_EXEC_TOKEN.
	// This preserves PID 1 (e.g. forwarder daemon) and any concurrent exec instances.
	if execToken != "" {
		killCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		killCmd := fmt.Sprintf(`for e in /proc/[0-9]*/environ; do if grep -q "BOB_EXEC_TOKEN=%s" "$e" 2>/dev/null; then p="${e%%%%/environ}"; p="${p#/proc/}"; kill -9 "-$p" 2>/dev/null || kill -9 "$p" 2>/dev/null; fi; done`, execToken)
		execPayload, err := json.Marshal(map[string]interface{}{
			"AttachStdout": false,
			"AttachStderr": false,
			"Cmd":          []string{"sh", "-c", killCmd},
		})
		if err == nil {
			createURL := fmt.Sprintf("http://localhost/containers/%s/exec", internalID)
			req, err := http.NewRequestWithContext(killCtx, http.MethodPost, createURL, bytes.NewReader(execPayload))
			if err == nil {
				req.Header.Set("Content-Type", "application/json")
				resp, err := d.client.Do(req)
				if err == nil {
					defer func() { _ = resp.Body.Close() }()
					var createResult struct {
						ID string `json:"Id"`
					}
					if err := json.NewDecoder(resp.Body).Decode(&createResult); err == nil && createResult.ID != "" {
						startURL := fmt.Sprintf("http://localhost/exec/%s/start", createResult.ID)
						startPayload, _ := json.Marshal(map[string]interface{}{"Detach": true})
						sReq, err := http.NewRequestWithContext(killCtx, http.MethodPost, startURL, bytes.NewReader(startPayload))
						if err == nil {
							sReq.Header.Set("Content-Type", "application/json")
							if sResp, err := d.client.Do(sReq); err == nil {
								_ = sResp.Body.Close()
								return
							}
						}
					}
				}
			}
		}
	}

	// 2. Fallback: Restart the container if targeted kill failed or was not possible.
	slog.Warn("targeted exec kill failed; restarting container", "container", internalID)
	restartCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	restartURL := fmt.Sprintf("http://localhost/containers/%s/restart?t=0", internalID)
	req, err := http.NewRequestWithContext(restartCtx, http.MethodPost, restartURL, nil)
	if err != nil {
		slog.Error("failed to create container restart request on exec timeout", "container", internalID, "error", err)
		return
	}

	resp, err := d.client.Do(req)
	if err != nil {
		slog.Error("failed to restart container on exec timeout", "container", internalID, "error", err)
		return
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusNoContent && resp.StatusCode != http.StatusOK {
		slog.Warn("unexpected status restarting container on exec timeout", "container", internalID, "status", resp.StatusCode)
	}
}

// pullImage streams and downloads a docker image from registry using Docker Engine API.
func (d *Driver) pullImage(ctx context.Context, image string) error {
	slog.Info("pulling missing docker image for sandbox", "image", image)

	pullCtx := ctx
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		pullCtx, cancel = context.WithTimeout(ctx, 5*time.Minute)
		defer cancel()
	}

	pullURL := fmt.Sprintf("http://localhost/images/create?fromImage=%s", url.QueryEscape(image))
	req, err := http.NewRequestWithContext(pullCtx, http.MethodPost, pullURL, nil)
	if err != nil {
		return fmt.Errorf("failed to build image pull request: %w", err)
	}
	authHeader, err := registryAuthHeader(pullCtx, d.registryAuth, d.metadataTokenURL, image)
	if err != nil {
		return err
	}
	if authHeader != "" {
		req.Header.Set("X-Registry-Auth", authHeader)
	}

	resp, err := d.client.Do(req)
	if err != nil {
		return fmt.Errorf("failed to connect to docker daemon for image pull: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("docker image pull returned status %d: %s", resp.StatusCode, string(respBody))
	}

	// Drain streaming progress messages and verify no error occurred mid-pull
	dec := json.NewDecoder(resp.Body)
	for {
		var msg struct {
			Status      string `json:"status"`
			Error       string `json:"error"`
			ErrorDetail struct {
				Message string `json:"message"`
			} `json:"errorDetail"`
		}
		if err := dec.Decode(&msg); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return fmt.Errorf("error reading image pull stream: %w", err)
		}
		if msg.Error != "" {
			return fmt.Errorf("docker image pull failed: %s", msg.Error)
		}
	}

	slog.Info("successfully pulled docker image for sandbox", "image", image)
	return nil
}

func (d *Driver) getProxyDir(userID string) string {
	h := sha256.Sum256([]byte(userID))
	hashStr := hex.EncodeToString(h[:2])

	absData := d.dataDir
	if abs, err := filepath.Abs(d.dataDir); err == nil {
		absData = abs
	}

	candidate := filepath.Join(absData, "proxies", userID)
	if !strings.Contains(userID, "/") && !strings.Contains(userID, "\\") && len(filepath.Join(candidate, "proxy.sock")) < 104 {
		return candidate
	}
	shortPath := filepath.Join(absData, "p", hashStr)
	if len(filepath.Join(shortPath, "proxy.sock")) < 108 {
		return shortPath
	}
	if d.hostDataDir == "" {
		return filepath.Join(os.TempDir(), "b-p", hashStr)
	}
	return shortPath
}

func (d *Driver) getProxyDirForSandbox(sbx *sandbox.UserSandbox) string {
	if sbx.ProxyDir != "" {
		return sbx.ProxyDir
	}
	if sbx.ID != "" {
		absData := d.dataDir
		if abs, err := filepath.Abs(d.dataDir); err == nil {
			absData = abs
		}
		candidate := filepath.Join(absData, "proxies", sbx.ID)
		if len(filepath.Join(candidate, "proxy.sock")) < 104 {
			sbx.ProxyDir = candidate
			return candidate
		}
		shortCandidate := filepath.Join(absData, "p", sbx.ID)
		if len(filepath.Join(shortCandidate, "proxy.sock")) < 104 {
			sbx.ProxyDir = shortCandidate
			return shortCandidate
		}
	}
	dir := d.getProxyDir(sbx.UserID)
	sbx.ProxyDir = dir
	return dir
}

// detectHostDataDir inspects the container Bob is running in (by hostname) to find
// the host path mounted to dataDir, if running inside a container.
func (d *Driver) detectHostDataDir(ctx context.Context) string {
	if d.dataDir == "" {
		return ""
	}
	hostname, err := os.Hostname()
	if err != nil || hostname == "" {
		return ""
	}

	inspectCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()

	inspectURL := fmt.Sprintf("http://localhost/containers/%s/json", hostname)
	req, err := http.NewRequestWithContext(inspectCtx, http.MethodGet, inspectURL, nil)
	if err != nil {
		return ""
	}

	resp, err := d.client.Do(req)
	if err != nil {
		slog.Debug("failed to inspect self container for host data dir", "hostname", hostname, "error", err)
		return ""
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		slog.Debug("self container inspect returned non-200", "hostname", hostname, "status", resp.StatusCode)
		return ""
	}

	var inspectResult struct {
		Mounts []struct {
			Type        string `json:"Type"`
			Source      string `json:"Source"`
			Destination string `json:"Destination"`
		} `json:"Mounts"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&inspectResult); err != nil {
		return ""
	}

	absDataDir, err := filepath.Abs(d.dataDir)
	if err != nil {
		absDataDir = filepath.Clean(d.dataDir)
	}

	var bestHostPath string
	var bestMatchLen int

	for _, m := range inspectResult.Mounts {
		cleanDest := filepath.Clean(m.Destination)
		if cleanDest == absDataDir {
			bestHostPath = m.Source
			break
		}
		prefix := cleanDest + string(filepath.Separator)
		if strings.HasPrefix(absDataDir, prefix) {
			if len(cleanDest) > bestMatchLen {
				rel, err := filepath.Rel(cleanDest, absDataDir)
				if err == nil {
					bestHostPath = filepath.Join(m.Source, rel)
					bestMatchLen = len(cleanDest)
				}
			}
		}
	}

	if bestHostPath != "" {
		slog.Info("auto-detected sandbox host data directory from container inspect",
			"container", hostname,
			"dataDir", d.dataDir,
			"hostDataDir", bestHostPath,
		)
	}
	return bestHostPath
}

func (d *Driver) fetchContainerLogs(ctx context.Context, internalID string) string {
	logCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()

	logsURL := fmt.Sprintf("http://localhost/containers/%s/logs?stdout=true&stderr=true&tail=50", internalID)
	req, err := http.NewRequestWithContext(logCtx, http.MethodGet, logsURL, nil)
	if err != nil {
		return ""
	}

	resp, err := d.client.Do(req)
	if err != nil {
		return ""
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return ""
	}

	var stdout, stderr bytes.Buffer
	_ = demuxDockerStream(resp.Body, &stdout, &stderr)
	combined := strings.TrimSpace(stderr.String() + "\n" + stdout.String())
	if len(combined) > 2048 {
		combined = combined[:2048] + "\n[truncated]"
	}
	return strings.TrimSpace(combined)
}
