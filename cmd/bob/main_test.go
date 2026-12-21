package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"bob/internal/bootstrap"
	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/sandbox"
	"bob/internal/sleep"
	"bob/internal/trajectory"
)

func writeValidConfigFile(t *testing.T, llmURL string) string {
	t.Helper()
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")

	content := `llm:
  api_key: "test-key"
  base_url: "` + llmURL + `"
  model: "test-model"
  embedding_model: "none"

data_dir: "` + filepath.Join(dir, "data") + `"

cli:
  max_iterations: 10

sandbox:
  default_driver: "bwrap"
  allowed_images:
    - "python:3.12-slim"
  allowed_network_modes:
    - "none"
    - "restricted"
    - "full"
`
	err := os.WriteFile(cfgPath, []byte(content), 0600)
	require.NoError(t, err)
	return cfgPath
}

func TestRun_Help(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-h"}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code)
}

func TestRun_UnexpectedPositionalArg(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "extra_arg"}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "unexpected argument \"extra_arg\"")
}

func TestRun_MissingPrompt_InteractiveNotImplemented(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "interactive mode is not implemented yet")
}

func TestRun_EmptyPrompt(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "   "}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "prompt cannot be empty")
}

func TestRun_InitConfig(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")

	var stdout, stderr bytes.Buffer
	code := run([]string{"--init-config", "--config", cfgPath}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Contains(t, stdout.String(), "Initialized configuration template")

	info, err := os.Stat(cfgPath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0600), info.Mode().Perm())

	// Running again should fail without overwriting
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--init-config", "--config", cfgPath}, nil, &stdout, &stderr)
	assert.Equal(t, 1, code)
	assert.Contains(t, stderr.String(), "refusing to overwrite existing config file")
}

func TestRun_FlagMatrixValidation(t *testing.T) {
	tests := []struct {
		name        string
		args        []string
		expectedErr string
	}{
		{
			name:        "sandbox without mount",
			args:        []string{"-p", "hi", "--sandbox", "bwrap"},
			expectedErr: "--sandbox requires --mount",
		},
		{
			name:        "net without mount",
			args:        []string{"-p", "hi", "--net", "none"},
			expectedErr: "--net requires --mount",
		},
		{
			name:        "image without mount",
			args:        []string{"-p", "hi", "--image", "python:3.12-slim"},
			expectedErr: "--image requires --mount",
		},
		{
			name:        "allow-domain without net restricted",
			args:        []string{"-p", "hi", "--mount", ".", "--allow-domain", "example.com"},
			expectedErr: "--allow-domain requires --net restricted",
		},
		{
			name:        "allow-domain with net full",
			args:        []string{"-p", "hi", "--mount", ".", "--net", "full", "--allow-domain", "example.com"},
			expectedErr: "--allow-domain requires --net restricted",
		},
		{
			name:        "invalid sandbox driver",
			args:        []string{"-p", "hi", "--mount", ".", "--sandbox", "invalid"},
			expectedErr: "invalid sandbox driver \"invalid\"",
		},
		{
			name:        "invalid net mode",
			args:        []string{"-p", "hi", "--mount", ".", "--net", "invalid"},
			expectedErr: "invalid network mode \"invalid\"",
		},
		{
			name:        "max-iterations <= 0",
			args:        []string{"-p", "hi", "--max-iterations", "0"},
			expectedErr: "--max-iterations must be greater than 0",
		},
		{
			name:        "timeout <= 0",
			args:        []string{"-p", "hi", "--timeout", "0s"},
			expectedErr: "--timeout must be greater than 0",
		},
		{
			name:        "negative timeout",
			args:        []string{"-p", "hi", "--timeout", "-1m"},
			expectedErr: "--timeout must be greater than 0",
		},
		{
			name:        "empty model",
			args:        []string{"-p", "hi", "--model", ""},
			expectedErr: "--model cannot be empty",
		},
		{
			name:        "empty mount",
			args:        []string{"-p", "hi", "--mount", ""},
			expectedErr: "--mount path cannot be empty",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(tc.args, nil, &stdout, &stderr)
			assert.Equal(t, 2, code)
			assert.Contains(t, stderr.String(), tc.expectedErr)
		})
	}
}

func TestRun_ConfigMissing(t *testing.T) {
	nonExistent := filepath.Join(t.TempDir(), "missing.yaml")
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hi", "--config", nonExistent}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "configuration file not found")
}

func TestRun_SuccessPath_Plain(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "One-shot answer here.",
					},
					FinishReason: "stop",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)

	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "Hello Bob", "--config", cfgPath}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Equal(t, "One-shot answer here.\n", stdout.String())
}

func TestRun_PipedStdin_DashPrompt(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req openai.ChatCompletionRequest
		_ = json.NewDecoder(r.Body).Decode(&req)

		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Processed stdin instruction.",
					},
					FinishReason: "stop",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)

	stdin := strings.NewReader("Instruction via stdin pipe")
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "-", "--config", cfgPath}, stdin, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Equal(t, "Processed stdin instruction.\n", stdout.String())
}

func TestRun_PipedStdin_AppendedBlock(t *testing.T) {
	var userMsg string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req openai.ChatCompletionRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		for _, m := range req.Messages {
			if m.Role == openai.ChatMessageRoleUser {
				userMsg = m.Content
			}
		}

		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Diff processed.",
					},
					FinishReason: "stop",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)

	stdin := strings.NewReader("diff content here")
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "Review this diff", "--config", cfgPath}, stdin, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Equal(t, "Diff processed.\n", stdout.String())
	assert.Contains(t, userMsg, "Review this diff")
	assert.Contains(t, userMsg, "diff content here")
}

func TestRun_WithMount_AndQuietFlag(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Mounted workspace response.",
					},
					FinishReason: "stop",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	mountDir := t.TempDir()

	// Mock sandbox driver to avoid requiring bwrap on host during tests
	mockDriver := &mockDriverTest{available: true}
	factory := func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error) {
		rt, err := bootstrap.New(cfg, opts)
		if err != nil {
			return nil, err
		}
		sbxCfg := cfg.SandboxConfig()
		sbxCfg.Enabled = true
		sbxCfg.Drivers = []string{"bwrap"}
		rt.SandboxManager = sandbox.NewManager(sbxCfg, []sandbox.Driver{mockDriver})
		return rt, nil
	}

	var stdout, stderr bytes.Buffer
	code := runWithFactory([]string{
		"-p", "List files",
		"--mount", mountDir + ":ro",
		"-q",
		"--config", cfgPath,
	}, nil, &stdout, &stderr, factory)

	assert.Equal(t, 0, code)
	assert.Equal(t, "Mounted workspace response.\n", stdout.String())
	assert.Empty(t, stderr.String())
}

func TestRun_TimeoutExpired(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Too late.",
					},
					FinishReason: "stop",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)

	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "--config", cfgPath, "--timeout", "30ms"}, nil, &stdout, &stderr)
	assert.Equal(t, 1, code)
	assert.Contains(t, stderr.String(), "Error: execution timed out after 30ms (--timeout)")
}

func TestRun_MaxIterationsFlagAndConfig(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Index: 0,
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "Done.",
					},
					FinishReason: "stop",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)

	var recordedMaxIter int
	factory := func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error) {
		recordedMaxIter = cfg.CLIMaxIterations
		return bootstrap.New(cfg, opts)
	}

	var stdout, stderr bytes.Buffer
	// Without --max-iterations, uses value from config (10 in writeValidConfigFile)
	code := runWithFactory([]string{"-p", "hello", "--config", cfgPath}, nil, &stdout, &stderr, factory)
	assert.Equal(t, 0, code)
	assert.Equal(t, 10, recordedMaxIter)

	// With --max-iterations, overrides value from config
	stdout.Reset()
	stderr.Reset()
	code = runWithFactory([]string{"-p", "hello", "--config", cfgPath, "--max-iterations", "42"}, nil, &stdout, &stderr, factory)
	assert.Equal(t, 0, code)
	assert.Equal(t, 42, recordedMaxIter)
}

func TestRun_TimeoutExtendsSandboxLifetime(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": "done"}},
			},
		})
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)

	var recordedMaxLifetime time.Duration
	factory := func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error) {
		recordedMaxLifetime = cfg.SandboxMaxLifetime
		return bootstrap.New(cfg, opts)
	}

	var stdout, stderr bytes.Buffer
	// Without --timeout, defaults to 1h which extends the 30m default to 1h
	code := runWithFactory([]string{"-p", "hello", "--config", cfgPath}, nil, &stdout, &stderr, factory)
	assert.Equal(t, 0, code)
	assert.Equal(t, 1*time.Hour, recordedMaxLifetime)

	// With explicit --timeout 2h, extends to 2h
	stdout.Reset()
	stderr.Reset()
	code = runWithFactory([]string{"-p", "hello", "--config", cfgPath, "--timeout", "2h"}, nil, &stdout, &stderr, factory)
	assert.Equal(t, 0, code)
	assert.Equal(t, 2*time.Hour, recordedMaxLifetime)
}

type mockDriverTest struct {
	available bool
}

func (m *mockDriverTest) Type() sandbox.DriverType {
	return sandbox.DriverBwrap
}

func (m *mockDriverTest) Available(ctx context.Context) bool {
	return m.available
}

func (m *mockDriverTest) Create(ctx context.Context, sbx *sandbox.UserSandbox, workspace string) error {
	return nil
}

func (m *mockDriverTest) Exec(ctx context.Context, sbx *sandbox.UserSandbox, cmd []string, timeout time.Duration) (*sandbox.ExecResult, error) {
	return &sandbox.ExecResult{ExitCode: 0, Duration: 10 * time.Millisecond}, nil
}

func (m *mockDriverTest) Destroy(ctx context.Context, sbx *sandbox.UserSandbox) error {
	return nil
}

func TestRun_LLMTimeoutMessage(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
	}))
	defer server.Close()

	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	content := `llm:
  api_key: "test-key"
  base_url: "` + server.URL + `"
  model: "test-model"
  request_timeout: "50ms"
  embedding_model: "none"
`
	require.NoError(t, os.WriteFile(cfgPath, []byte(content), 0600))

	var stdout, stderr bytes.Buffer
	// CLI overall timeout is default (1h), but LLM request_timeout is 50ms
	code := run([]string{"-p", "hello", "--config", cfgPath}, nil, &stdout, &stderr)
	assert.Equal(t, 1, code)
	assert.Contains(t, stderr.String(), "Error: LLM API timeout (50ms): request exceeded deadline")
}

type mockDriverWithExtraPaths struct {
	available bool
	onExec    func(sbx *sandbox.UserSandbox)
}

func (m *mockDriverWithExtraPaths) Type() sandbox.DriverType {
	return sandbox.DriverBwrap
}

func (m *mockDriverWithExtraPaths) Available(ctx context.Context) bool {
	return m.available
}

func (m *mockDriverWithExtraPaths) Create(ctx context.Context, sbx *sandbox.UserSandbox, workspace string) error {
	if m.onExec != nil {
		m.onExec(sbx)
	}
	return nil
}

func (m *mockDriverWithExtraPaths) Exec(ctx context.Context, sbx *sandbox.UserSandbox, cmd []string, timeout time.Duration) (*sandbox.ExecResult, error) {
	if m.onExec != nil {
		m.onExec(sbx)
	}
	return &sandbox.ExecResult{ExitCode: 0, Duration: 10 * time.Millisecond}, nil
}

func (m *mockDriverWithExtraPaths) Destroy(ctx context.Context, sbx *sandbox.UserSandbox) error {
	return nil
}

func TestRun_ExtraPathFlag(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := openai.ChatCompletionResponse{
			ID: "chatcmpl-test",
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    "assistant",
						Content: "Done",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	workDir := t.TempDir()

	var recordedExtraPaths []string
	factory := func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error) {
		rt, err := bootstrap.New(cfg, opts)
		if err != nil {
			return nil, err
		}
		mockDrv := &mockDriverWithExtraPaths{
			available: true,
			onExec: func(sbx *sandbox.UserSandbox) {
				recordedExtraPaths = sbx.ExtraPaths
			},
		}
		sbxCfg := cfg.SandboxConfig()
		sbxCfg.Enabled = true
		sbxCfg.Drivers = []string{"bwrap"}
		rt.SandboxManager = sandbox.NewManager(sbxCfg, []sandbox.Driver{mockDrv})
		return rt, nil
	}

	extraToolDir1 := filepath.Join(t.TempDir(), "bin1")
	extraToolDir2 := filepath.Join(t.TempDir(), "bin2")
	require.NoError(t, os.MkdirAll(extraToolDir1, 0o755))
	require.NoError(t, os.MkdirAll(extraToolDir2, 0o755))

	var stdout, stderr bytes.Buffer
	code := runWithFactory([]string{
		"-p", "hello",
		"--config", cfgPath,
		"--mount", workDir,
		"--extra-path", extraToolDir1 + "," + extraToolDir2,
	}, nil, &stdout, &stderr, factory)
	assert.Equal(t, 0, code)
	assert.Equal(t, []string{extraToolDir1, extraToolDir2}, recordedExtraPaths)
}

func TestRun_ExtraPathWithoutMount_Error(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "--config", cfgPath, "--extra-path", "/some/dir"}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "Error: --extra-path requires --mount")
}

func TestRun_ExtraPath_EmptyFlag(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	workDir := t.TempDir()

	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "--config", cfgPath, "--mount", workDir, "--extra-path", ""}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "flag value cannot be empty")
}

func TestRun_ExtraPath_EmptyElement(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	workDir := t.TempDir()
	validDir := t.TempDir()

	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "--config", cfgPath, "--mount", workDir, "--extra-path", validDir + ","}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "flag value contains empty element")
}

func TestRun_ExtraPath_ProtectedDir_Error(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	workDir := t.TempDir()
	cfgDir := filepath.Dir(cfgPath)

	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "--config", cfgPath, "--mount", workDir, "--extra-path", cfgDir}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "Error: invalid extra path")
	assert.Contains(t, stderr.String(), "protected")

	// Also test subdirectory under config dir
	sub := filepath.Join(cfgDir, "subdir")
	require.NoError(t, os.MkdirAll(sub, 0o755))
	stderr.Reset()
	code = run([]string{"-p", "hello", "--config", cfgPath, "--mount", workDir, "--extra-path", sub}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "Error: invalid extra path")
	assert.Contains(t, stderr.String(), "protected")
}

func TestRun_AutoToolchainsWithoutMount_Error(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	cfgPath := writeValidConfigFile(t, server.URL)
	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "hello", "--config", cfgPath, "--auto-toolchains"}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "Error: --auto-toolchains requires --mount")
}

func TestRun_AutoToolchainsFlag(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := openai.ChatCompletionResponse{
			ID:    "chatcmpl-test",
			Model: "test-model",
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    "assistant",
						Content: "Done",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	home := t.TempDir()
	t.Setenv("HOME", home)

	// Create fake mise install for Go
	miseGoDir := filepath.Join(home, ".local", "share", "mise", "installs", "go", "1.27.1")
	require.NoError(t, os.MkdirAll(filepath.Join(miseGoDir, "bin"), 0o755))
	require.NoError(t, os.MkdirAll(filepath.Join(miseGoDir, "src"), 0o755))

	cfgPath := writeValidConfigFile(t, server.URL)
	workDir := t.TempDir()

	var recordedExtraPaths []string
	factory := func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error) {
		rt, err := bootstrap.New(cfg, opts)
		if err != nil {
			return nil, err
		}
		mockDrv := &mockDriverWithExtraPaths{
			available: true,
			onExec: func(sbx *sandbox.UserSandbox) {
				recordedExtraPaths = sbx.ExtraPaths
			},
		}
		sbxCfg := cfg.SandboxConfig()
		sbxCfg.Enabled = true
		sbxCfg.Drivers = []string{"bwrap"}
		rt.SandboxManager = sandbox.NewManager(sbxCfg, []sandbox.Driver{mockDrv})
		return rt, nil
	}

	var stdout, stderr bytes.Buffer
	code := runWithFactory([]string{
		"-p", "hello",
		"--config", cfgPath,
		"--mount", workDir,
		"--auto-toolchains",
	}, nil, &stdout, &stderr, factory)
	assert.Equal(t, 0, code)
	assert.Contains(t, recordedExtraPaths, miseGoDir)
}

func TestRun_PurgeCaches(t *testing.T) {
	tempCacheRoot := t.TempDir()
	sandbox.SetCacheRootOverride(tempCacheRoot)
	t.Cleanup(func() {
		sandbox.SetCacheRootOverride("")
	})

	// Pre-create two run caches (release leases to simulate completed/abandoned runs)
	_, err := sandbox.AcquireRunCacheDir("test-run-1", sandbox.RunCacheMetadata{RunID: "test-run-1", ChatID: "chat-1"})
	require.NoError(t, err)
	sandbox.ReleaseRunCache("test-run-1")
	_, err = sandbox.AcquireRunCacheDir("test-run-2", sandbox.RunCacheMetadata{RunID: "test-run-2", ChatID: "chat-2", IsDM: true})
	require.NoError(t, err)
	sandbox.ReleaseRunCache("test-run-2")

	var stdout, stderr bytes.Buffer
	code := run([]string{"--purge-caches"}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Contains(t, stdout.String(), "Purged 2 cache(s).")

	// Running again should report 0 caches purged
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--purge-caches"}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Contains(t, stdout.String(), "Purged 0 cache(s).")

	// Pre-create another cache and verify --purge-caches=false does not purge it
	_, err = sandbox.AcquireRunCacheDir("test-run-3", sandbox.RunCacheMetadata{RunID: "test-run-3", ChatID: "chat-3"})
	require.NoError(t, err)
	sandbox.ReleaseRunCache("test-run-3")

	stdout.Reset()
	stderr.Reset()
	// When --purge-caches=false without prompt, CLI errors with interactive mode not implemented
	code = run([]string{"--purge-caches=false"}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)

	// Verify test-run-3 cache still exists
	_, err = os.Stat(filepath.Join(tempCacheRoot, "test-run-3"))
	assert.NoError(t, err, "cache should still exist after --purge-caches=false")
}

type errCloserEmbedder struct {
	closeErr error
}

func (e *errCloserEmbedder) Embed(ctx context.Context, text string) ([]float32, error) {
	return make([]float32, 384), nil
}

func (e *errCloserEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	res := make([][]float32, len(texts))
	for i := range texts {
		res[i] = make([]float32, 384)
	}
	return res, nil
}

func (e *errCloserEmbedder) Dim() int {
	return 384
}

func (e *errCloserEmbedder) Close() error {
	return e.closeErr
}

func TestRun_RuntimeCloseError_Reported(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: "All good",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	cfgPath := writeValidConfigFile(t, ts.URL)

	factoryWithCloseErr := func(cfg *config.Config, opts bootstrap.Options) (*bootstrap.Runtime, error) {
		opts.Embedder = &errCloserEmbedder{closeErr: errors.New("simulated disk flush failure")}
		return bootstrap.New(cfg, opts)
	}

	var stdout, stderr bytes.Buffer
	code := runWithFactory([]string{"-p", "test prompt", "--config", cfgPath}, nil, &stdout, &stderr, factoryWithCloseErr)
	assert.Equal(t, 1, code)
	assert.Contains(t, stderr.String(), "Error closing runtime: error closing memory manager: simulated disk flush failure")
}

func TestRun_Stdin_Timeout(t *testing.T) {
	cfgPath := writeValidConfigFile(t, "http://localhost:9999")

	// Hanging pipe
	r, w := io.Pipe()
	defer func() { _ = w.Close() }()

	var stdout, stderr bytes.Buffer
	code := run([]string{"-p", "-", "--config", cfgPath, "--timeout", "50ms"}, r, &stdout, &stderr)
	assert.Equal(t, 1, code)
	assert.Contains(t, stderr.String(), "Error: timed out reading stdin")
}

func TestRun_SleepSkillMemory_Exclusions(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string
	}{
		{
			name: "dry-run without sleep",
			args: []string{"--dry-run"},
			want: "--dry-run can only be used with --sleep",
		},
		{
			name: "retry-failed without sleep",
			args: []string{"--retry-failed"},
			want: "--retry-failed can only be used with --sleep",
		},
		{
			name: "sleep and prompt mutually exclusive",
			args: []string{"--sleep", "-p", "hi"},
			want: "mutually exclusive",
		},
		{
			name: "skill and memory mutually exclusive",
			args: []string{"--skill", "--memory", "list"},
			want: "mutually exclusive",
		},
		{
			name: "sleep with mount rejected",
			args: []string{"--sleep", "--mount", "."},
			want: "cannot be combined",
		},
		{
			name: "skill with model rejected",
			args: []string{"--skill", "--model", "gpt-4o", "list"},
			want: "cannot be combined",
		},
		{
			name: "sleep unexpected positional arg rejected",
			args: []string{"--sleep", "extra"},
			want: `unexpected argument "extra"`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(tc.args, nil, &stdout, &stderr)
			assert.Equal(t, 2, code)
			assert.Contains(t, stderr.String(), tc.want)
		})
	}
}

func TestRun_SleepDryRun_KeylessZeroWrite(t *testing.T) {
	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	cfgPath := filepath.Join(dir, "config.yaml")
	content := `llm:
  api_key: ""
  base_url: "http://127.0.0.1:9999/v1"
  model: ""
  embedding_model: "none"
data_dir: "` + dataDir + `"
`
	require.NoError(t, os.WriteFile(cfgPath, []byte(content), 0o600))

	var stdout, stderr bytes.Buffer
	code := run([]string{"--sleep", "--dry-run", "--config", cfgPath}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code, stderr.String())

	var rep sleep.RunReport
	require.NoError(t, json.Unmarshal(stdout.Bytes(), &rep))
	assert.True(t, rep.DryRun)
	assert.Equal(t, "cli", rep.ChatID)

	// Strictly read-only dry-run must not materialize dm_cli.db on disk.
	_, err := os.Stat(filepath.Join(dataDir, "dm_cli.db"))
	assert.True(t, os.IsNotExist(err), "dry-run must not create dm_cli.db")
}

func TestRun_SleepSkillAndMemoryLifecycle_LocalCLI(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := `{
			"action": "create_skill",
			"rationale": "CLI trajectory showed repeated exit status 1 when running missing script.",
			"skill": {
				"name": "cli_verify_paths",
				"description": "Verify local file paths before running commands.",
				"triggers": ["no such file", "exit status 1"],
				"tags": ["cli", "files"],
				"instructions_markdown": "## Check Paths\nRun ls or stat before executing scripts."
			}
		}`
		resp := openai.ChatCompletionResponse{
			Choices: []openai.ChatCompletionChoice{
				{
					Message: openai.ChatCompletionMessage{
						Role:    openai.ChatMessageRoleAssistant,
						Content: payload,
					},
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer ts.Close()

	cfgPath := writeValidConfigFile(t, ts.URL)
	cfg, err := config.LoadFromFile(cfgPath)
	require.NoError(t, err)

	ctx := context.Background()
	memMgr := memory.NewManager(cfg, nil)
	cdb, err := memMgr.GetDB(ctx, "cli", true)
	require.NoError(t, err)
	tStore, err := trajectory.NewStore(cdb.SQL())
	require.NoError(t, err)
	require.NoError(t, tStore.InsertStaged(ctx, &trajectory.Trajectory{
		ID:            "traj_local_1",
		RunID:         "run_local_1",
		FrontendID:    "cli",
		SessionID:     "cli",
		ScopeID:       "cli",
		ActorID:       "local",
		ExecutionKind: "interactive",
		PrivacyLevel:  "private",
		Generation:    1,
		Reward:        -1.0,
		Breakdown:     trajectory.EvalBreakdown{FSMFailed: true, TotalToolCalls: 1, FailedToolCalls: 1},
		Steps:         []trajectory.Step{{Index: 0, Action: "bash", Observation: "exit status 1"}},
		CreatedAt:     time.Now().UTC(),
		CompletedAt:   time.Now().UTC(),
	}, 0))

	kStore := knowledge.NewStore(cdb.SQL())
	require.NoError(t, knowledge.EnsureKnowledgeSchema(ctx, cdb.SQL()))
	_, memVer1, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: "cli",
		UserID: "local",
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypePreference,
		Content:    "Always run go test -race before finishing.",
		Confidence: 0.95,
	})
	require.NoError(t, err)
	_, memVer2, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: "cli",
		UserID: "local",
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "Obsolete flag --foo removed.",
		Confidence: 0.80,
	})
	require.NoError(t, err)
	require.NoError(t, memMgr.Close())

	// 1. Run bob --sleep to stage a skill proposal from traj_local_1.
	var stdout, stderr bytes.Buffer
	code := run([]string{"--sleep", "--config", cfgPath}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())

	var sleepRep sleep.RunReport
	require.NoError(t, json.Unmarshal(stdout.Bytes(), &sleepRep))
	assert.Equal(t, 1, sleepRep.SkillsProposed)
	assert.Equal(t, 1, sleepRep.PendingProposalsAfter)

	// 2. bob --skill list pending shows proposed skill.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--skill", "--config", cfgPath, "list", "pending"}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "cli_verify_paths")

	// Extract pending version ID via knowledge store so we can test show & approve.
	memMgr2 := memory.NewManager(cfg, nil)
	cdb2, err := memMgr2.GetDB(ctx, "cli", true)
	require.NoError(t, err)
	ks2 := knowledge.NewStore(cdb2.SQL())
	pendingSkills, err := ks2.ListItems(ctx, "cli", knowledge.KindSkill, "pending")
	require.NoError(t, err)
	require.Len(t, pendingSkills, 1)
	skillVerID := pendingSkills[0].ID + "@1"
	require.NoError(t, memMgr2.Close())

	// 3. bob --skill show <verID> includes sleep provenance (trajectory + rationale).
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--skill", "--config", cfgPath, "show", skillVerID}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "traj_local_1@1")
	assert.Contains(t, stdout.String(), "repeated exit status 1")

	// 4. bob --skill approve <verID> activates it cleanly.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--skill", "--config", cfgPath, "approve", skillVerID}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "has been approved and activated")

	// 5. bob --memory list pending / approve / reject works locally.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--memory", "--config", cfgPath, "list", "pending"}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "Always run go test -race")

	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--memory", "--config", cfgPath, "approve", memVer1.ID}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "has been approved")

	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--memory", "--config", cfgPath, "reject", memVer2.ID}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "has been rejected")
}

func TestRun_SkillApprove_ResolvesConfiguredEmbedder(t *testing.T) {
	var embedCalls int
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/embeddings") {
			embedCalls++
			_ = json.NewEncoder(w).Encode(openai.EmbeddingResponse{
				Data: []openai.Embedding{{Embedding: []float32{0.1, 0.2, 0.3, 0.4}, Index: 0}},
			})
			return
		}
		http.Error(w, "unexpected endpoint", http.StatusNotFound)
	}))
	defer ts.Close()

	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	unkeyedCfg := filepath.Join(dir, "unkeyed.yaml")
	require.NoError(t, os.WriteFile(unkeyedCfg, []byte(`llm:
  api_key: ""
  base_url: "https://api.example.com/v1"
  model: "test-model"
  embedding_model: "text-embedding-3-small"
data_dir: "`+dataDir+`"
`), 0o600))

	// Unkeyed remote embedding_model must fail loudly before approving/indexing NULL vectors.
	var stdout, stderr bytes.Buffer
	code := run([]string{"--skill", "--config", unkeyedCfg, "approve", "skill_1@1"}, nil, &stdout, &stderr)
	assert.Equal(t, 2, code)
	assert.Contains(t, stderr.String(), "Error initializing embedder")

	// Keyed remote embedding_model calls configured embeddings endpoint when approving.
	keyedCfg := filepath.Join(dir, "keyed.yaml")
	require.NoError(t, os.WriteFile(keyedCfg, []byte(`llm:
  api_key: "test-key"
  base_url: "`+ts.URL+`"
  model: "test-model"
  embedding_model: "text-embedding-3-small"
data_dir: "`+dataDir+`"
`), 0o600))
	cfg, err := config.LoadFromFile(keyedCfg)
	require.NoError(t, err)

	ctx := context.Background()
	memMgr := memory.NewManager(cfg, nil)
	cdb, err := memMgr.GetDB(ctx, "cli", true)
	require.NoError(t, err)
	require.NoError(t, knowledge.EnsureKnowledgeSchema(ctx, cdb.SQL()))
	kStore := knowledge.NewStore(cdb.SQL())
	_, ver, err := kStore.ProposeSkill(ctx, &knowledge.KnowledgeItem{
		ChatID: "cli",
		UserID: "local",
	}, &knowledge.SkillVersion{
		Name:                 "embed_skill",
		Description:          "Embed check",
		InstructionsMarkdown: "Run checks.",
	})
	require.NoError(t, err)
	_, memVer, err := kStore.ProposeMemory(ctx, &knowledge.KnowledgeItem{
		ChatID: "cli",
		UserID: "local",
	}, &knowledge.MemoryVersion{
		Type:       knowledge.MemoryTypeFact,
		Content:    "Pending memory to reject without key",
		Confidence: 0.9,
	})
	require.NoError(t, err)
	require.NoError(t, memMgr.Close())

	// Non-embedding mutations (reject) succeed even without API credentials under remote embedding_model.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--memory", "--config", unkeyedCfg, "reject", memVer.ID}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Contains(t, stdout.String(), "has been rejected")

	// Keyed approval calls configured embeddings endpoint when approving.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--skill", "--config", keyedCfg, "approve", ver.ID}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.GreaterOrEqual(t, embedCalls, 1)
	assert.Contains(t, stdout.String(), "has been approved and activated")
}

func TestRun_CheckModels(t *testing.T) {
	t.Run("flag mutual exclusion and smoke requirement", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		assert.Equal(t, 2, run([]string{"--smoke"}, nil, &stdout, &stderr))
		assert.Contains(t, stderr.String(), "--smoke requires --check-models")

		for _, args := range [][]string{
			{"--check-models", "-p", "hi"},
			{"--check-models", "--sleep"},
			{"--check-models", "--skill", "list"},
			{"--check-models", "--memory", "list"},
			{"--check-models", "--init-config"},
			{"--check-models", "--purge-caches"},
			{"--check-models", "--model", "foo"},
			{"--check-models", "--mount", ".:ro"},
		} {
			stdout.Reset()
			stderr.Reset()
			assert.Equal(t, 2, run(args, nil, &stdout, &stderr), "args=%v", args)
		}
	})

	t.Run("probes configured roles without leaking secrets", func(t *testing.T) {
		primaryCalls := 0
		primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if strings.HasSuffix(r.URL.Path, "/models") {
				_, _ = w.Write([]byte(`{"data":[{"id":"qwen4-35B-A3B"}]}`))
				return
			}
			primaryCalls++
			if primaryCalls == 1 {
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"OK"}}]}`))
				return
			}
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"echo_ping","arguments":"{\"ping\":\"pong\"}"}}]}}]}`))
		}))
		defer primarySrv.Close()

		teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if strings.HasSuffix(r.URL.Path, "/models") {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":{"message":"rejected secret-teacher-token"}}`))
		}))
		defer teacherSrv.Close()

		cfgPath := filepath.Join(t.TempDir(), "check.yaml")
		cfgYAML := `
llm:
  base_url: "` + primarySrv.URL + `/v1"
  model: "qwen4-35B-A3B"
  adapter_id: "lora-v1"
teacher:
  base_url: "` + teacherSrv.URL + `/api/v1"
  api_key: "secret-teacher-token"
  model: "qwen4-teacher"
`
		require.NoError(t, os.WriteFile(cfgPath, []byte(cfgYAML), 0o600))

		var stdout, stderr bytes.Buffer
		code := run([]string{"--check-models", "--config", cfgPath}, nil, &stdout, &stderr)
		assert.Equal(t, 0, code, stderr.String())
		out := stdout.String()
		assert.Contains(t, out, "[tier1]")
		assert.Contains(t, out, "model_listed=true")
		assert.Contains(t, out, "adapter_id=lora-v1 adapter_verified=operator_asserted")
		assert.Contains(t, out, "[tier2]")
		assert.Contains(t, out, "model_listed=unknown")
		assert.NotContains(t, out, "secret-teacher-token")
		assert.NotContains(t, stderr.String(), "secret-teacher-token")

		// --smoke runs completion + echo_ping check and exits non-zero when tier2 smoke fails.
		stdout.Reset()
		stderr.Reset()
		code = run([]string{"--check-models", "--smoke", "--config", cfgPath}, nil, &stdout, &stderr)
		assert.Equal(t, 1, code)
		assert.Contains(t, stdout.String(), "tool_call_verified=true")
		assert.Contains(t, stdout.String(), "tool_call_verified=false")
		assert.NotContains(t, stdout.String(), "secret-teacher-token")
	})

	t.Run("discovery-only HTTP 401 returns non-zero exit code", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte("do-not-leak-key"))
		}))
		defer srv.Close()

		cfgPath := filepath.Join(t.TempDir(), "unauth.yaml")
		require.NoError(t, os.WriteFile(cfgPath, []byte(`
llm:
  base_url: "`+srv.URL+`/v1"
  api_key: "do-not-leak-key"
  model: "qwen4"
`), 0o600))

		var stdout, stderr bytes.Buffer
		code := run([]string{"--check-models", "--config", cfgPath}, nil, &stdout, &stderr)
		assert.Equal(t, 1, code)
		assert.Contains(t, stdout.String(), "reachable=true")
		assert.Contains(t, stdout.String(), "HTTP 401")
		assert.NotContains(t, stdout.String(), "do-not-leak-key")
	})
}

func TestRun_TierFlagValidationAndHelpWarning(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"--help"}, nil, &stdout, &stderr)
	assert.Equal(t, 0, code)
	assert.Contains(t, stderr.String(), "-tier")
	assert.Contains(t, stderr.String(), "WARNING")
	assert.Contains(t, stderr.String(), "teacher endpoint")

	for _, args := range [][]string{
		{"-p", "hi", "--tier", "invalid"},
		{"-p", "hi", "--tier", ""},
		{"--check-models", "--tier", "tier1"},
		{"--sleep", "--tier", "tier1"},
		{"--skill", "--tier", "tier1", "list"},
		{"--memory", "--tier", "tier1", "list"},
	} {
		stdout.Reset()
		stderr.Reset()
		assert.Equal(t, 2, run(args, nil, &stdout, &stderr), "args=%v", args)
	}
}

func TestRun_TierFlagEndToEndCLIExplicitTier2(t *testing.T) {
	var primaryCalls, teacherCalls int32
	primarySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&primaryCalls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"primary-reply"},"finish_reason":"stop"}]}`))
	}))
	defer primarySrv.Close()

	teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&teacherCalls, 1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"teacher-reply"},"finish_reason":"stop"}]}`))
	}))
	defer teacherSrv.Close()

	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	cfgPath := filepath.Join(dir, "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(`
llm:
  base_url: "`+primarySrv.URL+`/v1"
  model: "local-actor"
teacher:
  base_url: "`+teacherSrv.URL+`/v1"
  model: "cloud-teacher"
router:
  mode: "explicit"
  allow_private: false
data_dir: "`+dataDir+`"
`), 0o600))

	// --tier tier2 with explicit CLI flag authorizes the configured teacher origin.
	var stdout, stderr bytes.Buffer
	code := run([]string{"--config", cfgPath, "--tier", "tier2", "-q", "-p", "Say hello"}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Equal(t, "teacher-reply\n", stdout.String())
	assert.Equal(t, int32(1), atomic.LoadInt32(&teacherCalls))
	assert.Equal(t, int32(0), atomic.LoadInt32(&primaryCalls))
	assert.Contains(t, stderr.String(), "explicit --tier tier2 enabled")

	// --tier tier1 pins primary even when teacher is configured.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"--config", cfgPath, "--tier", "tier1", "-q", "-p", "Say hello"}, nil, &stdout, &stderr)
	require.Equal(t, 0, code, stderr.String())
	assert.Equal(t, "primary-reply\n", stdout.String())
	assert.Equal(t, int32(1), atomic.LoadInt32(&teacherCalls))
	assert.Equal(t, int32(1), atomic.LoadInt32(&primaryCalls))
}

func TestRun_EvalSkillFlagValidation(t *testing.T) {
	tests := []struct {
		name        string
		args        []string
		expectedErr string
	}{
		{
			name:        "hash without version",
			args:        []string{"-p", "hi", "--eval-skill-hash", strings.Repeat("a", 64)},
			expectedErr: "--eval-skill-hash requires --eval-skill-version",
		},
		{
			name:        "non-skill prefix rejected",
			args:        []string{"-p", "hi", "--eval-skill-version", "mem_123@1"},
			expectedErr: "invalid --eval-skill-version",
		},
		{
			name:        "missing revision rejected",
			args:        []string{"-p", "hi", "--eval-skill-version", "skill_abc"},
			expectedErr: "invalid --eval-skill-version",
		},
		{
			name:        "invalid hash length rejected",
			args:        []string{"-p", "hi", "--eval-skill-version", "skill_abc@1", "--eval-skill-hash", "deadbeef"},
			expectedErr: "invalid --eval-skill-hash",
		},
		{
			name:        "mutually exclusive with sleep",
			args:        []string{"--sleep", "--eval-skill-version", "skill_abc@1"},
			expectedErr: "mutually exclusive",
		},
		{
			name:        "mutually exclusive with check-models",
			args:        []string{"--check-models", "--eval-skill-version", "skill_abc@1"},
			expectedErr: "mutually exclusive",
		},
		{
			name:        "mutually exclusive with skill management",
			args:        []string{"--skill", "--eval-skill-version", "skill_abc@1", "list"},
			expectedErr: "mutually exclusive",
		},
		{
			name:        "mutually exclusive with memory management",
			args:        []string{"--memory", "--eval-skill-version", "skill_abc@1", "list"},
			expectedErr: "mutually exclusive",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(tc.args, nil, &stdout, &stderr)
			assert.Equal(t, 2, code)
			assert.Contains(t, stderr.String(), tc.expectedErr)
		})
	}
}
