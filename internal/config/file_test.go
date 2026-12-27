package config

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultPaths(t *testing.T) {
	home, err := os.UserHomeDir()
	require.NoError(t, err)

	t.Run("defaults without XDG env", func(t *testing.T) {
		t.Setenv("XDG_CONFIG_HOME", "")
		t.Setenv("XDG_DATA_HOME", "")

		cfgPath, dataDir, err := DefaultPaths()
		require.NoError(t, err)
		assert.Contains(t, cfgPath, filepath.Join("bob", "config.yaml"))
		assert.Equal(t, filepath.Join(home, ".local", "share", "bob"), dataDir)
	})

	t.Run("custom XDG env vars respected", func(t *testing.T) {
		tempDir := t.TempDir()
		t.Setenv("XDG_CONFIG_HOME", filepath.Join(tempDir, "custom_config"))
		t.Setenv("XDG_DATA_HOME", filepath.Join(tempDir, "custom_data"))

		cfgPath, dataDir, err := DefaultPaths()
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(tempDir, "custom_config", "bob", "config.yaml"), cfgPath)
		assert.Equal(t, filepath.Join(tempDir, "custom_data", "bob"), dataDir)
	})

	t.Run("tilde in XDG env expanded", func(t *testing.T) {
		t.Setenv("XDG_CONFIG_HOME", "~/myconfig")
		t.Setenv("XDG_DATA_HOME", "~/mydata")

		cfgPath, dataDir, err := DefaultPaths()
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(home, "myconfig", "bob", "config.yaml"), cfgPath)
		assert.Equal(t, filepath.Join(home, "mydata", "bob"), dataDir)
	})
}

func TestExpandPath(t *testing.T) {
	home, err := os.UserHomeDir()
	require.NoError(t, err)

	expanded, err := ExpandPath("~/foo/bar")
	require.NoError(t, err)
	assert.Equal(t, filepath.Join(home, "foo", "bar"), expanded)

	expanded, err = ExpandPath("~")
	require.NoError(t, err)
	assert.Equal(t, home, expanded)

	expanded, err = ExpandPath("/absolute/path")
	require.NoError(t, err)
	assert.Equal(t, "/absolute/path", expanded)

	expanded, err = ExpandPath("relative/path")
	require.NoError(t, err)
	assert.Equal(t, "relative/path", expanded)

	expanded, err = ExpandPath("~other/path")
	require.NoError(t, err)
	assert.Equal(t, "~other/path", expanded)
}

func TestCheckFileSecurity(t *testing.T) {
	tempDir := t.TempDir()
	filePath := filepath.Join(tempDir, "config.yaml")

	require.NoError(t, os.WriteFile(filePath, []byte("test"), 0600))
	fi, err := os.Stat(filePath)
	require.NoError(t, err)

	// Valid permissions (0600) and current UID
	assert.NoError(t, checkFileSecurity(fi, filePath, os.Getuid()))

	// Valid permissions (0400)
	require.NoError(t, os.Chmod(filePath, 0400))
	fi, err = os.Stat(filePath)
	require.NoError(t, err)
	assert.NoError(t, checkFileSecurity(fi, filePath, os.Getuid()))

	// Insecure permissions (0644 - group/other readable)
	require.NoError(t, os.Chmod(filePath, 0644))
	fi, err = os.Stat(filePath)
	require.NoError(t, err)
	assert.ErrorContains(t, checkFileSecurity(fi, filePath, os.Getuid()), "insecure permissions")

	// Insecure permissions (0660 - group writable)
	require.NoError(t, os.Chmod(filePath, 0660))
	fi, err = os.Stat(filePath)
	require.NoError(t, err)
	assert.ErrorContains(t, checkFileSecurity(fi, filePath, os.Getuid()), "insecure permissions")

	// Directory rejected
	dirFi, err := os.Stat(tempDir)
	require.NoError(t, err)
	assert.ErrorContains(t, checkFileSecurity(dirFi, tempDir, os.Getuid()), "not a regular file")

	// Foreign UID rejected
	require.NoError(t, os.Chmod(filePath, 0600))
	fi, err = os.Stat(filePath)
	require.NoError(t, err)
	foreignUID := os.Getuid() + 9999
	assert.ErrorContains(t, checkFileSecurity(fi, filePath, foreignUID), "owned by UID")
}

func TestLoadFromFile_Valid(t *testing.T) {
	tempDir := t.TempDir()
	cfgFile := filepath.Join(tempDir, "config.yaml")

	content := `
llm:
  api_key: "test-api-key"
  model: "gemini-3.7-flash"
  base_url: "https://custom.openai.api/v1/"
  request_timeout: "12m"
  first_byte_timeout: "2m"
  retry_on_timeout: false
  embedding_model: "custom-embed"
  embedding_precision: "fp32"

web:
  tavily_api_key: "tav-key"
  tavily_base_url: "https://tavily.example.com"

data_dir: "~/bob-data"

cli:
  max_iterations: 15

knowledge:
  max_loaded_memories: 12
  max_loaded_memory_bytes: 32768
  max_loaded_skills: 5
  max_loaded_skill_bytes: 65536
  default_discovery_limit: 8
  max_discovery_limit: 16

sandbox:
  default_driver: "docker"
  docker_socket: "/custom/docker.sock"
  docker_image: "ubuntu:latest"
  allowed_images:
    - "ubuntu:latest"
    - "alpine:latest"
  registry_auth: '{"auths":{"gcr.io":{"username":"u","password":"p"}}}'
  allowed_network_modes:
    - "none"
    - "restricted"
  default_exec_timeout: "2m"
  max_exec_timeout: "5m"
  max_lifetime: "45m"
  cpu_limit: 2.0
  memory_limit_mb: 1024
  tasks_max: 2048

fsm:
  compaction_enabled: true
  compaction_min_iterations: 5
  compaction_interval_iterations: 8
  compaction_tail_iterations: 2
  compaction_soft_threshold_bytes: 32768
  compaction_hard_threshold_bytes: 131072
  compaction_probe_timeout: "9m"
  compaction_pressure_only: false
`

	require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))

	cfg, err := LoadFromFile(cfgFile)
	require.NoError(t, err)
	require.NotNil(t, cfg)

	// LLM settings
	assert.Equal(t, "test-api-key", cfg.OpenAIAPIKey)
	assert.Equal(t, "test-api-key", cfg.GeminiAPIKey)
	assert.Equal(t, "gemini-3.7-flash", cfg.OpenAIModel)
	assert.Equal(t, "https://custom.openai.api/v1/", cfg.OpenAIBaseURL)
	assert.Equal(t, 12*time.Minute, cfg.LLMRequestTimeout)
	assert.Equal(t, 2*time.Minute, cfg.LLMFirstByteTimeout)
	assert.False(t, cfg.LLMRetryOnTimeout)
	assert.Equal(t, "custom-embed", cfg.EmbeddingModel)
	assert.Equal(t, "fp32", cfg.EmbeddingPrecision)

	assert.Equal(t, `{"auths":{"gcr.io":{"username":"u","password":"p"}}}`, cfg.SandboxRegistryAuth)

	// Web settings
	assert.Equal(t, "tav-key", cfg.TavilyAPIKey)
	assert.Equal(t, "https://tavily.example.com", cfg.TavilyBaseURL)

	// Data dir expanded
	home, _ := os.UserHomeDir()
	assert.Equal(t, filepath.Join(home, "bob-data"), cfg.DataDir)

	// CLI
	assert.Equal(t, 15, cfg.CLIMaxIterations)

	// Knowledge
	assert.Equal(t, 12, cfg.KnowledgeMaxLoadedMemories)
	assert.Equal(t, 32768, cfg.KnowledgeMaxLoadedMemoryBytes)
	assert.Equal(t, 5, cfg.KnowledgeMaxLoadedSkills)
	assert.Equal(t, 65536, cfg.KnowledgeMaxLoadedSkillBytes)
	assert.Equal(t, 8, cfg.KnowledgeDefaultDiscoveryLimit)
	assert.Equal(t, 16, cfg.KnowledgeMaxDiscoveryLimit)

	// Sandbox
	assert.False(t, cfg.SandboxEnabled, "CLI sandbox should be disabled by default until --mount")
	assert.Equal(t, "docker", cfg.SandboxDefaultDriver)
	assert.Equal(t, "/custom/docker.sock", cfg.SandboxDockerSocket)
	assert.Equal(t, "ubuntu:latest", cfg.SandboxDockerImage)
	assert.Equal(t, []string{"ubuntu:latest", "alpine:latest"}, cfg.SandboxAllowedImages)
	assert.Equal(t, []string{"none", "restricted"}, cfg.SandboxAllowedNetworkModes)
	assert.Equal(t, 2*time.Minute, cfg.SandboxDefaultExecTimeout)
	assert.Equal(t, 5*time.Minute, cfg.SandboxMaxExecTimeout)
	assert.Equal(t, 45*time.Minute, cfg.SandboxMaxLifetime)
	assert.Equal(t, 2.0, cfg.SandboxCPULimit)
	assert.Equal(t, 1024, cfg.SandboxMemoryLimitMB)
	assert.Equal(t, 2048, cfg.SandboxTasksMax)

	// FSM / Compaction
	assert.True(t, cfg.FSMCompactionEnabled)
	assert.Equal(t, 5, cfg.FSMCompactionMinIterations)
	assert.Equal(t, 8, cfg.FSMCompactionIntervalIterations)
	assert.Equal(t, 2, cfg.FSMCompactionTailIterations)
	assert.Equal(t, 32768, cfg.FSMCompactionSoftThresholdBytes)
	assert.Equal(t, 131072, cfg.FSMCompactionHardThresholdBytes)
	assert.Equal(t, 9*time.Minute, cfg.FSMCompactionProbeTimeout)
	assert.False(t, cfg.FSMCompactionPressureOnly)

	// Passes ValidateCLI
	assert.NoError(t, cfg.ValidateCLI())
}

func TestLoadFromFile_Aliases(t *testing.T) {
	tempDir := t.TempDir()
	cfgFile := filepath.Join(tempDir, "config.yaml")

	content := `
llm:
  gemini_api_key: "gemini-secret"
  gemini_model: "gemini-pro"
  gemini_base_url: "https://gemini.example.com"
`
	require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))

	cfg, err := LoadFromFile(cfgFile)
	require.NoError(t, err)
	assert.Equal(t, "gemini-secret", cfg.OpenAIAPIKey)
	assert.Equal(t, "gemini-secret", cfg.GeminiAPIKey)
	assert.Equal(t, "gemini-pro", cfg.OpenAIModel)
	assert.Equal(t, "https://gemini.example.com/", cfg.OpenAIBaseURL)
}

func TestLoadFromFile_StrictValidation(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("unknown field rejected", func(t *testing.T) {
		f := filepath.Join(tempDir, "unknown.yaml")
		require.NoError(t, os.WriteFile(f, []byte("unknown_field: 123\n"), 0600))
		_, err := LoadFromFile(f)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "field unknown_field not found")
	})

	t.Run("missing file rejected", func(t *testing.T) {
		_, err := LoadFromFile(filepath.Join(tempDir, "nonexistent.yaml"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "cannot open config file")
	})

	t.Run("empty file rejected", func(t *testing.T) {
		f := filepath.Join(tempDir, "empty.yaml")
		require.NoError(t, os.WriteFile(f, []byte(""), 0600))
		_, err := LoadFromFile(f)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "empty")
	})

	t.Run("multiple documents rejected", func(t *testing.T) {
		f := filepath.Join(tempDir, "multi.yaml")
		content := "llm:\n  api_key: key1\n---\nllm:\n  api_key: key2\n"
		require.NoError(t, os.WriteFile(f, []byte(content), 0600))
		_, err := LoadFromFile(f)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "multiple YAML documents")
	})

	t.Run("insecure permissions rejected", func(t *testing.T) {
		f := filepath.Join(tempDir, "insecure.yaml")
		require.NoError(t, os.WriteFile(f, []byte("llm:\n  api_key: key\n"), 0644))
		_, err := LoadFromFile(f)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "insecure permissions")
	})
}

func TestValidateCLI(t *testing.T) {
	valid := Defaults()
	valid.OpenAIAPIKey = "valid-key"
	valid.OpenAIModel = "valid-model"
	require.NoError(t, valid.ValidateCLI())

	t.Run("missing API key fails", func(t *testing.T) {
		c := Defaults()
		c.OpenAIAPIKey = ""
		c.GeminiAPIKey = ""
		assert.ErrorContains(t, c.ValidateCLI(), "api_key is required")
	})

	t.Run("missing model fails", func(t *testing.T) {
		c := Defaults()
		c.OpenAIAPIKey = "key"
		c.OpenAIModel = ""
		c.GeminiModel = ""
		assert.ErrorContains(t, c.ValidateCLI(), "model is required")
	})

	t.Run("non-positive cli iterations fails", func(t *testing.T) {
		c := Defaults()
		c.OpenAIAPIKey = "key"
		c.CLIMaxIterations = 0
		assert.ErrorContains(t, c.ValidateCLI(), "cli.max_iterations must be positive")
	})

	t.Run("unknown sandbox driver fails", func(t *testing.T) {
		c := Defaults()
		c.OpenAIAPIKey = "key"
		c.SandboxDefaultDriver = "virtualbox"
		assert.ErrorContains(t, c.ValidateCLI(), "unknown sandbox default driver")
	})

	t.Run("invalid cpu limit fails", func(t *testing.T) {
		c := Defaults()
		c.OpenAIAPIKey = "key"
		c.SandboxCPULimit = math.NaN()
		assert.ErrorContains(t, c.ValidateCLI(), "sandbox cpu limit must be a positive finite number")

		c.SandboxCPULimit = math.Inf(1)
		assert.ErrorContains(t, c.ValidateCLI(), "sandbox cpu limit must be a positive finite number")

		c.SandboxCPULimit = -1
		assert.ErrorContains(t, c.ValidateCLI(), "sandbox cpu limit must be a positive finite number")
	})

	t.Run("negative and zero timeouts in ValidateCLI", func(t *testing.T) {
		c := Defaults()
		c.OpenAIAPIKey = "key"
		c.OpenAIModel = "model"
		c.LLMRequestTimeout = -1
		assert.ErrorContains(t, c.ValidateCLI(), "invalid LLM request timeout")

		c.LLMRequestTimeout = 0
		c.LLMFirstByteTimeout = -1
		assert.ErrorContains(t, c.ValidateCLI(), "invalid LLM first byte timeout")

		c.LLMFirstByteTimeout = 0
		c.FSMCompactionProbeTimeout = -time.Second
		assert.ErrorContains(t, c.ValidateCLI(), "invalid FSM compaction probe timeout")

		c.FSMCompactionProbeTimeout = 0
		require.NoError(t, c.ValidateCLI())
		assert.Equal(t, 10*time.Minute, c.LLMRequestTimeout)
		assert.Equal(t, 1*time.Minute, c.LLMFirstByteTimeout)
		assert.Equal(t, 5*time.Minute, c.FSMCompactionProbeTimeout)
	})
}

func TestWriteTemplate(t *testing.T) {
	tempDir := t.TempDir()
	target := filepath.Join(tempDir, "sub", "config.yaml")

	// First write succeeds
	err := WriteTemplate(target)
	require.NoError(t, err)

	// Verify file was written with mode 0600
	fi, err := os.Stat(target)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0600), fi.Mode().Perm())

	// Second write to same path refuses to overwrite
	err = WriteTemplate(target)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "refusing to overwrite")

	// Template can be loaded by LoadFromFile
	cfg, err := LoadFromFile(target)
	require.NoError(t, err)
	require.NotNil(t, cfg)
	assert.Equal(t, "gemini-3.8-flash", cfg.OpenAIModel)
	assert.Equal(t, 20, cfg.CLIMaxIterations)
	assert.Equal(t, "bwrap", cfg.SandboxDefaultDriver)

	// Template has blank api_key, so ValidateCLI reports missing api_key
	err = cfg.ValidateCLI()
	require.ErrorContains(t, err, "api_key is required")

	// Populating api_key passes ValidateCLI
	cfg.OpenAIAPIKey = "my-test-key"
	assert.NoError(t, cfg.ValidateCLI())
}

func TestLoadFromFile_EnvironmentIsolation(t *testing.T) {
	tempDir := t.TempDir()
	cfgFile := filepath.Join(tempDir, "config.yaml")

	content := `
llm:
  api_key: "file-key"
  model: "file-model"

data_dir: "~/file-data"
`
	require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))

	// Hostile environment variables should NOT override YAML file values
	t.Setenv("OPENAI_API_KEY", "hostile-env-key")
	t.Setenv("OPENAI_MODEL", "hostile-env-model")
	t.Setenv("DATA_DIR", "/hostile/data/dir")

	cfg, err := LoadFromFile(cfgFile)
	require.NoError(t, err)
	assert.Equal(t, "file-key", cfg.OpenAIAPIKey)
	assert.Equal(t, "file-model", cfg.OpenAIModel)

	home, _ := os.UserHomeDir()
	assert.Equal(t, filepath.Join(home, "file-data"), cfg.DataDir)
}

func TestCheckFileSecurity_UnusedHelper(t *testing.T) {
	_ = syscall.Stat_t{}
}

func TestLoadFromFile_SandboxExtraPaths(t *testing.T) {
	tempDir := t.TempDir()
	cfgFile := filepath.Join(tempDir, "config.yaml")

	content := `
llm:
  api_key: "test-key"
  model: "test-model"

sandbox:
  extra_paths:
    - "/custom/bin"
    - "/opt/toolchain"
`
	require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))

	cfg, err := LoadFromFile(cfgFile)
	require.NoError(t, err)
	assert.Equal(t, []string{"/custom/bin", "/opt/toolchain"}, cfg.SandboxExtraPaths)

	sbxCfg := cfg.SandboxConfig()
	assert.Equal(t, []string{"/custom/bin", "/opt/toolchain"}, sbxCfg.ExtraPaths)
}

func TestLoadFromFile_SandboxExtraPaths_Precedence(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("YAML overrides environment variables", func(t *testing.T) {
		t.Setenv("BOB_SANDBOX_EXTRA_PATHS", "/env/path1:/env/path2")
		t.Setenv("SANDBOX_EXTRA_PATHS", "/env/generic")

		cfgFile := filepath.Join(tempDir, "config_yaml.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"
sandbox:
  extra_paths:
    - "/yaml/override"
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		assert.Equal(t, []string{"/yaml/override"}, cfg.SandboxExtraPaths)
	})

	t.Run("Environment fallback when omitted from YAML", func(t *testing.T) {
		t.Setenv("BOB_SANDBOX_EXTRA_PATHS", "/env/path1:/env/path2")

		cfgFile := filepath.Join(tempDir, "config_noyaml.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		assert.Equal(t, []string{"/env/path1", "/env/path2"}, cfg.SandboxExtraPaths)
	})
}

func TestLoadFromFile_SandboxAutoToolchains(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("YAML true parses correctly", func(t *testing.T) {
		cfgFile := filepath.Join(tempDir, "config_auto_true.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"
sandbox:
  auto_toolchains: true
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		assert.True(t, cfg.SandboxAutoToolchains)
		assert.True(t, cfg.SandboxConfig().AutoToolchains)
	})

	t.Run("YAML overrides env var", func(t *testing.T) {
		t.Setenv("BOB_SANDBOX_AUTO_TOOLCHAINS", "true")
		cfgFile := filepath.Join(tempDir, "config_auto_false.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"
sandbox:
  auto_toolchains: false
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		assert.False(t, cfg.SandboxAutoToolchains)
	})

	t.Run("Environment fallback when omitted from YAML", func(t *testing.T) {
		t.Setenv("BOB_SANDBOX_AUTO_TOOLCHAINS", "true")
		cfgFile := filepath.Join(tempDir, "config_auto_env.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		assert.True(t, cfg.SandboxAutoToolchains)
	})
}

func TestLoadFromFile_SystemOne(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("full valid system1 YAML loads and passes ValidateCLI", func(t *testing.T) {
		cfgFile := filepath.Join(tempDir, "system1_full.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"

system1:
  base_url: "http://127.0.0.1:8090/v1"
  api_key: "s1-yaml-key"
  model: "bob-s1-0.8b"
  timeout: "45s"
  max_seq_len: 8192
  embedding_dims: 256
  embeddings_enabled: false
  compaction_enabled: true
  compaction_defer_threshold: 0.85
  loop_guard_mode: "SHADOW"
  episodes_enabled: false
  fallback_on_error: false
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())

		assert.True(t, cfg.SystemOneEnabled())
		assert.Equal(t, "http://127.0.0.1:8090/v1", cfg.SystemOneBaseURL)
		assert.Equal(t, "s1-yaml-key", cfg.SystemOneAPIKey)
		assert.Equal(t, "bob-s1-0.8b", cfg.SystemOneModel)
		assert.Equal(t, 45*time.Second, cfg.SystemOneTimeout)
		assert.Equal(t, 8192, cfg.SystemOneMaxSeqLen)
		assert.Equal(t, 256, cfg.SystemOneEmbeddingDims)
		assert.False(t, cfg.SystemOneEmbeddingsEnabled)
		assert.True(t, cfg.SystemOneCompactionEnabled)
		assert.Equal(t, 0.85, cfg.SystemOneCompactionDeferThreshold)
		assert.Equal(t, "shadow", cfg.SystemOneLoopGuardMode)
		assert.False(t, cfg.SystemOneEpisodesEnabled)
		assert.False(t, cfg.SystemOneFallbackOnError)
	})

	t.Run("partial system1 YAML keeps defaults", func(t *testing.T) {
		cfgFile := filepath.Join(tempDir, "system1_partial.yaml")
		content := `
llm:
  api_key: "test-key"
  model: "test-model"

system1:
  base_url: "http://127.0.0.1:8090"
`
		require.NoError(t, os.WriteFile(cfgFile, []byte(content), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())

		assert.True(t, cfg.SystemOneEnabled())
		assert.Equal(t, DefaultSystemOneModel, cfg.SystemOneModel)
		assert.Equal(t, DefaultSystemOneTimeout, cfg.SystemOneTimeout)
		assert.Equal(t, 0, cfg.SystemOneMaxSeqLen)
		assert.Equal(t, DefaultSystemOneEmbeddingDims, cfg.SystemOneEmbeddingDims)
		assert.True(t, cfg.SystemOneEmbeddingsEnabled)
		assert.False(t, cfg.SystemOneCompactionEnabled)
		assert.Equal(t, 0.0, cfg.SystemOneCompactionDeferThreshold)
		assert.Equal(t, DefaultSystemOneLoopGuardMode, cfg.SystemOneLoopGuardMode)
		assert.True(t, cfg.SystemOneEpisodesEnabled)
		assert.True(t, cfg.SystemOneFallbackOnError)
	})

	t.Run("llm reasoning_budget_tokens YAML and validation", func(t *testing.T) {
		cfgFile := filepath.Join(tempDir, "reasoning_budget.yaml")
		require.NoError(t, os.WriteFile(cfgFile, []byte("llm:\n  api_key: \"k\"\n  model: \"m\"\n  reasoning_budget_tokens: 1024\n"), 0600))
		cfg, err := LoadFromFile(cfgFile)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.Equal(t, 1024, cfg.LLMReasoningBudgetTokens)
		assert.True(t, cfg.LLMReasoningBudgetExplicit)

		qwenOmittedFile := filepath.Join(tempDir, "reasoning_budget_qwen4_omitted.yaml")
		require.NoError(t, os.WriteFile(qwenOmittedFile, []byte("llm:\n  api_key: \"k\"\n  model: \"qwen4-35B-A3B\"\n"), 0600))
		qwenOmittedCfg, err := LoadFromFile(qwenOmittedFile)
		require.NoError(t, err)
		require.NoError(t, qwenOmittedCfg.ValidateCLI())
		assert.False(t, qwenOmittedCfg.LLMReasoningBudgetExplicit)
		assert.Equal(t, 1024, qwenOmittedCfg.EffectiveLLMReasoningBudgetTokens(""))

		qwenZeroFile := filepath.Join(tempDir, "reasoning_budget_qwen4_zero.yaml")
		require.NoError(t, os.WriteFile(qwenZeroFile, []byte("llm:\n  api_key: \"k\"\n  model: \"qwen4-35B-A3B\"\n  reasoning_budget_tokens: 0\n"), 0600))
		qwenZeroCfg, err := LoadFromFile(qwenZeroFile)
		require.NoError(t, err)
		require.NoError(t, qwenZeroCfg.ValidateCLI())
		assert.True(t, qwenZeroCfg.LLMReasoningBudgetExplicit)
		assert.Equal(t, 0, qwenZeroCfg.EffectiveLLMReasoningBudgetTokens(""))

		badFile := filepath.Join(tempDir, "reasoning_budget_bad.yaml")
		require.NoError(t, os.WriteFile(badFile, []byte("llm:\n  api_key: \"k\"\n  model: \"m\"\n  reasoning_budget_tokens: -5\n"), 0600))
		badCfg, err := LoadFromFile(badFile)
		require.NoError(t, err)
		assert.ErrorContains(t, badCfg.ValidateCLI(), "invalid llm.reasoning_budget_tokens")
	})

	t.Run("invalid system1 YAML fields caught by ValidateCLI", func(t *testing.T) {
		cases := []struct {
			name   string
			yaml   string
			errSub string
		}{
			{
				name:   "bad url",
				yaml:   "system1:\n  base_url: \"not-a-url\"\n",
				errSub: "invalid SYSTEM1_BASE_URL",
			},
			{
				name:   "bad embedding dims",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  embedding_dims: 512\n",
				errSub: "invalid SYSTEM1_EMBEDDING_DIMS",
			},
			{
				name:   "bad max_seq_len",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  max_seq_len: 100\n",
				errSub: "invalid SYSTEM1_MAX_SEQ_LEN",
			},
			{
				name:   "bad loop guard mode",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  loop_guard_mode: \"always\"\n",
				errSub: "invalid SYSTEM1_LOOP_GUARD_MODE",
			},
			{
				name:   "bad defer threshold",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  compaction_defer_threshold: 1.5\n",
				errSub: "invalid SYSTEM1_COMPACTION_DEFER_THRESHOLD",
			},
			{
				name:   "explicit zero timeout rejected",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  timeout: \"0s\"\n",
				errSub: "invalid SYSTEM1_TIMEOUT",
			},
			{
				name:   "explicit zero embedding dims rejected",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  embedding_dims: 0\n",
				errSub: "invalid SYSTEM1_EMBEDDING_DIMS",
			},
			{
				name:   "explicit zero timeout rejected even without base_url",
				yaml:   "system1:\n  timeout: \"0s\"\n",
				errSub: "invalid SYSTEM1_TIMEOUT",
			},
			{
				name:   "explicit zero embedding dims rejected even without base_url",
				yaml:   "system1:\n  embedding_dims: 0\n",
				errSub: "invalid SYSTEM1_EMBEDDING_DIMS",
			},
			{
				name:   "explicit empty loop guard mode rejected",
				yaml:   "system1:\n  base_url: \"http://127.0.0.1:8090\"\n  loop_guard_mode: \"\"\n",
				errSub: "invalid SYSTEM1_LOOP_GUARD_MODE",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				f := filepath.Join(tempDir, "invalid_"+strings.ReplaceAll(tc.name, " ", "_")+".yaml")
				content := "llm:\n  api_key: \"test-key\"\n  model: \"test-model\"\n\n" + tc.yaml
				require.NoError(t, os.WriteFile(f, []byte(content), 0600))
				cfg, err := LoadFromFile(f)
				require.NoError(t, err)
				assert.ErrorContains(t, cfg.ValidateCLI(), tc.errSub)
			})
		}
	})

	t.Run("unknown field under system1 rejected", func(t *testing.T) {
		f := filepath.Join(tempDir, "system1_unknown.yaml")
		content := "llm:\n  api_key: \"test-key\"\n\nsystem1:\n  unknown_option: true\n"
		require.NoError(t, os.WriteFile(f, []byte(content), 0600))
		_, err := LoadFromFile(f)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "field unknown_option not found")
	})

	t.Run("environment variables do not leak into YAML file config", func(t *testing.T) {
		t.Setenv("SYSTEM1_BASE_URL", "http://127.0.0.1:9999/v1")
		t.Setenv("SYSTEM1_API_KEY", "env-secret")

		f := filepath.Join(tempDir, "system1_isolation.yaml")
		content := "llm:\n  api_key: \"test-key\"\n  model: \"test-model\"\n"
		require.NoError(t, os.WriteFile(f, []byte(content), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		assert.False(t, cfg.SystemOneEnabled())
		assert.Equal(t, "", cfg.SystemOneBaseURL)
		assert.Equal(t, "", cfg.SystemOneAPIKey)
	})

	t.Run("uncommented system1 template block parses and validates", func(t *testing.T) {
		start := strings.Index(ConfigTemplateContent, "# system1:")
		require.NotEqual(t, -1, start)
		end := strings.Index(ConfigTemplateContent[start:], "\n\nweb:")
		require.NotEqual(t, -1, end)
		block := ConfigTemplateContent[start : start+end]
		for _, oldLine := range []string{
			"# system1:",
			"#   base_url:",
			"#   api_key:",
			"#   protocol:",
			"#   model:",
			"#   timeout:",
			"#   max_seq_len:",
			"#   embedding_dims:",
			"#   embeddings_enabled:",
			"#   compaction_enabled:",
			"#   compaction_defer_threshold:",
			"#   loop_guard_mode:",
			"#   loop_guard_stall_threshold:",
			"#   episodes_enabled:",
			"#   fallback_on_error:",
		} {
			block = strings.Replace(block, oldLine, strings.TrimPrefix(oldLine, "# "), 1)
		}
		uncommented := ConfigTemplateContent[:start] + block + ConfigTemplateContent[start+end:]
		uncommented = strings.Replace(uncommented, `api_key: "" # Required for non-loopback remote origins; may be empty for keyless loopback endpoints (127.0.0.1, localhost, ::1)`, `api_key: "test-key"`, 1)

		f := filepath.Join(tempDir, "template_system1.yaml")
		require.NoError(t, os.WriteFile(f, []byte(uncommented), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.True(t, cfg.SystemOneEnabled())
		assert.Equal(t, "http://127.0.0.1:8090/v1", cfg.SystemOneBaseURL)
		assert.Equal(t, DefaultSystemOneProtocol, cfg.SystemOneProtocol)
		assert.Equal(t, DefaultSystemOneModel, cfg.SystemOneModel)
		assert.Equal(t, DefaultSystemOneEmbeddingDims, cfg.SystemOneEmbeddingDims)
		assert.Equal(t, DefaultSystemOneLoopGuardMode, cfg.SystemOneLoopGuardMode)
	})

	t.Run("uncommented embedding template block parses and validates", func(t *testing.T) {
		start := strings.Index(ConfigTemplateContent, "# embedding:")
		require.NotEqual(t, -1, start)
		end := strings.Index(ConfigTemplateContent[start:], "\n\n# fsm:")
		require.NotEqual(t, -1, end)
		block := ConfigTemplateContent[start : start+end]
		for _, oldLine := range []string{
			"# embedding:",
			"#   base_url:",
			"#   api_key:",
			"#   model:",
			"#   precision:",
		} {
			block = strings.Replace(block, oldLine, strings.TrimPrefix(oldLine, "# "), 1)
		}
		uncommented := ConfigTemplateContent[:start] + block + ConfigTemplateContent[start+end:]
		uncommented = strings.Replace(uncommented, `api_key: "" # Required for non-loopback remote origins; may be empty for keyless loopback endpoints (127.0.0.1, localhost, ::1)`, `api_key: "test-key"`, 1)
		uncommented = strings.Replace(uncommented, `base_url: "" # Optional dedicated OpenAI-compatible API base URL`, `base_url: "https://generativelanguage.googleapis.com/v1beta/openai/" # Optional dedicated OpenAI-compatible API base URL`, 1)
		uncommented = strings.Replace(uncommented, `api_key: "" # Optional Bearer key for embedding.base_url`, `api_key: "emb-template-key" # Optional Bearer key for embedding.base_url`, 1)
		uncommented = strings.Replace(uncommented, `model: "" # Overrides llm.embedding_model`, `model: "gemini-embedding-2" # Overrides llm.embedding_model`, 1)
		uncommented = strings.Replace(uncommented, `precision: "bf16" # Overrides llm.embedding_precision`, `precision: "int8" # Overrides llm.embedding_precision`, 1)

		f := filepath.Join(tempDir, "template_embedding.yaml")
		require.NoError(t, os.WriteFile(f, []byte(uncommented), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai/", cfg.EmbeddingBaseURL)
		assert.Equal(t, "emb-template-key", cfg.EmbeddingAPIKey)
		assert.Equal(t, "gemini-embedding-2", cfg.EmbeddingModel)
		assert.Equal(t, "int8", cfg.EmbeddingPrecision)
	})
}

func TestWebSearchConfigYAML(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("valid_web_fields", func(t *testing.T) {
		yamlContent := `
llm:
  api_key: "test-key"
  model: "test-model"
web:
  exa_api_key: "  exa-123  "
  exa_base_url: "https://custom.exa.ai/"
  tavily_api_key: "  tvly-123  "
  parallel_api_key: "  par-123  "
  parallel_base_url: "https://custom.parallel.ai/"
  searxng_url: "http://127.0.0.1:8088/search-base/"
  web_search_providers: ["exa", "tavily", "parallel", "searxng", "wikipedia"]
  tavily_quota_cooldown: "1h"
  tavily_rate_limit_cooldown: "2m"
`
		f := filepath.Join(tempDir, "web_valid.yaml")
		require.NoError(t, os.WriteFile(f, []byte(yamlContent), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.Equal(t, "exa-123", cfg.ExaAPIKey)
		assert.Equal(t, "https://custom.exa.ai", cfg.ExaBaseURL)
		assert.Equal(t, "tvly-123", cfg.TavilyAPIKey)
		assert.Equal(t, "par-123", cfg.ParallelAPIKey)
		assert.Equal(t, "https://custom.parallel.ai", cfg.ParallelBaseURL)
		assert.Equal(t, "http://127.0.0.1:8088/search-base", cfg.SearXNGURL)
		assert.Equal(t, []string{"exa", "tavily", "parallel", "searxng", "wikipedia"}, cfg.WebSearchProviders)
		assert.Equal(t, time.Hour, cfg.TavilyQuotaCooldown)
		assert.Equal(t, 2*time.Minute, cfg.TavilyRateLimitCooldown)
	})

	t.Run("invalid_exa_or_parallel_base_url_rejected", func(t *testing.T) {
		yamlExa := `
llm:
  api_key: "test-key"
  model: "test-model"
web:
  exa_base_url: "ftp://invalid.example.com"
`
		fExa := filepath.Join(tempDir, "web_bad_exa.yaml")
		require.NoError(t, os.WriteFile(fExa, []byte(yamlExa), 0600))
		cfgExa, err := LoadFromFile(fExa)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgExa.ValidateCLI(), "invalid exa_base_url")

		yamlPar := `
llm:
  api_key: "test-key"
  model: "test-model"
web:
  parallel_base_url: "ftp://invalid.example.com"
`
		fPar := filepath.Join(tempDir, "web_bad_parallel.yaml")
		require.NoError(t, os.WriteFile(fPar, []byte(yamlPar), 0600))
		cfgPar, err := LoadFromFile(fPar)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgPar.ValidateCLI(), "invalid parallel_base_url")
	})

	t.Run("explicit_empty_providers", func(t *testing.T) {
		yamlContent := `
llm:
  api_key: "test-key"
  model: "test-model"
web:
  web_search_providers: []
`
		f := filepath.Join(tempDir, "web_empty_providers.yaml")
		require.NoError(t, os.WriteFile(f, []byte(yamlContent), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.Empty(t, cfg.WebSearchProviders)
	})

	t.Run("explicit_zero_cooldown_rejected", func(t *testing.T) {
		yamlContent := `
llm:
  api_key: "test-key"
  model: "test-model"
web:
  tavily_quota_cooldown: "0s"
`
		f := filepath.Join(tempDir, "web_zero_cooldown.yaml")
		require.NoError(t, os.WriteFile(f, []byte(yamlContent), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		assert.ErrorContains(t, cfg.ValidateCLI(), "invalid tavily_quota_cooldown")
	})
}

func TestSleepConfigYAML(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("explicit_false_and_zero_retention_overrides", func(t *testing.T) {
		yamlContent := `
llm:
  api_key: "test-key"
  model: "test-model"
sleep:
  enabled: true
  cron: "15 2 * * *"
  proposer_model: "local-proposer"
  proposer_base_url: "http://127.0.0.1:8091/v1"
  proposer_allow_unauthenticated: true
  proposer_allow_cross_origin_private: false
  max_trajectories_per_chat: 10
  max_proposer_calls_per_pass: 2
  max_pending_proposals_per_chat: 3
  episode_retention_days: 0
  history_retention_days: 45
  notify_dm: false
  chat_timeout: "2m"
`
		f := filepath.Join(tempDir, "sleep_valid.yaml")
		require.NoError(t, os.WriteFile(f, []byte(yamlContent), 0600))
		cfg, err := LoadFromFile(f)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.True(t, cfg.SleepEnabled)
		assert.Equal(t, "15 2 * * *", cfg.SleepCron)
		assert.Equal(t, "local-proposer", cfg.SleepProposerModel)
		assert.Equal(t, "http://127.0.0.1:8091/v1", cfg.SleepProposerBaseURL)
		assert.True(t, cfg.SleepProposerAllowUnauthenticated)
		assert.False(t, cfg.SleepProposerAllowCrossOriginPrivate)
		assert.Equal(t, 10, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 2, cfg.SleepMaxProposerCallsPerPass)
		assert.Equal(t, 3, cfg.SleepMaxPendingProposalsPerChat)
		assert.Equal(t, 0, cfg.SleepEpisodeRetentionDays)
		assert.Equal(t, 45, cfg.SleepHistoryRetentionDays)
		assert.False(t, cfg.SleepNotifyDM)
		assert.Equal(t, 2*time.Minute, cfg.SleepChatTimeout)
	})

	t.Run("explicit_zero_limits_and_cross_origin_rejected_by_ValidateCLI", func(t *testing.T) {
		cases := []struct {
			name   string
			yaml   string
			errSub string
		}{
			{
				name:   "empty_cron",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  cron: \"\"\n",
				errSub: "invalid sleep.cron",
			},
			{
				name:   "zero_max_trajectories",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  max_trajectories_per_chat: 0\n",
				errSub: "invalid sleep.max_trajectories_per_chat",
			},
			{
				name:   "zero_max_proposer_calls",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  max_proposer_calls_per_pass: 0\n",
				errSub: "invalid sleep.max_proposer_calls_per_pass",
			},
			{
				name:   "zero_max_pending",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  max_pending_proposals_per_chat: 0\n",
				errSub: "invalid sleep.max_pending_proposals_per_chat",
			},
			{
				name:   "negative_retention",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  episode_retention_days: -5\n",
				errSub: "invalid sleep.episode_retention_days",
			},
			{
				name:   "negative_history_retention",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  history_retention_days: -2\n",
				errSub: "invalid sleep.history_retention_days",
			},
			{
				name:   "zero_chat_timeout",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  chat_timeout: \"0s\"\n",
				errSub: "invalid sleep.chat_timeout",
			},
			{
				name:   "cross_origin_missing_proposer_key",
				yaml:   "llm:\n  api_key: k\n  model: m\nsleep:\n  proposer_base_url: \"http://127.0.0.1:8091/v1\"\n",
				errSub: "sleep.proposer_api_key",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				f := filepath.Join(tempDir, tc.name+".yaml")
				require.NoError(t, os.WriteFile(f, []byte(tc.yaml), 0600))
				cfg, err := LoadFromFile(f)
				require.NoError(t, err)
				assert.ErrorContains(t, cfg.ValidateCLI(), tc.errSub)
			})
		}
	})
}

func TestLoadFromFile_ReasoningEffort(t *testing.T) {
	tempDir := t.TempDir()

	validPath := filepath.Join(tempDir, "valid.yaml")
	require.NoError(t, os.WriteFile(validPath, []byte("llm:\n  api_key: k\n  model: gemini-helium\n  reasoning_effort: \" LOW \"\n"), 0600))
	cfg, err := LoadFromFile(validPath)
	require.NoError(t, err)
	assert.Equal(t, "low", cfg.LLMReasoningEffort)
	assert.NoError(t, cfg.ValidateCLI())

	invalidPath := filepath.Join(tempDir, "invalid.yaml")
	require.NoError(t, os.WriteFile(invalidPath, []byte("llm:\n  api_key: k\n  model: gemini-helium\n  reasoning_effort: \"turbo\"\n"), 0600))
	cfgBad, err := LoadFromFile(invalidPath)
	require.NoError(t, err)
	assert.ErrorContains(t, cfgBad.ValidateCLI(), "LLM_REASONING_EFFORT")
}

func TestLoadFromFile_EmbeddingSectionAndPrecedence(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("top-level embedding overrides llm fallback", func(t *testing.T) {
		p := filepath.Join(tempDir, "override.yaml")
		content := `
llm:
  api_key: "or-secret"
  base_url: "https://openrouter.ai/api/v1"
  model: "qwen/qwen4-35b-a3b"
  embedding_model: "legacy-embed"
  embedding_precision: "fp32"
embedding:
  base_url: "  https://generativelanguage.googleapis.com/v1beta/openai/  "
  api_key: "  gm-emb-secret  "
  model: "  gemini-embedding-2  "
  precision: " INT8 "
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai/", cfg.EmbeddingBaseURL)
		assert.Equal(t, "gm-emb-secret", cfg.EmbeddingAPIKey)
		assert.Equal(t, "gemini-embedding-2", cfg.EmbeddingModel)
		assert.Equal(t, "int8", cfg.EmbeddingPrecision)
		assert.NoError(t, cfg.ValidateCLI())
	})

	t.Run("llm fallback preserved when embedding omits model and precision", func(t *testing.T) {
		p := filepath.Join(tempDir, "partial.yaml")
		content := `
llm:
  api_key: "or-secret"
  base_url: "https://openrouter.ai/api/v1"
  model: "qwen/qwen4-35b-a3b"
  embedding_model: "legacy-embed"
  embedding_precision: "fp32"
embedding:
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  api_key: "gm-emb-secret"
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.Equal(t, "legacy-embed", cfg.EmbeddingModel)
		assert.Equal(t, "fp32", cfg.EmbeddingPrecision)
		assert.NoError(t, cfg.ValidateCLI())
	})

	t.Run("ValidateCLI rejects invalid embedding URL and cross-origin missing key", func(t *testing.T) {
		badURL := filepath.Join(tempDir, "bad_url.yaml")
		require.NoError(t, os.WriteFile(badURL, []byte("llm:\n  api_key: k\n  model: m\nembedding:\n  base_url: \"ftp://bad\"\n"), 0600))
		cfgBadURL, err := LoadFromFile(badURL)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgBadURL.ValidateCLI(), "invalid EMBEDDING_BASE_URL")

		missingKey := filepath.Join(tempDir, "missing_key.yaml")
		require.NoError(t, os.WriteFile(missingKey, []byte("llm:\n  api_key: or-k\n  base_url: \"https://openrouter.ai/api/v1\"\n  model: m\nembedding:\n  base_url: \"https://generativelanguage.googleapis.com/v1beta/openai/\"\n  model: \"gemini-embedding-2\"\n"), 0600))
		cfgMissingKey, err := LoadFromFile(missingKey)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgMissingKey.ValidateCLI(), "EMBEDDING_API_KEY is required")

		loopback := filepath.Join(tempDir, "loopback.yaml")
		require.NoError(t, os.WriteFile(loopback, []byte("llm:\n  api_key: or-k\n  base_url: \"https://openrouter.ai/api/v1\"\n  model: m\nembedding:\n  base_url: \"http://127.0.0.1:11434/v1\"\n  model: \"nomic-embed-text\"\n"), 0600))
		cfgLoopback, err := LoadFromFile(loopback)
		require.NoError(t, err)
		assert.NoError(t, cfgLoopback.ValidateCLI())
	})

	t.Run("explicit empty embedding.model clears legacy model while empty precision keeps legacy", func(t *testing.T) {
		p := filepath.Join(tempDir, "explicit_empty.yaml")
		content := `
llm:
  api_key: "k"
  model: "m"
  embedding_model: "legacy-embed"
  embedding_precision: "fp32"
embedding:
  model: ""
  precision: ""
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.Equal(t, "", cfg.EmbeddingModel)
		assert.Equal(t, "fp32", cfg.EmbeddingPrecision)
	})
}

func TestLoadFromFile_SystemOneProtocol(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("jev minimal YAML defaults embeddings_enabled to false and passes", func(t *testing.T) {
		p := filepath.Join(tempDir, "jev_ok.yaml")
		content := `
llm:
  api_key: "k"
  model: "m"
system1:
  base_url: "https://api.example.com"
  protocol: " JEV "
  model: "clef-flash"
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.Equal(t, SystemOneProtocolJev, cfg.SystemOneProtocol)
		assert.Equal(t, "clef-flash", cfg.SystemOneModel)
		assert.False(t, cfg.SystemOneEmbeddingsEnabled)
		assert.NoError(t, cfg.ValidateCLI())
	})

	t.Run("jev missing model fails ValidateCLI", func(t *testing.T) {
		p := filepath.Join(tempDir, "jev_no_model.yaml")
		content := `
llm:
  api_key: "k"
  model: "m"
system1:
  base_url: "https://api.example.com"
  protocol: "jev"
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.ErrorContains(t, cfg.ValidateCLI(), "SYSTEM1_MODEL is required when SYSTEM1_PROTOCOL=jev")
	})

	t.Run("jev with embeddings_enabled true fails ValidateCLI", func(t *testing.T) {
		p := filepath.Join(tempDir, "jev_emb_conflict.yaml")
		content := `
llm:
  api_key: "k"
  model: "m"
system1:
  base_url: "https://api.example.com"
  protocol: "jev"
  model: "clef-flash"
  embeddings_enabled: true
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.ErrorContains(t, cfg.ValidateCLI(), "EMBEDDING_*")
	})

	t.Run("unknown protocol fails ValidateCLI", func(t *testing.T) {
		p := filepath.Join(tempDir, "jev_bad_proto.yaml")
		content := `
llm:
  api_key: "k"
  model: "m"
system1:
  base_url: "https://api.example.com"
  protocol: "unknown"
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0600))
		cfg, err := LoadFromFile(p)
		require.NoError(t, err)
		assert.ErrorContains(t, cfg.ValidateCLI(), "invalid SYSTEM1_PROTOCOL")
	})

	t.Run("jev without base_url still enforces model and embeddings_enabled", func(t *testing.T) {
		noModel := filepath.Join(tempDir, "jev_no_url_no_model.yaml")
		require.NoError(t, os.WriteFile(noModel, []byte("llm:\n  api_key: \"k\"\n  model: \"m\"\nsystem1:\n  protocol: \"jev\"\n"), 0600))
		cfgNoModel, err := LoadFromFile(noModel)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgNoModel.ValidateCLI(), "SYSTEM1_MODEL is required when SYSTEM1_PROTOCOL=jev")

		embTrue := filepath.Join(tempDir, "jev_no_url_emb.yaml")
		require.NoError(t, os.WriteFile(embTrue, []byte("llm:\n  api_key: \"k\"\n  model: \"m\"\nsystem1:\n  protocol: \"jev\"\n  model: \"clef-flash\"\n  embeddings_enabled: true\n"), 0600))
		cfgEmb, err := LoadFromFile(embTrue)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgEmb.ValidateCLI(), "EMBEDDING_*")
	})
}

func TestLoadFromFile_Phase5LocalActorTeacherAndRouter(t *testing.T) {
	tempDir := t.TempDir()

	t.Run("keyless loopback primary passes ValidateCLI while remote fails", func(t *testing.T) {
		loopback := filepath.Join(tempDir, "loopback_primary.yaml")
		content := `
llm:
  base_url: "http://127.0.0.1:15432/v1"
  model: "qwen4-35B-A3B"
  adapter_id: "sft-r1"
teacher:
  base_url: "https://openrouter.ai/api/v1"
  api_key: "teacher-secret"
  model: "qwen/qwen4-235b"
  reasoning_budget_tokens: 0
  request_timeout: 2m
  first_byte_timeout: 15s
router:
  mode: "explicit"
  allow_private: false
  escalate_on_stall: true
`
		require.NoError(t, os.WriteFile(loopback, []byte(content), 0600))
		cfg, err := LoadFromFile(loopback)
		require.NoError(t, err)
		require.NoError(t, cfg.ValidateCLI())
		assert.Equal(t, "sft-r1", cfg.LLMAdapterID)
		assert.Equal(t, "https://openrouter.ai/api/v1/", cfg.TeacherBaseURL)
		assert.Equal(t, 0, cfg.TeacherReasoningBudgetTokens)
		assert.True(t, cfg.TeacherReasoningBudgetExplicit)
		assert.Equal(t, RouterModeExplicit, cfg.RouterMode)
		assert.False(t, cfg.RouterAllowPrivate)
		assert.True(t, cfg.RouterEscalateOnStall)

		remote := filepath.Join(tempDir, "remote_no_key.yaml")
		require.NoError(t, os.WriteFile(remote, []byte("llm:\n  base_url: \"https://openrouter.ai/api/v1\"\n  model: \"qwen4\"\n"), 0600))
		cfgRemote, err := LoadFromFile(remote)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgRemote.ValidateCLI(), "api_key is required")
	})

	t.Run("explicit invalid teacher timeout and router mode fail ValidateCLI", func(t *testing.T) {
		badTimeout := filepath.Join(tempDir, "bad_teacher_timeout.yaml")
		require.NoError(t, os.WriteFile(badTimeout, []byte("llm:\n  base_url: \"http://127.0.0.1:8080/v1\"\n  model: \"m\"\nteacher:\n  model: \"t\"\n  request_timeout: 0s\n"), 0600))
		cfgBadTimeout, err := LoadFromFile(badTimeout)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgBadTimeout.ValidateCLI(), "TEACHER_REQUEST_TIMEOUT")

		badMode := filepath.Join(tempDir, "bad_router_mode.yaml")
		require.NoError(t, os.WriteFile(badMode, []byte("llm:\n  base_url: \"http://127.0.0.1:8080/v1\"\n  model: \"m\"\nrouter:\n  mode: \"invalid\"\n"), 0600))
		cfgBadMode, err := LoadFromFile(badMode)
		require.NoError(t, err)
		assert.ErrorContains(t, cfgBadMode.ValidateCLI(), "invalid ROUTER_MODE")
	})
}
