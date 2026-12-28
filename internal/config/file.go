package config

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"gopkg.in/yaml.v3"
)

// DefaultPaths returns the default configuration file path and default data directory for CLI / user mode.
func DefaultPaths() (configPath, dataDir string, err error) {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		return "", "", fmt.Errorf("failed to determine user home directory: %w", err)
	}

	// 1. Config path: $XDG_CONFIG_HOME/bob/config.yaml or ~/.config/bob/config.yaml
	xdgConfig := strings.TrimSpace(os.Getenv("XDG_CONFIG_HOME"))
	if xdgConfig != "" {
		expanded, expErr := ExpandPath(xdgConfig)
		if expErr != nil {
			return "", "", fmt.Errorf("failed to expand XDG_CONFIG_HOME: %w", expErr)
		}
		configPath = filepath.Join(expanded, "bob", "config.yaml")
	} else {
		userConfig, confErr := os.UserConfigDir()
		if confErr == nil && userConfig != "" {
			configPath = filepath.Join(userConfig, "bob", "config.yaml")
		} else {
			configPath = filepath.Join(homeDir, ".config", "bob", "config.yaml")
		}
	}

	// 2. Data dir: $XDG_DATA_HOME/bob or ~/.local/share/bob
	xdgData := strings.TrimSpace(os.Getenv("XDG_DATA_HOME"))
	if xdgData != "" {
		expanded, expErr := ExpandPath(xdgData)
		if expErr != nil {
			return "", "", fmt.Errorf("failed to expand XDG_DATA_HOME: %w", expErr)
		}
		dataDir = filepath.Join(expanded, "bob")
	} else {
		dataDir = filepath.Join(homeDir, ".local", "share", "bob")
	}

	return configPath, dataDir, nil
}

// ExpandPath expands leading '~/' or '~' with the user's home directory.
func ExpandPath(p string) (string, error) {
	if !strings.HasPrefix(p, "~") {
		return p, nil
	}
	if p != "~" && !strings.HasPrefix(p, "~/") {
		return p, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("cannot expand home directory: %w", err)
	}
	if p == "~" {
		return home, nil
	}
	return filepath.Join(home, p[2:]), nil
}

type fileConfig struct {
	LLM struct {
		APIKey                string         `yaml:"api_key"`
		BaseURL               *string        `yaml:"base_url"`
		Model                 *string        `yaml:"model"`
		RequestTimeout        *time.Duration `yaml:"request_timeout"`
		FirstByteTimeout      *time.Duration `yaml:"first_byte_timeout"`
		RetryOnTimeout        *bool          `yaml:"retry_on_timeout"`
		MaxTokens             *int           `yaml:"max_tokens"`
		ReasoningBudgetTokens *int           `yaml:"reasoning_budget_tokens"`
		ReasoningEffort       *string        `yaml:"reasoning_effort"`
		AdapterID             *string        `yaml:"adapter_id"`
		Timeout               *time.Duration `yaml:"timeout"`
		EmbeddingModel        *string        `yaml:"embedding_model"`
		EmbeddingPrecision    *string        `yaml:"embedding_precision"`

		// Backwards-compatible aliases
		OpenAIAPIKey  string  `yaml:"openai_api_key,omitempty"`
		OpenAIModel   *string `yaml:"openai_model,omitempty"`
		OpenAIBaseURL *string `yaml:"openai_base_url,omitempty"`
		GeminiAPIKey  string  `yaml:"gemini_api_key,omitempty"`
		GeminiModel   *string `yaml:"gemini_model,omitempty"`
		GeminiBaseURL *string `yaml:"gemini_base_url,omitempty"`
	} `yaml:"llm"`
	Embedding struct {
		BaseURL   *string `yaml:"base_url"`
		APIKey    *string `yaml:"api_key"`
		Model     *string `yaml:"model"`
		Precision *string `yaml:"precision"`
	} `yaml:"embedding"`
	Teacher struct {
		BaseURL               *string        `yaml:"base_url"`
		APIKey                *string        `yaml:"api_key"`
		Model                 *string        `yaml:"model"`
		ReasoningEffort       *string        `yaml:"reasoning_effort"`
		ReasoningBudgetTokens *int           `yaml:"reasoning_budget_tokens"`
		RequestTimeout        *time.Duration `yaml:"request_timeout"`
		FirstByteTimeout      *time.Duration `yaml:"first_byte_timeout"`
	} `yaml:"teacher"`
	Router struct {
		Mode            *string `yaml:"mode"`
		AllowPrivate    *bool   `yaml:"allow_private"`
		EscalateOnStall *bool   `yaml:"escalate_on_stall"`
	} `yaml:"router"`
	Web struct {
		ExaAPIKey               *string        `yaml:"exa_api_key"`
		ExaBaseURL              *string        `yaml:"exa_base_url"`
		TavilyAPIKey            *string        `yaml:"tavily_api_key"`
		TavilyBaseURL           *string        `yaml:"tavily_base_url"`
		ParallelAPIKey          *string        `yaml:"parallel_api_key"`
		ParallelBaseURL         *string        `yaml:"parallel_base_url"`
		SearXNGURL              *string        `yaml:"searxng_url"`
		WebSearchProviders      *[]string      `yaml:"web_search_providers"`
		TavilyQuotaCooldown     *time.Duration `yaml:"tavily_quota_cooldown"`
		TavilyRateLimitCooldown *time.Duration `yaml:"tavily_rate_limit_cooldown"`
	} `yaml:"web"`
	DataDir *string `yaml:"data_dir"`
	CLI     struct {
		MaxIterations *int `yaml:"max_iterations"`
	} `yaml:"cli"`
	Knowledge struct {
		MaxLoadedMemories     *int `yaml:"max_loaded_memories"`
		MaxLoadedMemoryBytes  *int `yaml:"max_loaded_memory_bytes"`
		MaxLoadedSkills       *int `yaml:"max_loaded_skills"`
		MaxLoadedSkillBytes   *int `yaml:"max_loaded_skill_bytes"`
		DefaultDiscoveryLimit *int `yaml:"default_discovery_limit"`
		MaxDiscoveryLimit     *int `yaml:"max_discovery_limit"`
	} `yaml:"knowledge"`
	Sandbox struct {
		DefaultDriver       *string        `yaml:"default_driver"`
		DockerSocket        *string        `yaml:"docker_socket"`
		DockerImage         *string        `yaml:"docker_image"`
		AllowedImages       *[]string      `yaml:"allowed_images"`
		RegistryAuth        *string        `yaml:"registry_auth"`
		AllowedNetworkModes *[]string      `yaml:"allowed_network_modes"`
		DefaultExecTimeout  *time.Duration `yaml:"default_exec_timeout"`
		MaxExecTimeout      *time.Duration `yaml:"max_exec_timeout"`
		MaxLifetime         *time.Duration `yaml:"max_lifetime"`
		CPULimit            *float64       `yaml:"cpu_limit"`
		MemoryLimitMB       *int           `yaml:"memory_limit_mb"`
		TasksMax            *int           `yaml:"tasks_max"`
		ExtraPaths          *[]string      `yaml:"extra_paths"`
		AutoToolchains      *bool          `yaml:"auto_toolchains"`
	} `yaml:"sandbox"`
	FSM struct {
		CompactionEnabled            *bool          `yaml:"compaction_enabled"`
		CompactionMinIterations      *int           `yaml:"compaction_min_iterations"`
		CompactionIntervalIterations *int           `yaml:"compaction_interval_iterations"`
		CompactionTailIterations     *int           `yaml:"compaction_tail_iterations"`
		CompactionSoftThresholdBytes *int           `yaml:"compaction_soft_threshold_bytes"`
		CompactionHardThresholdBytes *int           `yaml:"compaction_hard_threshold_bytes"`
		CompactionProbeTimeout       *time.Duration `yaml:"compaction_probe_timeout"`
		CompactionPressureOnly       *bool          `yaml:"compaction_pressure_only"`
	} `yaml:"fsm"`
	SystemOne struct {
		BaseURL                  *string        `yaml:"base_url"`
		APIKey                   *string        `yaml:"api_key"`
		Protocol                 *string        `yaml:"protocol"`
		Model                    *string        `yaml:"model"`
		Timeout                  *time.Duration `yaml:"timeout"`
		MaxSeqLen                *int           `yaml:"max_seq_len"`
		EmbeddingDims            *int           `yaml:"embedding_dims"`
		EmbeddingsEnabled        *bool          `yaml:"embeddings_enabled"`
		CompactionEnabled        *bool          `yaml:"compaction_enabled"`
		CompactionDeferThreshold *float64       `yaml:"compaction_defer_threshold"`
		LoopGuardMode            *string        `yaml:"loop_guard_mode"`
		LoopGuardStallThreshold  *float64       `yaml:"loop_guard_stall_threshold"`
		EpisodesEnabled          *bool          `yaml:"episodes_enabled"`
		FallbackOnError          *bool          `yaml:"fallback_on_error"`
	} `yaml:"system1"`
	Sleep struct {
		Enabled                         *bool          `yaml:"enabled"`
		Cron                            *string        `yaml:"cron"`
		ProposerModel                   *string        `yaml:"proposer_model"`
		ProposerBaseURL                 *string        `yaml:"proposer_base_url"`
		ProposerAPIKey                  *string        `yaml:"proposer_api_key"`
		ProposerAllowUnauthenticated    *bool          `yaml:"proposer_allow_unauthenticated"`
		ProposerAllowCrossOriginPrivate *bool          `yaml:"proposer_allow_cross_origin_private"`
		MaxTrajectoriesPerChat          *int           `yaml:"max_trajectories_per_chat"`
		MaxProposerCallsPerPass         *int           `yaml:"max_proposer_calls_per_pass"`
		MaxPendingProposalsPerChat      *int           `yaml:"max_pending_proposals_per_chat"`
		EpisodeRetentionDays            *int           `yaml:"episode_retention_days"`
		HistoryRetentionDays            *int           `yaml:"history_retention_days"`
		NotifyDM                        *bool          `yaml:"notify_dm"`
		ChatTimeout                     *time.Duration `yaml:"chat_timeout"`
	} `yaml:"sleep"`
	Adapters struct {
		IPCEnabled *bool   `yaml:"ipc_enabled"`
		IPCSocket  *string `yaml:"ipc_socket"`
	} `yaml:"adapters"`
}

// checkFileSecurity verifies that a file is regular, has safe permissions, and is owned by expectedUID.
func checkFileSecurity(fi os.FileInfo, path string, expectedUID int) error {
	if !fi.Mode().IsRegular() {
		return fmt.Errorf("config path %s is not a regular file", path)
	}

	// Group and other access must be 0 (e.g. 0600 or 0400)
	if fi.Mode().Perm()&0o077 != 0 {
		return fmt.Errorf("insecure permissions %04o on config file %s: group/other access forbidden, run 'chmod 600 %s'", fi.Mode().Perm(), path, path)
	}

	// Verify UID ownership on unix
	if stat, ok := fi.Sys().(*syscall.Stat_t); ok {
		if expectedUID >= 0 && stat.Uid != uint32(expectedUID) {
			return fmt.Errorf("config file %s is owned by UID %d, expected current user UID %d", path, stat.Uid, expectedUID)
		}
	}

	return nil
}

// LoadFromFile loads and parses a YAML configuration file from path, enforcing strict security and schema validation.
func LoadFromFile(path string) (*Config, error) {
	expandedPath, err := ExpandPath(path)
	if err != nil {
		return nil, fmt.Errorf("failed to expand config path %s: %w", path, err)
	}

	f, err := os.Open(expandedPath)
	if err != nil {
		return nil, fmt.Errorf("cannot open config file %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()

	fi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("cannot stat config file %s: %w", path, err)
	}

	if err := checkFileSecurity(fi, path, os.Getuid()); err != nil {
		return nil, err
	}

	dec := yaml.NewDecoder(f)
	dec.KnownFields(true)

	var fc fileConfig
	if err := dec.Decode(&fc); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("config file %s is empty", path)
		}
		return nil, fmt.Errorf("failed to decode config %s: %w", path, err)
	}

	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("multiple YAML documents in %s are not supported", path)
	}

	cfg := Defaults()

	// Apply CLI-specific baseline defaults
	_, defaultDataDir, _ := DefaultPaths()
	if defaultDataDir != "" {
		cfg.DataDir = defaultDataDir
	}
	cfg.SandboxEnabled = false
	cfg.SandboxAllowedNetworkModes = []string{"none", "restricted", "full"}
	cfg.SandboxTasksMax = 1024

	// 1. LLM Settings
	apiKey := strings.TrimSpace(fc.LLM.APIKey)
	if apiKey == "" {
		apiKey = strings.TrimSpace(fc.LLM.OpenAIAPIKey)
	}
	if apiKey == "" {
		apiKey = strings.TrimSpace(fc.LLM.GeminiAPIKey)
	}
	cfg.OpenAIAPIKey = apiKey
	cfg.GeminiAPIKey = apiKey

	if fc.LLM.Model != nil {
		cfg.OpenAIModel = *fc.LLM.Model
		cfg.GeminiModel = *fc.LLM.Model
	} else if fc.LLM.OpenAIModel != nil {
		cfg.OpenAIModel = *fc.LLM.OpenAIModel
		cfg.GeminiModel = *fc.LLM.OpenAIModel
	} else if fc.LLM.GeminiModel != nil {
		cfg.OpenAIModel = *fc.LLM.GeminiModel
		cfg.GeminiModel = *fc.LLM.GeminiModel
	}

	if fc.LLM.BaseURL != nil {
		cfg.OpenAIBaseURL = *fc.LLM.BaseURL
		cfg.GeminiBaseURL = *fc.LLM.BaseURL
	} else if fc.LLM.OpenAIBaseURL != nil {
		cfg.OpenAIBaseURL = *fc.LLM.OpenAIBaseURL
		cfg.GeminiBaseURL = *fc.LLM.OpenAIBaseURL
	} else if fc.LLM.GeminiBaseURL != nil {
		cfg.OpenAIBaseURL = *fc.LLM.GeminiBaseURL
		cfg.GeminiBaseURL = *fc.LLM.GeminiBaseURL
	}
	if cfg.OpenAIBaseURL != "" && !strings.HasSuffix(cfg.OpenAIBaseURL, "/") {
		cfg.OpenAIBaseURL += "/"
		cfg.GeminiBaseURL = cfg.OpenAIBaseURL
	}

	if fc.LLM.RequestTimeout != nil {
		cfg.LLMRequestTimeout = *fc.LLM.RequestTimeout
	} else if fc.LLM.Timeout != nil {
		cfg.LLMRequestTimeout = *fc.LLM.Timeout
	}
	if fc.LLM.FirstByteTimeout != nil {
		cfg.LLMFirstByteTimeout = *fc.LLM.FirstByteTimeout
	}
	if fc.LLM.RetryOnTimeout != nil {
		cfg.LLMRetryOnTimeout = *fc.LLM.RetryOnTimeout
	}
	if fc.LLM.MaxTokens != nil {
		cfg.LLMMaxTokens = *fc.LLM.MaxTokens
	}
	if fc.LLM.ReasoningBudgetTokens != nil {
		cfg.LLMReasoningBudgetTokens = *fc.LLM.ReasoningBudgetTokens
		cfg.LLMReasoningBudgetExplicit = true
	}
	if fc.LLM.ReasoningEffort != nil {
		cfg.LLMReasoningEffort = strings.ToLower(strings.TrimSpace(*fc.LLM.ReasoningEffort))
	}
	if fc.LLM.AdapterID != nil {
		cfg.LLMAdapterID = strings.TrimSpace(*fc.LLM.AdapterID)
	}

	if fc.Teacher.BaseURL != nil {
		cfg.TeacherBaseURL = strings.TrimSpace(*fc.Teacher.BaseURL)
		if cfg.TeacherBaseURL != "" && !strings.HasSuffix(cfg.TeacherBaseURL, "/") {
			cfg.TeacherBaseURL += "/"
		}
	}
	if fc.Teacher.APIKey != nil {
		cfg.TeacherAPIKey = strings.TrimSpace(*fc.Teacher.APIKey)
	}
	if fc.Teacher.Model != nil {
		cfg.TeacherModel = strings.TrimSpace(*fc.Teacher.Model)
	}
	if fc.Teacher.ReasoningEffort != nil {
		cfg.TeacherReasoningEffort = strings.ToLower(strings.TrimSpace(*fc.Teacher.ReasoningEffort))
	}
	if fc.Teacher.ReasoningBudgetTokens != nil {
		cfg.TeacherReasoningBudgetTokens = *fc.Teacher.ReasoningBudgetTokens
		cfg.TeacherReasoningBudgetExplicit = true
	}
	if fc.Teacher.RequestTimeout != nil {
		cfg.TeacherRequestTimeout = *fc.Teacher.RequestTimeout
		if *fc.Teacher.RequestTimeout <= 0 {
			cfg.teacherRequestTimeoutExplicitInv = true
		}
	}
	if fc.Teacher.FirstByteTimeout != nil {
		cfg.TeacherFirstByteTimeout = *fc.Teacher.FirstByteTimeout
		if *fc.Teacher.FirstByteTimeout <= 0 {
			cfg.teacherFirstByteTimeoutExplicitInv = true
		}
	}

	if fc.Router.Mode != nil {
		cfg.RouterMode = strings.ToLower(strings.TrimSpace(*fc.Router.Mode))
	}
	if fc.Router.AllowPrivate != nil {
		cfg.RouterAllowPrivate = *fc.Router.AllowPrivate
	}
	if fc.Router.EscalateOnStall != nil {
		cfg.RouterEscalateOnStall = *fc.Router.EscalateOnStall
	}

	if fc.LLM.EmbeddingModel != nil {
		cfg.EmbeddingModel = strings.TrimSpace(*fc.LLM.EmbeddingModel)
	}
	if fc.LLM.EmbeddingPrecision != nil {
		cfg.EmbeddingPrecision = strings.ToLower(strings.TrimSpace(*fc.LLM.EmbeddingPrecision))
	}

	if fc.Embedding.BaseURL != nil {
		cfg.EmbeddingBaseURL = strings.TrimSpace(*fc.Embedding.BaseURL)
	}
	if fc.Embedding.APIKey != nil {
		cfg.EmbeddingAPIKey = strings.TrimSpace(*fc.Embedding.APIKey)
	}
	if fc.Embedding.Model != nil {
		// Explicit empty string clears legacy llm.embedding_model to select automatic resolution.
		cfg.EmbeddingModel = strings.TrimSpace(*fc.Embedding.Model)
	}
	if fc.Embedding.Precision != nil && strings.TrimSpace(*fc.Embedding.Precision) != "" {
		// Empty precision keeps the legacy or default precision setting.
		cfg.EmbeddingPrecision = strings.ToLower(strings.TrimSpace(*fc.Embedding.Precision))
	}

	// 2. Web Settings
	if fc.Web.ExaAPIKey != nil {
		cfg.ExaAPIKey = strings.TrimSpace(*fc.Web.ExaAPIKey)
	}
	if fc.Web.ExaBaseURL != nil {
		cfg.ExaBaseURL = strings.TrimSuffix(strings.TrimSpace(*fc.Web.ExaBaseURL), "/")
	}
	if fc.Web.TavilyAPIKey != nil {
		cfg.TavilyAPIKey = strings.TrimSpace(*fc.Web.TavilyAPIKey)
	}
	if fc.Web.TavilyBaseURL != nil {
		cfg.TavilyBaseURL = strings.TrimSuffix(strings.TrimSpace(*fc.Web.TavilyBaseURL), "/")
	}
	if fc.Web.ParallelAPIKey != nil {
		cfg.ParallelAPIKey = strings.TrimSpace(*fc.Web.ParallelAPIKey)
	}
	if fc.Web.ParallelBaseURL != nil {
		cfg.ParallelBaseURL = strings.TrimSuffix(strings.TrimSpace(*fc.Web.ParallelBaseURL), "/")
	}
	if fc.Web.SearXNGURL != nil {
		cfg.SearXNGURL = strings.TrimSuffix(strings.TrimSpace(*fc.Web.SearXNGURL), "/")
	}
	if fc.Web.WebSearchProviders != nil {
		cfg.webSearchProvidersExplicit = true
		copied := make([]string, len(*fc.Web.WebSearchProviders))
		for i, p := range *fc.Web.WebSearchProviders {
			copied[i] = strings.ToLower(strings.TrimSpace(p))
		}
		cfg.WebSearchProviders = copied
	}
	if fc.Web.TavilyQuotaCooldown != nil {
		cfg.TavilyQuotaCooldown = *fc.Web.TavilyQuotaCooldown
		if *fc.Web.TavilyQuotaCooldown <= 0 {
			cfg.tavilyQuotaExplicitInvalid = true
		}
	}
	if fc.Web.TavilyRateLimitCooldown != nil {
		cfg.TavilyRateLimitCooldown = *fc.Web.TavilyRateLimitCooldown
		if *fc.Web.TavilyRateLimitCooldown <= 0 {
			cfg.tavilyRateExplicitInvalid = true
		}
	}

	// 3. DataDir
	if fc.DataDir != nil {
		expanded, err := ExpandPath(*fc.DataDir)
		if err != nil {
			return nil, fmt.Errorf("failed to expand data_dir: %w", err)
		}
		cfg.DataDir = expanded
	}

	// 4. CLI Settings
	if fc.CLI.MaxIterations != nil {
		cfg.CLIMaxIterations = *fc.CLI.MaxIterations
	}

	// 5. Knowledge Settings
	if fc.Knowledge.MaxLoadedMemories != nil {
		cfg.KnowledgeMaxLoadedMemories = *fc.Knowledge.MaxLoadedMemories
	}
	if fc.Knowledge.MaxLoadedMemoryBytes != nil {
		cfg.KnowledgeMaxLoadedMemoryBytes = *fc.Knowledge.MaxLoadedMemoryBytes
	}
	if fc.Knowledge.MaxLoadedSkills != nil {
		cfg.KnowledgeMaxLoadedSkills = *fc.Knowledge.MaxLoadedSkills
	}
	if fc.Knowledge.MaxLoadedSkillBytes != nil {
		cfg.KnowledgeMaxLoadedSkillBytes = *fc.Knowledge.MaxLoadedSkillBytes
	}
	if fc.Knowledge.DefaultDiscoveryLimit != nil {
		cfg.KnowledgeDefaultDiscoveryLimit = *fc.Knowledge.DefaultDiscoveryLimit
	}
	if fc.Knowledge.MaxDiscoveryLimit != nil {
		cfg.KnowledgeMaxDiscoveryLimit = *fc.Knowledge.MaxDiscoveryLimit
	}

	// 6. Sandbox Settings
	if fc.Sandbox.DefaultDriver != nil {
		cfg.SandboxDefaultDriver = *fc.Sandbox.DefaultDriver
	}
	if fc.Sandbox.DockerSocket != nil {
		cfg.SandboxDockerSocket = *fc.Sandbox.DockerSocket
	}
	if fc.Sandbox.DockerImage != nil {
		cfg.SandboxDockerImage = *fc.Sandbox.DockerImage
	}
	if fc.Sandbox.AllowedImages != nil {
		cfg.SandboxAllowedImages = append([]string(nil), (*fc.Sandbox.AllowedImages)...)
	}
	if fc.Sandbox.RegistryAuth != nil {
		cfg.SandboxRegistryAuth = *fc.Sandbox.RegistryAuth
	}
	if fc.Sandbox.AllowedNetworkModes != nil {
		cfg.SandboxAllowedNetworkModes = append([]string(nil), (*fc.Sandbox.AllowedNetworkModes)...)
	}
	if fc.Sandbox.DefaultExecTimeout != nil {
		cfg.SandboxDefaultExecTimeout = *fc.Sandbox.DefaultExecTimeout
	}
	if fc.Sandbox.MaxExecTimeout != nil {
		cfg.SandboxMaxExecTimeout = *fc.Sandbox.MaxExecTimeout
	}
	if fc.Sandbox.MaxLifetime != nil {
		cfg.SandboxMaxLifetime = *fc.Sandbox.MaxLifetime
	}
	if fc.Sandbox.CPULimit != nil {
		cfg.SandboxCPULimit = *fc.Sandbox.CPULimit
	}
	if fc.Sandbox.MemoryLimitMB != nil {
		cfg.SandboxMemoryLimitMB = *fc.Sandbox.MemoryLimitMB
	}
	if fc.Sandbox.TasksMax != nil {
		cfg.SandboxTasksMax = *fc.Sandbox.TasksMax
	} else if val := os.Getenv("BOB_SANDBOX_TASKS_MAX"); strings.TrimSpace(val) != "" {
		if v, err := strconv.Atoi(strings.TrimSpace(val)); err == nil {
			cfg.SandboxTasksMax = v
		}
	} else if val := os.Getenv("SANDBOX_TASKS_MAX"); strings.TrimSpace(val) != "" {
		if v, err := strconv.Atoi(strings.TrimSpace(val)); err == nil {
			cfg.SandboxTasksMax = v
		}
	}
	if fc.Sandbox.ExtraPaths != nil {
		cfg.SandboxExtraPaths = append([]string(nil), (*fc.Sandbox.ExtraPaths)...)
	} else if val := os.Getenv("BOB_SANDBOX_EXTRA_PATHS"); strings.TrimSpace(val) != "" {
		cfg.SandboxExtraPaths = parsePathList(val)
	} else if val := os.Getenv("SANDBOX_EXTRA_PATHS"); strings.TrimSpace(val) != "" {
		cfg.SandboxExtraPaths = parsePathList(val)
	}

	if fc.Sandbox.AutoToolchains != nil {
		cfg.SandboxAutoToolchains = *fc.Sandbox.AutoToolchains
	} else if val := os.Getenv("BOB_SANDBOX_AUTO_TOOLCHAINS"); strings.TrimSpace(val) != "" {
		b, err := strconv.ParseBool(strings.TrimSpace(val))
		if err == nil {
			cfg.SandboxAutoToolchains = b
		}
	} else if val := os.Getenv("SANDBOX_AUTO_TOOLCHAINS"); strings.TrimSpace(val) != "" {
		b, err := strconv.ParseBool(strings.TrimSpace(val))
		if err == nil {
			cfg.SandboxAutoToolchains = b
		}
	}

	if cfg.SandboxDockerImage == "" && len(cfg.SandboxAllowedImages) > 0 {
		cfg.SandboxDockerImage = cfg.SandboxAllowedImages[0]
	}

	// 7. FSM / Compaction Settings
	if fc.FSM.CompactionEnabled != nil {
		cfg.FSMCompactionEnabled = *fc.FSM.CompactionEnabled
	}
	if fc.FSM.CompactionMinIterations != nil {
		cfg.FSMCompactionMinIterations = *fc.FSM.CompactionMinIterations
	}
	if fc.FSM.CompactionIntervalIterations != nil {
		cfg.FSMCompactionIntervalIterations = *fc.FSM.CompactionIntervalIterations
	}
	if fc.FSM.CompactionTailIterations != nil {
		cfg.FSMCompactionTailIterations = *fc.FSM.CompactionTailIterations
	}
	if fc.FSM.CompactionSoftThresholdBytes != nil {
		cfg.FSMCompactionSoftThresholdBytes = *fc.FSM.CompactionSoftThresholdBytes
	}
	if fc.FSM.CompactionHardThresholdBytes != nil {
		cfg.FSMCompactionHardThresholdBytes = *fc.FSM.CompactionHardThresholdBytes
	}
	if fc.FSM.CompactionProbeTimeout != nil {
		cfg.FSMCompactionProbeTimeout = *fc.FSM.CompactionProbeTimeout
	}
	if fc.FSM.CompactionPressureOnly != nil {
		cfg.FSMCompactionPressureOnly = *fc.FSM.CompactionPressureOnly
	}

	// 8. System-1 Settings
	if fc.SystemOne.BaseURL != nil {
		cfg.SystemOneBaseURL = strings.TrimSpace(*fc.SystemOne.BaseURL)
	}
	if fc.SystemOne.APIKey != nil {
		cfg.SystemOneAPIKey = strings.TrimSpace(*fc.SystemOne.APIKey)
	}
	if fc.SystemOne.Protocol != nil {
		proto := strings.ToLower(strings.TrimSpace(*fc.SystemOne.Protocol))
		if proto == "" {
			cfg.SystemOneProtocol = DefaultSystemOneProtocol
		} else {
			cfg.SystemOneProtocol = proto
		}
	}
	if fc.SystemOne.Model != nil {
		cfg.SystemOneModel = strings.TrimSpace(*fc.SystemOne.Model)
	} else if cfg.SystemOneProtocol == SystemOneProtocolJev {
		cfg.SystemOneModel = ""
	}
	if fc.SystemOne.Timeout != nil {
		cfg.SystemOneTimeout = *fc.SystemOne.Timeout
		if *fc.SystemOne.Timeout <= 0 {
			cfg.systemOneTimeoutExplicitInvalid = true
		}
	}
	if fc.SystemOne.MaxSeqLen != nil {
		cfg.SystemOneMaxSeqLen = *fc.SystemOne.MaxSeqLen
	}
	if fc.SystemOne.EmbeddingDims != nil {
		cfg.SystemOneEmbeddingDims = *fc.SystemOne.EmbeddingDims
		if *fc.SystemOne.EmbeddingDims <= 0 {
			cfg.systemOneDimsExplicitInvalid = true
		}
	}
	if fc.SystemOne.EmbeddingsEnabled != nil {
		cfg.SystemOneEmbeddingsEnabled = *fc.SystemOne.EmbeddingsEnabled
	} else if cfg.SystemOneProtocol == SystemOneProtocolJev {
		cfg.SystemOneEmbeddingsEnabled = false
	}
	if fc.SystemOne.CompactionEnabled != nil {
		cfg.SystemOneCompactionEnabled = *fc.SystemOne.CompactionEnabled
	}
	if fc.SystemOne.CompactionDeferThreshold != nil {
		cfg.SystemOneCompactionDeferThreshold = *fc.SystemOne.CompactionDeferThreshold
	}
	if fc.SystemOne.LoopGuardMode != nil {
		cfg.SystemOneLoopGuardMode = strings.ToLower(strings.TrimSpace(*fc.SystemOne.LoopGuardMode))
		if cfg.SystemOneLoopGuardMode == "" {
			cfg.systemOneLoopGuardExplicitInvalid = true
		}
	}
	if fc.SystemOne.LoopGuardStallThreshold != nil {
		cfg.SystemOneLoopGuardStallThreshold = *fc.SystemOne.LoopGuardStallThreshold
	}
	if fc.SystemOne.EpisodesEnabled != nil {
		cfg.SystemOneEpisodesEnabled = *fc.SystemOne.EpisodesEnabled
	}
	if fc.SystemOne.FallbackOnError != nil {
		cfg.SystemOneFallbackOnError = *fc.SystemOne.FallbackOnError
	}

	// 9. Sleep Settings
	if fc.Sleep.Enabled != nil {
		cfg.SleepEnabled = *fc.Sleep.Enabled
	}
	if fc.Sleep.Cron != nil {
		cfg.SleepCron = strings.TrimSpace(*fc.Sleep.Cron)
		if cfg.SleepCron == "" {
			cfg.sleepCronExplicitInvalid = true
		}
	}
	if fc.Sleep.ProposerModel != nil {
		cfg.SleepProposerModel = strings.TrimSpace(*fc.Sleep.ProposerModel)
	}
	if fc.Sleep.ProposerBaseURL != nil {
		cfg.SleepProposerBaseURL = strings.TrimSpace(*fc.Sleep.ProposerBaseURL)
	}
	if fc.Sleep.ProposerAPIKey != nil {
		cfg.SleepProposerAPIKey = strings.TrimSpace(*fc.Sleep.ProposerAPIKey)
	}
	if fc.Sleep.ProposerAllowUnauthenticated != nil {
		cfg.SleepProposerAllowUnauthenticated = *fc.Sleep.ProposerAllowUnauthenticated
	}
	if fc.Sleep.ProposerAllowCrossOriginPrivate != nil {
		cfg.SleepProposerAllowCrossOriginPrivate = *fc.Sleep.ProposerAllowCrossOriginPrivate
	}
	if fc.Sleep.MaxTrajectoriesPerChat != nil {
		cfg.SleepMaxTrajectoriesPerChat = *fc.Sleep.MaxTrajectoriesPerChat
		if *fc.Sleep.MaxTrajectoriesPerChat <= 0 {
			cfg.sleepMaxTrajectoriesExplicitInvalid = true
		}
	}
	if fc.Sleep.MaxProposerCallsPerPass != nil {
		cfg.SleepMaxProposerCallsPerPass = *fc.Sleep.MaxProposerCallsPerPass
		if *fc.Sleep.MaxProposerCallsPerPass <= 0 {
			cfg.sleepMaxProposerCallsExplicitInvalid = true
		}
	}
	if fc.Sleep.MaxPendingProposalsPerChat != nil {
		cfg.SleepMaxPendingProposalsPerChat = *fc.Sleep.MaxPendingProposalsPerChat
		if *fc.Sleep.MaxPendingProposalsPerChat <= 0 {
			cfg.sleepMaxPendingExplicitInvalid = true
		}
	}
	if fc.Sleep.EpisodeRetentionDays != nil {
		cfg.SleepEpisodeRetentionDays = *fc.Sleep.EpisodeRetentionDays
		if *fc.Sleep.EpisodeRetentionDays < 0 {
			cfg.sleepEpisodeRetentionExplicitInvalid = true
		}
	}
	if fc.Sleep.HistoryRetentionDays != nil {
		cfg.SleepHistoryRetentionDays = *fc.Sleep.HistoryRetentionDays
		if *fc.Sleep.HistoryRetentionDays < 0 {
			cfg.sleepHistoryRetentionExplicitInvalid = true
		}
	}
	if fc.Sleep.NotifyDM != nil {
		cfg.SleepNotifyDM = *fc.Sleep.NotifyDM
	}
	if fc.Sleep.ChatTimeout != nil {
		cfg.SleepChatTimeout = *fc.Sleep.ChatTimeout
		if *fc.Sleep.ChatTimeout <= 0 {
			cfg.sleepChatTimeoutExplicitInvalid = true
		}
	}
	if fc.Adapters.IPCEnabled != nil {
		cfg.AdapterIPCEnabled = *fc.Adapters.IPCEnabled
	}
	if fc.Adapters.IPCSocket != nil {
		cfg.AdapterIPCSocketPath = strings.TrimSpace(*fc.Adapters.IPCSocket)
	}

	return cfg, nil
}

// DefaultAdapterSocketPath returns $XDG_RUNTIME_DIR/bob/adapters.sock, refusing to fall back to /tmp.
func DefaultAdapterSocketPath() (string, error) {
	xdg := strings.TrimSpace(os.Getenv("XDG_RUNTIME_DIR"))
	if xdg == "" {
		return "", errors.New("XDG_RUNTIME_DIR is unset; configure adapters.ipc_socket / ADAPTER_IPC_SOCKET explicitly")
	}
	if !filepath.IsAbs(xdg) {
		return "", fmt.Errorf("XDG_RUNTIME_DIR %q must be an absolute path", xdg)
	}
	return filepath.Join(filepath.Clean(xdg), "bob", "adapters.sock"), nil
}

// EffectiveAdapterSocketPath returns the configured adapter IPC socket path or the default XDG runtime path.
func (c *Config) EffectiveAdapterSocketPath() (string, error) {
	if c != nil && strings.TrimSpace(c.AdapterIPCSocketPath) != "" {
		p := strings.TrimSpace(c.AdapterIPCSocketPath)
		expanded, err := ExpandPath(p)
		if err != nil {
			return "", err
		}
		if !filepath.IsAbs(expanded) {
			return "", fmt.Errorf("adapter IPC socket path %q must be absolute", p)
		}
		return filepath.Clean(expanded), nil
	}
	return DefaultAdapterSocketPath()
}

// ValidateCLI checks that configuration is valid for CLI execution mode.
func (c *Config) ValidateCLI() error {
	if !c.PrimaryLLMConfigured() {
		return errors.New("api_key is required in config unless primary base_url is loopback")
	}
	if strings.TrimSpace(c.OpenAIModel) == "" && strings.TrimSpace(c.GeminiModel) == "" {
		return errors.New("model is required in config")
	}

	// Normalize into OpenAI* fields
	if c.OpenAIAPIKey == "" {
		c.OpenAIAPIKey = c.GeminiAPIKey
	}
	if c.OpenAIModel == "" {
		c.OpenAIModel = c.GeminiModel
	}
	if c.OpenAIBaseURL == "" {
		c.OpenAIBaseURL = c.GeminiBaseURL
	}

	if c.LLMRequestTimeout < 0 {
		return fmt.Errorf("invalid LLM request timeout: %v", c.LLMRequestTimeout)
	}
	if c.LLMRequestTimeout == 0 {
		c.LLMRequestTimeout = 10 * time.Minute
	}
	if c.LLMFirstByteTimeout < 0 {
		return fmt.Errorf("invalid LLM first byte timeout: %v", c.LLMFirstByteTimeout)
	}
	if c.LLMFirstByteTimeout == 0 {
		c.LLMFirstByteTimeout = 1 * time.Minute
	}
	if c.LLMMaxTokens < 0 {
		return fmt.Errorf("invalid llm.max_tokens: must be >= 0, got %d", c.LLMMaxTokens)
	}
	if c.LLMReasoningBudgetTokens < 0 {
		return fmt.Errorf("invalid llm.reasoning_budget_tokens: must be >= 0, got %d", c.LLMReasoningBudgetTokens)
	}
	c.LLMReasoningEffort = strings.ToLower(strings.TrimSpace(c.LLMReasoningEffort))
	if err := ValidateReasoningEffort(c.LLMReasoningEffort); err != nil {
		return err
	}
	if err := c.validateCompactionProbeTimeout(); err != nil {
		return err
	}

	if c.CLIMaxIterations <= 0 {
		return fmt.Errorf("cli.max_iterations must be positive, got %d", c.CLIMaxIterations)
	}

	driver := strings.TrimSpace(c.SandboxDefaultDriver)
	if driver != "" && driver != "bwrap" && driver != "docker" {
		return fmt.Errorf("unknown sandbox default driver %q: must be 'bwrap' or 'docker'", c.SandboxDefaultDriver)
	}

	// Validate sandbox configuration on a copy with Enabled: true to catch invalid settings
	sbxCopy := c.SandboxConfig()
	sbxCopy.Enabled = true
	if math.IsNaN(sbxCopy.CPULimit) || math.IsInf(sbxCopy.CPULimit, 0) || sbxCopy.CPULimit <= 0 {
		return fmt.Errorf("sandbox cpu limit must be a positive finite number, got %v", sbxCopy.CPULimit)
	}
	if err := sbxCopy.Validate(); err != nil {
		return fmt.Errorf("invalid sandbox configuration: %w", err)
	}

	if c.KnowledgeMaxLoadedMemories <= 0 {
		return fmt.Errorf("knowledge.max_loaded_memories must be positive: %d", c.KnowledgeMaxLoadedMemories)
	}
	if c.KnowledgeMaxLoadedMemoryBytes <= 0 {
		return fmt.Errorf("knowledge.max_loaded_memory_bytes must be positive: %d", c.KnowledgeMaxLoadedMemoryBytes)
	}
	if c.KnowledgeMaxLoadedSkills <= 0 {
		return fmt.Errorf("knowledge.max_loaded_skills must be positive: %d", c.KnowledgeMaxLoadedSkills)
	}
	if c.KnowledgeMaxLoadedSkillBytes <= 0 {
		return fmt.Errorf("knowledge.max_loaded_skill_bytes must be positive: %d", c.KnowledgeMaxLoadedSkillBytes)
	}
	if c.KnowledgeDefaultDiscoveryLimit <= 0 {
		return fmt.Errorf("knowledge.default_discovery_limit must be positive: %d", c.KnowledgeDefaultDiscoveryLimit)
	}
	if c.KnowledgeMaxDiscoveryLimit <= 0 {
		return fmt.Errorf("knowledge.max_discovery_limit must be positive: %d", c.KnowledgeMaxDiscoveryLimit)
	}
	if c.KnowledgeMaxDiscoveryLimit < c.KnowledgeDefaultDiscoveryLimit {
		return fmt.Errorf("knowledge.max_discovery_limit (%d) cannot be less than default_discovery_limit (%d)", c.KnowledgeMaxDiscoveryLimit, c.KnowledgeDefaultDiscoveryLimit)
	}
	if err := c.validateEmbedding(); err != nil {
		return err
	}
	if err := c.validateSystemOne(); err != nil {
		return err
	}
	if err := c.validateWebSearch(); err != nil {
		return err
	}
	if err := c.ValidateSleep(); err != nil {
		return err
	}
	if err := c.ValidateRouter(); err != nil {
		return err
	}

	return nil
}

// ConfigTemplateContent is the default annotated template written by WriteTemplate.
const ConfigTemplateContent = `# Bob Agent Configuration
# Permissions: 0600 (chmod 600 ~/.config/bob/config.yaml)

llm:
  api_key: "" # Required for non-loopback remote origins; may be empty for keyless loopback endpoints (127.0.0.1, localhost, ::1)
  # base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  model: "gemini-3.8-flash"
  # adapter_id: "" # Optional operator-asserted LoRA/adapter label recorded in diagnostics and trajectory telemetry
  # request_timeout: "10m" # LLM API end-to-end request timeout (default: 10m)
  # first_byte_timeout: "1m" # LLM API initial response header timeout (default: 1m)
  # retry_on_timeout: true # Allow one retry after a response header timeout
  # max_tokens: 0 # Optional per-turn completion limit (0 leaves provider default)
  # reasoning_budget_tokens: 0 # Optional per-call thinking token budget (unset defaults to 1024 for Qwen4; explicit 0 = unrestricted)
  # reasoning_effort: "" # Optional thinking effort (none, minimal, low, medium, high, xhigh)
  # embedding_model: "" # Legacy fallback; prefer top-level embedding.model below
  # embedding_precision: "bf16" # Legacy fallback; prefer top-level embedding.precision below

# teacher:
#   base_url: "" # Optional Tier 2 teacher OpenAI-compatible base URL (cross-origin never inherits llm.api_key)
#   api_key: "" # Bearer key for teacher.base_url (may inherit same-origin llm.api_key; required for distinct non-loopback origins; optional on loopback)
#   model: "" # Teacher model ID (required when teacher is enabled)
#   reasoning_effort: "" # Independent from llm.reasoning_effort (inherits nothing from actor defaults)
#   reasoning_budget_tokens: 0 # Optional per-call thinking budget (explicit 0 suppresses automatic Qwen4 budgeting; unset keeps model default)
#   request_timeout: "10m" # Optional teacher end-to-end request timeout
#   first_byte_timeout: "1m" # Optional teacher initial response header timeout

# router:
#   mode: "off" # "off" (default, Tier 1 only), "explicit" (honor explicit tier overrides), or "auto" (allow bounded single escalation)
#   allow_private: false # Must stay false to prevent sending private/unknown DM, memory, or workspace outputs to Tier 2
#   escalate_on_stall: false # When mode is "auto", also allow confirmed loop-guard stalls to trigger one Tier 2 escalation

# embedding:
#   base_url: "" # Optional dedicated OpenAI-compatible API base URL, excluding /embeddings (e.g. "https://generativelanguage.googleapis.com/v1beta/openai/"; remote cross-origin requires api_key)
#   api_key: "" # Optional Bearer key for embedding.base_url (never falls back to llm.api_key across origins)
#   model: "" # Overrides llm.embedding_model (e.g. "gemini-embedding-2"); "" uses system1/local, "none" disables
#   precision: "bf16" # Overrides llm.embedding_precision for local embeddings (bf16, fp32, int8)

# fsm:
#   compaction_min_iterations: 10
#   compaction_soft_threshold_bytes: 131072
#   compaction_probe_timeout: "5m"
#   compaction_pressure_only: true # Require the soft context threshold for rubric probes

# system1:
#   base_url: "http://127.0.0.1:8090/v1" # System-1 server (bob-s1 /v1 or external /v1/systemone endpoint; see README.md for OpenRouter/Gemini and Jev/Clef/Kev examples)
#   api_key: "" # Optional Bearer token (isolated from llm.api_key and embedding.api_key)
#   protocol: "bob-s1" # "bob-s1" (local /v1/chat/completions) or "jev" (POST /v1/systemone for Jev, Clef/Clef-Flash, Kev)
#   model: "bob-s1-0.8b" # Required when protocol is "jev"
#   timeout: "30s"
#   max_seq_len: 0 # 0 uses server default (4096; calibration applies at 4096)
#   embedding_dims: 384 # Supported Matryoshka dims: 128, 256, 384 (bob-s1 only)
#   embeddings_enabled: true # Must be false when protocol is "jev"; configure embedding.* instead
#   compaction_enabled: false
#   compaction_defer_threshold: 0 # bob-s1: 0 uses risk_threshold_5pct; jev: 0 uses direct 0.5 threshold; <0 disables deferral
#   loop_guard_mode: "hybrid" # "off", "shadow", "warn", "hybrid", or "enforce"
#   loop_guard_stall_threshold: 0 # 0 uses server risk_threshold_5pct (set explicit threshold for jev warn/enforce); <0 disables semantic-stall gating
#   episodes_enabled: true
#   fallback_on_error: true

web:
  # exa_api_key: "" # Optional Exa web_search provider
  # exa_base_url: "https://api.exa.ai"
  # tavily_api_key: "" # Optional Tavily web_search provider (also enables web_fetch extract mode)
  # tavily_base_url: "https://api.tavily.com"
  # parallel_api_key: "" # Optional Parallel web_search provider
  # parallel_base_url: "https://api.parallel.ai"
  # searxng_url: "" # Optional self-hosted SearXNG JSON instance (e.g. "http://127.0.0.1:8088")
  # web_search_providers: ["exa", "tavily", "parallel", "searxng", "wikipedia"]
  # tavily_quota_cooldown: "30m"
  # tavily_rate_limit_cooldown: "60s"

# data_dir: "~/.local/share/bob"

cli:
  max_iterations: 20

knowledge:
  # max_loaded_memories: 8
  # max_loaded_memory_bytes: 16384
  # max_loaded_skills: 3
  # max_loaded_skill_bytes: 24576
  # default_discovery_limit: 5
  # max_discovery_limit: 10

sandbox:
  default_driver: "bwrap" # "bwrap" or "docker"
  # docker_socket: "/var/run/docker.sock"
  # docker_image: "python:3.12-slim"
  # allowed_network_modes: ["none", "restricted", "full"]
  # default_exec_timeout: "1m"
  # max_exec_timeout: "10m"
  # max_lifetime: "30m"
  # cpu_limit: 1.0
  # memory_limit_mb: 512
  # tasks_max: 1024
  # extra_paths: [] # Additional host directories to mount read-only and prepend to sandbox $PATH
  # auto_toolchains: false # Automatically discover and mount host dev toolchains (mise, pyenv, cargo)

# sleep:
#   enabled: false
#   cron: "0 3 * * *"
#   proposer_model: ""
#   proposer_base_url: ""
#   proposer_api_key: ""
#   proposer_allow_unauthenticated: false # Independent from keyless loopback llm.base_url; controls unauthenticated sleep proposer calls only
#   proposer_allow_cross_origin_private: false
#   max_trajectories_per_chat: 20
#   max_proposer_calls_per_pass: 5
#   max_pending_proposals_per_chat: 5
#   episode_retention_days: 90
#   history_retention_days: 90
#   notify_dm: true
#   chat_timeout: "3m"
`

// WriteTemplate creates a commented default configuration file at path with 0600 permissions,
// refusing to overwrite an existing file.
func WriteTemplate(path string) error {
	expandedPath, err := ExpandPath(path)
	if err != nil {
		return fmt.Errorf("failed to expand template path %s: %w", path, err)
	}

	dir := filepath.Dir(expandedPath)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("failed to create directory %s: %w", dir, err)
	}

	f, err := os.OpenFile(expandedPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		if os.IsExist(err) {
			return fmt.Errorf("refusing to overwrite existing config file: %s", path)
		}
		return fmt.Errorf("failed to create config file %s: %w", path, err)
	}

	var writeErr error
	defer func() {
		if closeErr := f.Close(); closeErr != nil && writeErr == nil {
			writeErr = closeErr
		}
		if writeErr != nil {
			_ = os.Remove(expandedPath)
		}
	}()

	if _, err := io.WriteString(f, ConfigTemplateContent); err != nil {
		writeErr = fmt.Errorf("failed to write template content to %s: %w", path, err)
		return writeErr
	}

	return nil
}
