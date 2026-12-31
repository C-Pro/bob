package config

import (
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"bob/internal/sandbox"
	"bob/internal/scheduler"
)

// DefaultUserAgent is the standard User-Agent header used for outgoing HTTP requests.
const DefaultUserAgent = "Besedka-Bot/1.0"

// DefaultMaxAttachmentSizeBytes is the default maximum size for attachment downloads/uploads (25MB).
const DefaultMaxAttachmentSizeBytes int64 = 25 * 1024 * 1024

// DefaultCompactionProbeTimeout is the timeout for an LLM compaction probe.
const DefaultCompactionProbeTimeout = 5 * time.Minute

// DefaultQwen4ReasoningBudgetTokens is the default per-call thinking token cap applied to Qwen4 models when unset.
const DefaultQwen4ReasoningBudgetTokens = 1024

// System-1 (bob-s1 / external Jev-compatible) inference defaults and bounds.
const (
	SystemOneProtocolBobS1        = "bob-s1"
	SystemOneProtocolJev          = "jev"
	DefaultSystemOneProtocol      = SystemOneProtocolBobS1
	DefaultSystemOneModel         = "bob-s1-0.8b"
	DefaultSystemOneTimeout       = 30 * time.Second
	DefaultSystemOneEmbeddingDims = 384
	DefaultSystemOneLoopGuardMode = "hybrid"
	MinSystemOneMaxSeqLen         = 256
	MaxSystemOneMaxSeqLen         = 262144

	// WebSearchProviderExa is the Exa search provider.
	WebSearchProviderExa = "exa"
	// WebSearchProviderTavily is the Tavily web search provider.
	WebSearchProviderTavily = "tavily"
	// WebSearchProviderParallel is the Parallel search provider.
	WebSearchProviderParallel = "parallel"
	// WebSearchProviderSearXNG is the optional configured SearXNG JSON provider.
	WebSearchProviderSearXNG = "searxng"
	// WebSearchProviderWikipedia is the Wikipedia Action API fallback provider.
	WebSearchProviderWikipedia = "wikipedia"

	// DefaultExaBaseURL is the default base URL for the Exa Search API.
	DefaultExaBaseURL = "https://api.exa.ai"
	// DefaultParallelBaseURL is the default base URL for the Parallel Search API.
	DefaultParallelBaseURL = "https://api.parallel.ai"

	// DefaultTavilyQuotaCooldown is the suspension window after Tavily HTTP 432/433.
	DefaultTavilyQuotaCooldown = 30 * time.Minute
	// DefaultTavilyRateLimitCooldown is the base cooldown after Tavily HTTP 429.
	DefaultTavilyRateLimitCooldown = 60 * time.Second

	// Tiered model router defaults and valid values (Phase 5).
	RouterModeOff      = "off"
	RouterModeExplicit = "explicit"
	RouterModeAuto     = "auto"
	DefaultRouterMode  = RouterModeOff

	TierAuto = "auto"
	Tier1    = "tier1"
	Tier2    = "tier2"

	// Non-parametric Sleep defaults (Phase 2).
	DefaultSleepCron                       = "0 3 * * *"
	DefaultSleepMaxTrajectoriesPerChat     = 20
	DefaultSleepMaxProposerCallsPerPass    = 5
	DefaultSleepMaxPendingProposalsPerChat = 5
	DefaultSleepEpisodeRetentionDays       = 90
	DefaultSleepHistoryRetentionDays       = 90
	DefaultSleepChatTimeout                = 3 * time.Minute
)

// DefaultWebSearchProviders is the default ordered fallback chain for web_search.
var DefaultWebSearchProviders = []string{
	WebSearchProviderExa,
	WebSearchProviderTavily,
	WebSearchProviderParallel,
	WebSearchProviderSearXNG,
	WebSearchProviderWikipedia,
}

// Config holds runtime configuration settings for the agent.
type Config struct {
	BotHandle                          string
	BesedkaURL                         string
	BesedkaAPIKey                      string
	OpenAIAPIKey                       string `json:"-"`
	OpenAIModel                        string
	OpenAIBaseURL                      string
	GeminiAPIKey                       string `json:"-"` // Deprecated: backward-compatible fallback for OpenAIAPIKey
	GeminiModel                        string // Deprecated: backward-compatible fallback for OpenAIModel
	GeminiBaseURL                      string // Deprecated: backward-compatible fallback for OpenAIBaseURL
	LLMRequestTimeout                  time.Duration
	LLMFirstByteTimeout                time.Duration
	LLMRetryOnTimeout                  bool
	LLMMaxTokens                       int
	LLMReasoningBudgetTokens           int
	LLMReasoningBudgetExplicit         bool
	LLMReasoningEffort                 string
	LLMAdapterID                       string
	TeacherBaseURL                     string
	TeacherAPIKey                      string `json:"-"`
	TeacherModel                       string
	TeacherReasoningEffort             string
	TeacherReasoningBudgetTokens       int
	TeacherReasoningBudgetExplicit     bool
	TeacherRequestTimeout              time.Duration
	TeacherFirstByteTimeout            time.Duration
	teacherRequestTimeoutExplicitInv   bool
	teacherFirstByteTimeoutExplicitInv bool
	RouterMode                         string
	RouterAllowPrivate                 bool
	RouterEscalateOnStall              bool
	TownhallMaxParagraphs              int
	DMMaxParagraphs                    int
	MsgRingBufferSize                  int
	TownhallToolMaxIterations          int
	DMToolMaxIterations                int
	FSMRetentionDays                   int
	ExaAPIKey                          string
	ExaBaseURL                         string
	TavilyAPIKey                       string
	TavilyBaseURL                      string
	ParallelAPIKey                     string
	ParallelBaseURL                    string
	SearXNGURL                         string
	WebSearchProviders                 []string
	TavilyQuotaCooldown                time.Duration
	TavilyRateLimitCooldown            time.Duration
	webSearchProvidersExplicit         bool
	tavilyQuotaExplicitInvalid         bool
	tavilyRateExplicitInvalid          bool
	DataDir                            string
	EmbeddingBaseURL                   string
	EmbeddingAPIKey                    string `json:"-"`
	EmbeddingModel                     string
	EmbeddingPrecision                 string
	Secret                             string `json:"-"`
	BackupEncryptionKey                string `json:"-"`
	BackupEncryptionKeyFile            string
	BackupDecryptionKeys               string `json:"-"`
	BackupDecryptionKeysFile           string
	BackupAllowLegacyV1                bool
	BackupAllowLegacyCI                bool
	BackupRequireExisting              bool
	BackupKeyring                      *BackupKeyring `json:"-"`
	S3Endpoint                         string
	S3Region                           string
	S3Bucket                           string
	S3AccessKey                        string
	S3SecretKey                        string
	S3PathStyle                        bool
	S3BackupInterval                   time.Duration
	S3BackupKeep                       int
	S3BackupPrefix                     string
	SandboxEnabled                     bool
	SandboxDrivers                     []string
	SandboxDockerSocket                string
	SandboxAllowedImages               []string
	SandboxRegistryAuth                string
	SandboxAllowedNetworkModes         []string
	SandboxMaxLifetime                 time.Duration
	SandboxDefaultExecTimeout          time.Duration
	SandboxMaxExecTimeout              time.Duration
	SandboxCPULimit                    float64
	SandboxMemoryLimitMB               int
	SandboxTasksMax                    int
	SandboxHostDataDir                 string
	SandboxProxyFwdPath                string
	SandboxAllowRuntimeBuild           *bool
	SchedulerMinRunTimeout             time.Duration
	SchedulerMaxRunTimeout             time.Duration
	SchedulerMinMaxTurns               int
	SchedulerMaxMaxTurns               int
	MaxAttachmentSizeBytes             int64
	KnowledgeMaxLoadedMemories         int
	KnowledgeMaxLoadedMemoryBytes      int
	KnowledgeMaxLoadedSkills           int
	KnowledgeMaxLoadedSkillBytes       int
	KnowledgeDefaultDiscoveryLimit     int
	KnowledgeMaxDiscoveryLimit         int
	KnowledgeReconcileInterval         time.Duration
	CLIMaxIterations                   int
	SandboxDefaultDriver               string
	SandboxDockerImage                 string
	SandboxExtraPaths                  []string
	SandboxAutoToolchains              bool
	TrajectoryEnabled                  bool
	TrajectoryS3Bucket                 string
	TrajectoryS3Prefix                 string
	TrajectoryFlushDelay               time.Duration
	TrajectoryAllowPrivate             bool
	FSMCompactionEnabled               bool
	FSMCompactionMinIterations         int
	FSMCompactionIntervalIterations    int
	FSMCompactionTailIterations        int
	FSMCompactionSoftThresholdBytes    int
	FSMCompactionHardThresholdBytes    int
	FSMCompactionProbeTimeout          time.Duration
	FSMCompactionPressureOnly          bool
	SystemOneBaseURL                   string
	SystemOneAPIKey                    string `json:"-"`
	SystemOneProtocol                  string
	SystemOneModel                     string
	SystemOneTimeout                   time.Duration
	SystemOneMaxSeqLen                 int
	SystemOneEmbeddingDims             int
	SystemOneEmbeddingsEnabled         bool
	SystemOneCompactionEnabled         bool
	SystemOneCompactionDeferThreshold  float64
	SystemOneLoopGuardMode             string
	SystemOneLoopGuardStallThreshold   float64
	SystemOneEpisodesEnabled           bool
	SystemOneFallbackOnError           bool

	systemOneTimeoutExplicitInvalid   bool
	systemOneDimsExplicitInvalid      bool
	systemOneLoopGuardExplicitInvalid bool

	SleepEnabled                         bool
	SleepCron                            string
	SleepProposerModel                   string
	SleepProposerBaseURL                 string
	SleepProposerAPIKey                  string
	SleepProposerAllowUnauthenticated    bool
	SleepProposerAllowCrossOriginPrivate bool
	SleepMaxTrajectoriesPerChat          int
	SleepMaxProposerCallsPerPass         int
	SleepMaxPendingProposalsPerChat      int
	SleepEpisodeRetentionDays            int
	SleepHistoryRetentionDays            int
	SleepNotifyDM                        bool
	SleepChatTimeout                     time.Duration
	AdapterIPCEnabled                    bool
	AdapterIPCSocketPath                 string

	sleepCronExplicitInvalid             bool
	sleepMaxTrajectoriesExplicitInvalid  bool
	sleepMaxProposerCallsExplicitInvalid bool
	sleepMaxPendingExplicitInvalid       bool
	sleepEpisodeRetentionExplicitInvalid bool
	sleepHistoryRetentionExplicitInvalid bool
	sleepChatTimeoutExplicitInvalid      bool
}

// DefaultSandboxAllowedImages defines standard safe container images.
var DefaultSandboxAllowedImages = sandbox.DefaultSandboxAllowedImages

// DefaultSandboxAllowedNetworkModes defines standard safe network modes (full is disabled by default).
var DefaultSandboxAllowedNetworkModes = sandbox.DefaultSandboxAllowedNetworkModes

// S3Enabled reports whether object-storage backup is configured.
func (c *Config) S3Enabled() bool {
	return c.S3Bucket != "" && c.S3Endpoint != ""
}

// TrajectoryBucket returns the resolved S3 bucket for trajectory export.
func (c *Config) TrajectoryBucket() string {
	if c.TrajectoryS3Bucket != "" {
		return c.TrajectoryS3Bucket
	}
	return c.S3Bucket
}

var qwen4ModelPattern = regexp.MustCompile(`(?:^|[^a-z0-9])qwen[-_]?4(?:$|[^a-z0-9])`)

// IsQwen4Model reports whether the given model identifier refers to a Qwen4 model.
func IsQwen4Model(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	return m != "" && qwen4ModelPattern.MatchString(m)
}

// TeacherConfig holds the resolved Tier 2 teacher/fallback configuration.
type TeacherConfig struct {
	Configured              bool
	BaseURL                 string
	Origin                  string
	APIKey                  string `json:"-"`
	Model                   string
	ReasoningEffort         string
	ReasoningBudgetTokens   int
	ReasoningBudgetExplicit bool
	RequestTimeout          time.Duration
	FirstByteTimeout        time.Duration
}

// ValidateReasoningEffort validates an optional reasoning effort tier.
func ValidateReasoningEffort(effort string) error {
	return validateReasoningEffortForKey("LLM_REASONING_EFFORT", effort)
}

func validateReasoningEffortForKey(key, effort string) error {
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "", "none", "minimal", "low", "medium", "high", "xhigh":
		return nil
	default:
		return fmt.Errorf("invalid %s %q: must be one of none, minimal, low, medium, high, xhigh", key, effort)
	}
}

// ValidateRouterMode validates the configured tiered router mode.
func ValidateRouterMode(mode string) error {
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case "", RouterModeOff, RouterModeExplicit, RouterModeAuto:
		return nil
	default:
		return fmt.Errorf("invalid ROUTER_MODE %q: must be one of %s, %s, %s", mode, RouterModeOff, RouterModeExplicit, RouterModeAuto)
	}
}

// ResolveReasoningBudgetTokens computes the effective per-call thinking token cap
// from an explicit/configured budget and the request or default model name.
func ResolveReasoningBudgetTokens(configuredBudget int, explicit bool, requestModel, defaultModel string) int {
	if configuredBudget > 0 || explicit {
		if configuredBudget < 0 {
			return 0
		}
		return configuredBudget
	}
	model := strings.TrimSpace(requestModel)
	if model == "" {
		model = strings.TrimSpace(defaultModel)
	}
	if IsQwen4Model(model) {
		return DefaultQwen4ReasoningBudgetTokens
	}
	return 0
}

// EffectiveLLMReasoningBudgetTokens returns the active per-call reasoning budget
// for the target model, returning 0 when reasoning effort is explicitly "none"
// and applying DefaultQwen4ReasoningBudgetTokens when unset on Qwen4.
func (c *Config) EffectiveLLMReasoningBudgetTokens(model string) int {
	if c == nil || strings.EqualFold(strings.TrimSpace(c.LLMReasoningEffort), "none") {
		return 0
	}
	return ResolveReasoningBudgetTokens(c.LLMReasoningBudgetTokens, c.LLMReasoningBudgetExplicit, model, c.OpenAIModel)
}

// SystemOneEnabled reports whether a System-1 inference endpoint is configured.
func (c *Config) SystemOneEnabled() bool {
	return c != nil && strings.TrimSpace(c.SystemOneBaseURL) != ""
}

// ValidateSystemOneProtocol validates an optional System-1 protocol identifier.
func ValidateSystemOneProtocol(protocol string) error {
	switch strings.ToLower(strings.TrimSpace(protocol)) {
	case "", SystemOneProtocolBobS1, SystemOneProtocolJev:
		return nil
	default:
		return fmt.Errorf("invalid SYSTEM1_PROTOCOL %q: must be bob-s1 or jev", protocol)
	}
}

// NormalizeSystemOneProtocol validates and normalizes a System-1 protocol identifier,
// defaulting empty values to DefaultSystemOneProtocol ("bob-s1").
func NormalizeSystemOneProtocol(protocol string) (string, error) {
	if err := ValidateSystemOneProtocol(protocol); err != nil {
		return "", err
	}
	norm := strings.ToLower(strings.TrimSpace(protocol))
	if norm == "" {
		return DefaultSystemOneProtocol, nil
	}
	return norm, nil
}

// EffectiveSystemOneProtocol returns the normalized System-1 protocol ("bob-s1" or "jev").
func (c *Config) EffectiveSystemOneProtocol() string {
	if c == nil {
		return DefaultSystemOneProtocol
	}
	norm, err := NormalizeSystemOneProtocol(c.SystemOneProtocol)
	if err != nil {
		return DefaultSystemOneProtocol
	}
	return norm
}

// NormalizeSystemOneURLs validates a bob-s1 System-1 base URL and resolves both the
// OpenAI-compatible /v1 API root and the server's /healthz readiness endpoint.
func NormalizeSystemOneURLs(rawURL string) (openAIBaseURL string, healthURL string, err error) {
	return NormalizeSystemOneURLsForProtocol(rawURL, SystemOneProtocolBobS1)
}

// NormalizeSystemOneURLsForProtocol validates a System-1 base URL and resolves the
// effective endpoint URL (and optional /healthz URL for bob-s1) according to protocol.
func NormalizeSystemOneURLsForProtocol(rawURL, protocol string) (apiURLStr string, healthURLStr string, err error) {
	proto, err := NormalizeSystemOneProtocol(protocol)
	if err != nil {
		return "", "", err
	}
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return "", "", errors.New("SYSTEM1_BASE_URL cannot be empty")
	}
	if strings.Contains(trimmed, "#") {
		return "", "", errors.New("invalid URL: fragment is not supported")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", "", errors.New("invalid URL syntax")
	}
	if u.User != nil {
		return "", "", errors.New("invalid URL: userinfo is not supported")
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return "", "", fmt.Errorf("invalid URL scheme %q, must be http or https", u.Scheme)
	}
	if u.Hostname() == "" {
		return "", "", errors.New("URL must specify a hostname")
	}
	if strings.HasSuffix(u.Host, ":") {
		return "", "", errors.New("invalid URL: empty port")
	}
	if rawPort := u.Port(); rawPort != "" {
		portNum, convErr := strconv.Atoi(rawPort)
		if convErr != nil || portNum < 1 || portNum > 65535 {
			return "", "", errors.New("invalid URL: port must be between 1 and 65535")
		}
	}
	if u.ForceQuery || u.RawQuery != "" || u.Fragment != "" {
		return "", "", errors.New("invalid URL: query parameters and fragments are not supported")
	}

	escapedPath := u.EscapedPath()
	trimmedEscaped := strings.TrimRight(escapedPath, "/")

	if proto == SystemOneProtocolJev {
		var decisionEscaped string
		switch {
		case trimmedEscaped == "":
			decisionEscaped = "/v1/systemone"
		case strings.HasSuffix(trimmedEscaped, "/v1/systemone"):
			decisionEscaped = trimmedEscaped
		case strings.HasSuffix(trimmedEscaped, "/v1"):
			decisionEscaped = trimmedEscaped + "/systemone"
		default:
			decisionEscaped = trimmedEscaped + "/v1/systemone"
		}
		decisionPath, unescErr := url.PathUnescape(decisionEscaped)
		if unescErr != nil {
			return "", "", fmt.Errorf("invalid URL path: %w", unescErr)
		}
		decisionURLObj := *u
		decisionURLObj.Path = decisionPath
		decisionURLObj.RawPath = decisionEscaped
		return decisionURLObj.String(), "", nil
	}

	var apiEscaped, healthEscaped string
	switch {
	case trimmedEscaped == "":
		apiEscaped = "/v1"
		healthEscaped = "/healthz"
	case strings.HasSuffix(trimmedEscaped, "/v1"):
		apiEscaped = trimmedEscaped
		healthEscaped = strings.TrimSuffix(trimmedEscaped, "/v1") + "/healthz"
	default:
		apiEscaped = trimmedEscaped + "/v1"
		healthEscaped = trimmedEscaped + "/healthz"
	}

	apiPath, err := url.PathUnescape(apiEscaped)
	if err != nil {
		return "", "", fmt.Errorf("invalid URL path: %w", err)
	}
	healthPath, err := url.PathUnescape(healthEscaped)
	if err != nil {
		return "", "", fmt.Errorf("invalid URL path: %w", err)
	}

	apiURL := *u
	apiURL.Path = apiPath
	apiURL.RawPath = apiEscaped

	healthURLObj := *u
	healthURLObj.Path = healthPath
	healthURLObj.RawPath = healthEscaped

	return apiURL.String(), healthURLObj.String(), nil
}

// SystemOneURLs returns the normalized API URL (and /healthz URL for bob-s1) for System-1.
func (c *Config) SystemOneURLs() (openAIBaseURL string, healthURL string, err error) {
	if c == nil {
		return NormalizeSystemOneURLs("")
	}
	return NormalizeSystemOneURLsForProtocol(c.SystemOneBaseURL, c.SystemOneProtocol)
}

// Defaults returns a Config populated with sensible base defaults.
// Slices and pointers returned are freshly allocated and isolated.
func Defaults() *Config {
	return &Config{
		BotHandle:                         "@bot",
		BesedkaURL:                        "http://127.0.0.1:8080",
		OpenAIModel:                       "gemini-3.8-flash",
		OpenAIBaseURL:                     "https://generativelanguage.googleapis.com/v1beta/openai/",
		GeminiModel:                       "gemini-3.8-flash",
		GeminiBaseURL:                     "https://generativelanguage.googleapis.com/v1beta/openai/",
		LLMRequestTimeout:                 10 * time.Minute,
		LLMFirstByteTimeout:               1 * time.Minute,
		LLMRetryOnTimeout:                 true,
		RouterMode:                        DefaultRouterMode,
		RouterAllowPrivate:                false,
		RouterEscalateOnStall:             false,
		ExaBaseURL:                        DefaultExaBaseURL,
		TavilyBaseURL:                     "https://api.tavily.com",
		ParallelBaseURL:                   DefaultParallelBaseURL,
		SearXNGURL:                        "",
		WebSearchProviders:                append([]string(nil), DefaultWebSearchProviders...),
		TavilyQuotaCooldown:               DefaultTavilyQuotaCooldown,
		TavilyRateLimitCooldown:           DefaultTavilyRateLimitCooldown,
		TownhallMaxParagraphs:             2,
		DMMaxParagraphs:                   10,
		MsgRingBufferSize:                 100,
		TownhallToolMaxIterations:         10,
		DMToolMaxIterations:               20,
		CLIMaxIterations:                  100,
		FSMRetentionDays:                  7,
		DataDir:                           "./data",
		EmbeddingBaseURL:                  "",
		EmbeddingAPIKey:                   "",
		EmbeddingModel:                    "",
		EmbeddingPrecision:                "bf16",
		S3Region:                          "us-east-1",
		S3BackupInterval:                  1 * time.Hour,
		S3BackupKeep:                      7,
		S3BackupPrefix:                    "bob_agent/",
		S3PathStyle:                       true,
		SandboxEnabled:                    true,
		SandboxDefaultDriver:              "bwrap",
		SandboxDrivers:                    []string{"bwrap", "docker"},
		SandboxDockerSocket:               "/var/run/docker.sock",
		SandboxDockerImage:                "python:3.12-slim",
		SandboxAllowedImages:              append([]string(nil), DefaultSandboxAllowedImages...),
		SandboxAllowedNetworkModes:        append([]string(nil), DefaultSandboxAllowedNetworkModes...),
		SandboxMaxLifetime:                30 * time.Minute,
		SandboxDefaultExecTimeout:         1 * time.Minute,
		SandboxMaxExecTimeout:             10 * time.Minute,
		SandboxCPULimit:                   1.0,
		SandboxMemoryLimitMB:              512,
		SandboxTasksMax:                   64,
		SchedulerMinRunTimeout:            1 * time.Minute,
		SchedulerMaxRunTimeout:            1 * time.Hour,
		SchedulerMinMaxTurns:              10,
		SchedulerMaxMaxTurns:              100,
		MaxAttachmentSizeBytes:            DefaultMaxAttachmentSizeBytes,
		KnowledgeMaxLoadedMemories:        8,
		KnowledgeMaxLoadedMemoryBytes:     16384,
		KnowledgeMaxLoadedSkills:          3,
		KnowledgeMaxLoadedSkillBytes:      24576,
		KnowledgeDefaultDiscoveryLimit:    5,
		KnowledgeMaxDiscoveryLimit:        10,
		KnowledgeReconcileInterval:        1 * time.Minute,
		TrajectoryEnabled:                 false,
		TrajectoryS3Bucket:                "",
		TrajectoryS3Prefix:                "trajectories/",
		TrajectoryFlushDelay:              15 * time.Minute,
		TrajectoryAllowPrivate:            false,
		FSMCompactionEnabled:              true,
		FSMCompactionMinIterations:        10,
		FSMCompactionIntervalIterations:   10,
		FSMCompactionTailIterations:       1,
		FSMCompactionSoftThresholdBytes:   131072,
		FSMCompactionHardThresholdBytes:   262144,
		FSMCompactionProbeTimeout:         DefaultCompactionProbeTimeout,
		FSMCompactionPressureOnly:         true,
		SystemOneBaseURL:                  "",
		SystemOneAPIKey:                   "",
		SystemOneProtocol:                 DefaultSystemOneProtocol,
		SystemOneModel:                    DefaultSystemOneModel,
		SystemOneTimeout:                  DefaultSystemOneTimeout,
		SystemOneMaxSeqLen:                0,
		SystemOneEmbeddingDims:            DefaultSystemOneEmbeddingDims,
		SystemOneEmbeddingsEnabled:        true,
		SystemOneCompactionEnabled:        false,
		SystemOneCompactionDeferThreshold: 0,
		SystemOneLoopGuardMode:            DefaultSystemOneLoopGuardMode,
		SystemOneLoopGuardStallThreshold:  0,
		SystemOneEpisodesEnabled:          true,
		SystemOneFallbackOnError:          true,
		SleepEnabled:                      false,
		SleepCron:                         DefaultSleepCron,
		SleepMaxTrajectoriesPerChat:       DefaultSleepMaxTrajectoriesPerChat,
		SleepMaxProposerCallsPerPass:      DefaultSleepMaxProposerCallsPerPass,
		SleepMaxPendingProposalsPerChat:   DefaultSleepMaxPendingProposalsPerChat,
		SleepEpisodeRetentionDays:         DefaultSleepEpisodeRetentionDays,
		SleepHistoryRetentionDays:         DefaultSleepHistoryRetentionDays,
		SleepNotifyDM:                     true,
		SleepChatTimeout:                  DefaultSleepChatTimeout,
	}
}

// LoadFromEnv loads configuration from environment variables (or .env file) with sensible defaults.
func LoadFromEnv() (*Config, error) {
	LoadDotEnv(".env")

	cfg := Defaults()

	defaultBesedkaURL := os.Getenv("BASE_URL")
	if defaultBesedkaURL == "" {
		defaultBesedkaURL = cfg.BesedkaURL
	}
	cfg.BesedkaURL = getEnvOrDefault("BESEDKA_URL", defaultBesedkaURL)
	cfg.BesedkaAPIKey = os.Getenv("BESEDKA_API_KEY")

	apiKey := getEnvOrDefault("OPENAI_API_KEY", os.Getenv("GEMINI_API_KEY"))
	if apiKey != "" {
		cfg.OpenAIAPIKey = apiKey
		cfg.GeminiAPIKey = apiKey
	}

	model := getEnvOrDefault("OPENAI_MODEL", getEnvOrDefault("GEMINI_MODEL", cfg.OpenAIModel))
	cfg.OpenAIModel = model
	cfg.GeminiModel = model

	baseURL := getEnvOrDefault("OPENAI_BASE_URL", getEnvOrDefault("GEMINI_BASE_URL", cfg.OpenAIBaseURL))
	cfg.OpenAIBaseURL = baseURL
	cfg.GeminiBaseURL = baseURL

	cfg.LLMRequestTimeout = getEnvDurationOrDefault("LLM_REQUEST_TIMEOUT", getEnvDurationOrDefault("OPENAI_REQUEST_TIMEOUT", cfg.LLMRequestTimeout))
	cfg.LLMFirstByteTimeout = getEnvDurationOrDefault("LLM_FIRST_BYTE_TIMEOUT", getEnvDurationOrDefault("OPENAI_FIRST_BYTE_TIMEOUT", cfg.LLMFirstByteTimeout))
	llmRetryOnTimeout, err := getEnvBoolOrDefault("LLM_RETRY_ON_TIMEOUT", cfg.LLMRetryOnTimeout)
	if err != nil {
		return nil, err
	}
	cfg.LLMRetryOnTimeout = llmRetryOnTimeout

	if rawBudget, ok := os.LookupEnv("LLM_REASONING_BUDGET_TOKENS"); ok && strings.TrimSpace(rawBudget) != "" {
		cfg.LLMReasoningBudgetExplicit = true
	}
	llmReasoningBudget, err := getEnvNonNegIntStrict("LLM_REASONING_BUDGET_TOKENS", cfg.LLMReasoningBudgetTokens)
	if err != nil {
		return nil, err
	}
	cfg.LLMReasoningBudgetTokens = llmReasoningBudget
	cfg.LLMMaxTokens, err = getEnvNonNegIntStrict("LLM_MAX_TOKENS", 0)
	if err != nil {
		return nil, err
	}
	cfg.LLMReasoningEffort = strings.ToLower(strings.TrimSpace(getEnvOrDefault("LLM_REASONING_EFFORT", cfg.LLMReasoningEffort)))
	if err := ValidateReasoningEffort(cfg.LLMReasoningEffort); err != nil {
		return nil, err
	}
	cfg.LLMAdapterID = strings.TrimSpace(os.Getenv("LLM_ADAPTER_ID"))

	cfg.TeacherBaseURL = strings.TrimSpace(os.Getenv("TEACHER_BASE_URL"))
	cfg.TeacherAPIKey = strings.TrimSpace(os.Getenv("TEACHER_API_KEY"))
	cfg.TeacherModel = strings.TrimSpace(os.Getenv("TEACHER_MODEL"))
	cfg.TeacherReasoningEffort = strings.ToLower(strings.TrimSpace(os.Getenv("TEACHER_REASONING_EFFORT")))
	if err := validateReasoningEffortForKey("TEACHER_REASONING_EFFORT", cfg.TeacherReasoningEffort); err != nil {
		return nil, err
	}
	if rawTeacherBudget, ok := os.LookupEnv("TEACHER_REASONING_BUDGET_TOKENS"); ok && strings.TrimSpace(rawTeacherBudget) != "" {
		cfg.TeacherReasoningBudgetExplicit = true
	}
	teacherBudget, err := getEnvNonNegIntStrict("TEACHER_REASONING_BUDGET_TOKENS", cfg.TeacherReasoningBudgetTokens)
	if err != nil {
		return nil, err
	}
	cfg.TeacherReasoningBudgetTokens = teacherBudget
	teacherReqTimeout, err := getEnvDurationStrict("TEACHER_REQUEST_TIMEOUT", cfg.TeacherRequestTimeout)
	if err != nil {
		return nil, err
	}
	cfg.TeacherRequestTimeout = teacherReqTimeout
	teacherFirstByteTimeout, err := getEnvDurationStrict("TEACHER_FIRST_BYTE_TIMEOUT", cfg.TeacherFirstByteTimeout)
	if err != nil {
		return nil, err
	}
	cfg.TeacherFirstByteTimeout = teacherFirstByteTimeout

	cfg.RouterMode = strings.ToLower(strings.TrimSpace(getEnvOrDefault("ROUTER_MODE", cfg.RouterMode)))
	if err := ValidateRouterMode(cfg.RouterMode); err != nil {
		return nil, err
	}
	routerAllowPrivate, err := getEnvBoolOrDefault("ROUTER_ALLOW_PRIVATE", cfg.RouterAllowPrivate)
	if err != nil {
		return nil, err
	}
	cfg.RouterAllowPrivate = routerAllowPrivate
	routerEscalateOnStall, err := getEnvBoolOrDefault("ROUTER_ESCALATE_ON_STALL", cfg.RouterEscalateOnStall)
	if err != nil {
		return nil, err
	}
	cfg.RouterEscalateOnStall = routerEscalateOnStall

	cfg.BotHandle = getEnvOrDefault("BOT_HANDLE", cfg.BotHandle)
	cfg.ExaAPIKey = strings.TrimSpace(getEnvOrDefault("EXA_API_KEY", ""))
	cfg.ExaBaseURL = strings.TrimSuffix(getEnvOrDefault("EXA_BASE_URL", cfg.ExaBaseURL), "/")
	cfg.TavilyAPIKey = strings.TrimSpace(getEnvOrDefault("TAVILY_API_KEY", ""))
	cfg.TavilyBaseURL = strings.TrimSuffix(getEnvOrDefault("TAVILY_BASE_URL", cfg.TavilyBaseURL), "/")
	cfg.ParallelAPIKey = strings.TrimSpace(getEnvOrDefault("PARALLEL_API_KEY", ""))
	cfg.ParallelBaseURL = strings.TrimSuffix(getEnvOrDefault("PARALLEL_BASE_URL", cfg.ParallelBaseURL), "/")
	cfg.SearXNGURL = strings.TrimSuffix(strings.TrimSpace(os.Getenv("SEARXNG_URL")), "/")

	if rawProviders, ok := os.LookupEnv("WEB_SEARCH_PROVIDERS"); ok {
		cfg.webSearchProvidersExplicit = true
		trimmed := strings.TrimSpace(rawProviders)
		if trimmed == "" {
			cfg.WebSearchProviders = []string{}
		} else {
			parts := strings.Split(trimmed, ",")
			providers := make([]string, 0, len(parts))
			for _, p := range parts {
				providers = append(providers, strings.ToLower(strings.TrimSpace(p)))
			}
			cfg.WebSearchProviders = providers
		}
	}

	tavilyQuotaCooldown, err := getEnvDurationStrict("TAVILY_QUOTA_COOLDOWN", cfg.TavilyQuotaCooldown)
	if err != nil {
		return nil, err
	}
	cfg.TavilyQuotaCooldown = tavilyQuotaCooldown

	tavilyRateLimitCooldown, err := getEnvDurationStrict("TAVILY_RATE_LIMIT_COOLDOWN", cfg.TavilyRateLimitCooldown)
	if err != nil {
		return nil, err
	}
	cfg.TavilyRateLimitCooldown = tavilyRateLimitCooldown

	backupIntervalStr := getEnvOrDefault("S3_BACKUP_INTERVAL", "1h")
	backupInterval, err := time.ParseDuration(backupIntervalStr)
	if err != nil {
		return nil, fmt.Errorf("invalid S3_BACKUP_INTERVAL: %w", err)
	}
	cfg.S3BackupInterval = backupInterval

	cfg.Secret = getEnvOrDefault("SECRET", os.Getenv("AUTH_SECRET"))
	s3Prefix := getEnvOrDefault("S3_BACKUP_PREFIX", cfg.S3BackupPrefix)
	if s3Prefix != "" && !strings.HasSuffix(s3Prefix, "/") {
		s3Prefix = s3Prefix + "/"
	}
	cfg.S3BackupPrefix = s3Prefix

	s3PathStyleStr := getEnvOrDefault("S3_PATH_STYLE", "true")
	cfg.S3PathStyle = s3PathStyleStr == "true" || s3PathStyleStr == "1"

	sandboxEnabled, err := getEnvBoolOrDefault("SANDBOX_ENABLED", cfg.SandboxEnabled)
	if err != nil {
		return nil, err
	}
	cfg.SandboxEnabled = sandboxEnabled

	defaultRuntimeBuild := os.Getenv("ENV") == "development"
	for _, arg := range os.Args {
		if strings.HasPrefix(arg, "-test.") {
			defaultRuntimeBuild = true
			break
		}
	}
	sandboxAllowRuntimeBuild, err := getEnvBoolOrDefault("BOB_ALLOW_RUNTIME_BUILD", defaultRuntimeBuild)
	if err != nil {
		return nil, err
	}
	cfg.SandboxAllowRuntimeBuild = &sandboxAllowRuntimeBuild

	schedMinTimeout, err := getEnvDurationStrict("SCHEDULER_MIN_RUN_TIMEOUT", cfg.SchedulerMinRunTimeout)
	if err != nil {
		return nil, err
	}
	cfg.SchedulerMinRunTimeout = schedMinTimeout

	schedMaxTimeout, err := getEnvDurationStrict("SCHEDULER_MAX_RUN_TIMEOUT", cfg.SchedulerMaxRunTimeout)
	if err != nil {
		return nil, err
	}
	cfg.SchedulerMaxRunTimeout = schedMaxTimeout

	schedMinTurns, err := getEnvIntStrict("SCHEDULER_MIN_MAX_TURNS", cfg.SchedulerMinMaxTurns)
	if err != nil {
		return nil, err
	}
	cfg.SchedulerMinMaxTurns = schedMinTurns

	schedMaxTurns, err := getEnvIntStrict("SCHEDULER_MAX_MAX_TURNS", cfg.SchedulerMaxMaxTurns)
	if err != nil {
		return nil, err
	}
	cfg.SchedulerMaxMaxTurns = schedMaxTurns

	maxAttachmentSizeBytes, err := parseAttachmentSize(os.Getenv("MAX_ATTACHMENT_SIZE"), cfg.MaxAttachmentSizeBytes)
	if err != nil {
		return nil, fmt.Errorf("invalid MAX_ATTACHMENT_SIZE: %w", err)
	}
	cfg.MaxAttachmentSizeBytes = maxAttachmentSizeBytes

	knowledgeMaxMemories, err := getEnvIntStrict("KNOWLEDGE_MAX_LOADED_MEMORIES", cfg.KnowledgeMaxLoadedMemories)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeMaxLoadedMemories = knowledgeMaxMemories

	knowledgeMaxMemoryBytes, err := getEnvIntStrict("KNOWLEDGE_MAX_LOADED_MEMORY_BYTES", cfg.KnowledgeMaxLoadedMemoryBytes)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeMaxLoadedMemoryBytes = knowledgeMaxMemoryBytes

	knowledgeMaxSkills, err := getEnvIntStrict("KNOWLEDGE_MAX_LOADED_SKILLS", cfg.KnowledgeMaxLoadedSkills)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeMaxLoadedSkills = knowledgeMaxSkills

	knowledgeMaxSkillBytes, err := getEnvIntStrict("KNOWLEDGE_MAX_LOADED_SKILL_BYTES", cfg.KnowledgeMaxLoadedSkillBytes)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeMaxLoadedSkillBytes = knowledgeMaxSkillBytes

	knowledgeDefaultLimit, err := getEnvIntStrict("KNOWLEDGE_DEFAULT_DISCOVERY_LIMIT", cfg.KnowledgeDefaultDiscoveryLimit)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeDefaultDiscoveryLimit = knowledgeDefaultLimit

	knowledgeMaxLimit, err := getEnvIntStrict("KNOWLEDGE_MAX_DISCOVERY_LIMIT", cfg.KnowledgeMaxDiscoveryLimit)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeMaxDiscoveryLimit = knowledgeMaxLimit

	knowledgeReconcileInterval, err := getEnvDurationStrict("KNOWLEDGE_RECONCILE_INTERVAL", cfg.KnowledgeReconcileInterval)
	if err != nil {
		return nil, err
	}
	cfg.KnowledgeReconcileInterval = knowledgeReconcileInterval

	cfg.TownhallMaxParagraphs = getEnvIntOrDefault("TOWNHALL_MAX_PARAGRAPHS", cfg.TownhallMaxParagraphs)
	cfg.DMMaxParagraphs = getEnvIntOrDefault("DM_MAX_PARAGRAPHS", cfg.DMMaxParagraphs)
	cfg.MsgRingBufferSize = getEnvIntOrDefault("MSG_RING_BUFFER_SIZE", cfg.MsgRingBufferSize)
	cfg.TownhallToolMaxIterations = getEnvIntOrDefault("TOWNHALL_TOOL_MAX_ITERATIONS", cfg.TownhallToolMaxIterations)
	cfg.DMToolMaxIterations = getEnvIntOrDefault("DM_TOOL_MAX_ITERATIONS", cfg.DMToolMaxIterations)
	cfg.FSMRetentionDays = getEnvIntOrDefault("FSM_RETENTION_DAYS", cfg.FSMRetentionDays)
	cfg.DataDir = getEnvOrDefault("DATA_DIR", cfg.DataDir)
	cfg.EmbeddingBaseURL = strings.TrimSpace(os.Getenv("EMBEDDING_BASE_URL"))
	cfg.EmbeddingAPIKey = strings.TrimSpace(os.Getenv("EMBEDDING_API_KEY"))
	cfg.EmbeddingModel = getEnvOrDefault("EMBEDDING_MODEL", cfg.EmbeddingModel)
	cfg.EmbeddingPrecision = strings.ToLower(getEnvOrDefault("EMBEDDING_PRECISION", cfg.EmbeddingPrecision))

	cfg.S3Endpoint = os.Getenv("S3_ENDPOINT")
	cfg.S3Region = getEnvOrDefault("S3_REGION", cfg.S3Region)
	cfg.S3Bucket = os.Getenv("S3_BUCKET")
	cfg.S3AccessKey = os.Getenv("S3_ACCESS_KEY")
	cfg.S3SecretKey = os.Getenv("S3_SECRET_KEY")
	cfg.S3BackupKeep = getEnvIntOrDefault("S3_BACKUP_KEEP", cfg.S3BackupKeep)

	cfg.BackupEncryptionKey = os.Getenv("BACKUP_ENCRYPTION_KEY")
	cfg.BackupEncryptionKeyFile = strings.TrimSpace(os.Getenv("BACKUP_ENCRYPTION_KEY_FILE"))
	cfg.BackupDecryptionKeys = os.Getenv("BACKUP_DECRYPTION_KEYS")
	cfg.BackupDecryptionKeysFile = strings.TrimSpace(os.Getenv("BACKUP_DECRYPTION_KEYS_FILE"))

	backupAllowLegacyV1, err := getEnvBoolOrDefault("BACKUP_ALLOW_LEGACY_V1", cfg.BackupAllowLegacyV1)
	if err != nil {
		return nil, err
	}
	cfg.BackupAllowLegacyV1 = backupAllowLegacyV1

	backupAllowLegacyCI, err := getEnvBoolOrDefault("BACKUP_ALLOW_LEGACY_CI", cfg.BackupAllowLegacyCI)
	if err != nil {
		return nil, err
	}
	cfg.BackupAllowLegacyCI = backupAllowLegacyCI

	backupRequireExisting, err := getEnvBoolOrDefault("BACKUP_REQUIRE_EXISTING", cfg.BackupRequireExisting)
	if err != nil {
		return nil, err
	}
	cfg.BackupRequireExisting = backupRequireExisting

	trajEnabled, err := getEnvBoolOrDefault("TRAJECTORY_ENABLED", cfg.TrajectoryEnabled)
	if err != nil {
		return nil, err
	}
	cfg.TrajectoryEnabled = trajEnabled

	cfg.TrajectoryS3Bucket = getEnvOrDefault("TRAJECTORY_S3_BUCKET", cfg.TrajectoryS3Bucket)
	if cfg.TrajectoryS3Bucket == "" {
		cfg.TrajectoryS3Bucket = cfg.S3Bucket
	}

	trajPrefix := getEnvOrDefault("TRAJECTORY_S3_PREFIX", cfg.TrajectoryS3Prefix)
	if trajPrefix != "" && !strings.HasSuffix(trajPrefix, "/") {
		trajPrefix = trajPrefix + "/"
	}
	cfg.TrajectoryS3Prefix = trajPrefix

	trajFlushDelay, err := getEnvDurationStrict("TRAJECTORY_FLUSH_DELAY", cfg.TrajectoryFlushDelay)
	if err != nil {
		return nil, err
	}
	cfg.TrajectoryFlushDelay = trajFlushDelay

	trajAllowPrivate, err := getEnvBoolOrDefault("TRAJECTORY_ALLOW_PRIVATE", cfg.TrajectoryAllowPrivate)
	if err != nil {
		return nil, err
	}
	cfg.TrajectoryAllowPrivate = trajAllowPrivate

	fsmCompactionEnabled, err := getEnvBoolOrDefault("FSM_COMPACTION_ENABLED", cfg.FSMCompactionEnabled)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionEnabled = fsmCompactionEnabled

	fsmCompactionMinIter, err := getEnvIntStrict("FSM_COMPACTION_MIN_ITERATIONS", cfg.FSMCompactionMinIterations)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionMinIterations = fsmCompactionMinIter

	fsmCompactionIntervalIter, err := getEnvIntStrict("FSM_COMPACTION_INTERVAL_ITERATIONS", cfg.FSMCompactionIntervalIterations)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionIntervalIterations = fsmCompactionIntervalIter

	fsmCompactionTailIter, err := getEnvIntStrict("FSM_COMPACTION_TAIL_ITERATIONS", cfg.FSMCompactionTailIterations)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionTailIterations = fsmCompactionTailIter

	fsmCompactionSoftBytes, err := getEnvIntStrict("FSM_COMPACTION_SOFT_THRESHOLD_BYTES", cfg.FSMCompactionSoftThresholdBytes)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionSoftThresholdBytes = fsmCompactionSoftBytes

	fsmCompactionHardBytes, err := getEnvIntStrict("FSM_COMPACTION_HARD_THRESHOLD_BYTES", cfg.FSMCompactionHardThresholdBytes)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionHardThresholdBytes = fsmCompactionHardBytes

	fsmCompactionProbeTimeout, err := getEnvDurationStrict("FSM_COMPACTION_PROBE_TIMEOUT", cfg.FSMCompactionProbeTimeout)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionProbeTimeout = fsmCompactionProbeTimeout

	fsmCompactionPressureOnly, err := getEnvBoolOrDefault("FSM_COMPACTION_PRESSURE_ONLY", cfg.FSMCompactionPressureOnly)
	if err != nil {
		return nil, err
	}
	cfg.FSMCompactionPressureOnly = fsmCompactionPressureOnly

	cfg.SystemOneBaseURL = strings.TrimSpace(os.Getenv("SYSTEM1_BASE_URL"))
	cfg.SystemOneAPIKey = strings.TrimSpace(os.Getenv("SYSTEM1_API_KEY"))
	cfg.SystemOneProtocol = strings.ToLower(strings.TrimSpace(getEnvOrDefault("SYSTEM1_PROTOCOL", cfg.SystemOneProtocol)))
	if rawModel, hasModel := os.LookupEnv("SYSTEM1_MODEL"); cfg.SystemOneProtocol == SystemOneProtocolJev && (!hasModel || strings.TrimSpace(rawModel) == "") {
		cfg.SystemOneModel = ""
	} else {
		cfg.SystemOneModel = getEnvOrDefault("SYSTEM1_MODEL", cfg.SystemOneModel)
	}

	sys1Timeout, err := getEnvDurationStrict("SYSTEM1_TIMEOUT", cfg.SystemOneTimeout)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneTimeout = sys1Timeout

	sys1MaxSeqLen, err := getEnvNonNegIntStrict("SYSTEM1_MAX_SEQ_LEN", cfg.SystemOneMaxSeqLen)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneMaxSeqLen = sys1MaxSeqLen

	sys1Dims, err := getEnvIntStrict("SYSTEM1_EMBEDDING_DIMS", cfg.SystemOneEmbeddingDims)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneEmbeddingDims = sys1Dims

	defaultSys1Embeddings := cfg.SystemOneEmbeddingsEnabled
	if cfg.SystemOneProtocol == SystemOneProtocolJev {
		if rawEmb, hasEmb := os.LookupEnv("SYSTEM1_EMBEDDINGS_ENABLED"); !hasEmb || strings.TrimSpace(rawEmb) == "" {
			defaultSys1Embeddings = false
		}
	}
	sys1EmbeddingsEnabled, err := getEnvBoolOrDefault("SYSTEM1_EMBEDDINGS_ENABLED", defaultSys1Embeddings)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneEmbeddingsEnabled = sys1EmbeddingsEnabled

	sys1CompactionEnabled, err := getEnvBoolOrDefault("SYSTEM1_COMPACTION_ENABLED", cfg.SystemOneCompactionEnabled)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneCompactionEnabled = sys1CompactionEnabled

	sys1DeferThreshold, err := getEnvFloatStrict("SYSTEM1_COMPACTION_DEFER_THRESHOLD", cfg.SystemOneCompactionDeferThreshold)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneCompactionDeferThreshold = sys1DeferThreshold

	cfg.SystemOneLoopGuardMode = strings.ToLower(getEnvOrDefault("SYSTEM1_LOOP_GUARD_MODE", cfg.SystemOneLoopGuardMode))

	sys1LoopStallThreshold, err := getEnvFloatStrict("SYSTEM1_LOOP_GUARD_STALL_THRESHOLD", cfg.SystemOneLoopGuardStallThreshold)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneLoopGuardStallThreshold = sys1LoopStallThreshold

	sys1EpisodesEnabled, err := getEnvBoolOrDefault("SYSTEM1_EPISODES_ENABLED", cfg.SystemOneEpisodesEnabled)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneEpisodesEnabled = sys1EpisodesEnabled

	sys1FallbackOnError, err := getEnvBoolOrDefault("SYSTEM1_FALLBACK_ON_ERROR", cfg.SystemOneFallbackOnError)
	if err != nil {
		return nil, err
	}
	cfg.SystemOneFallbackOnError = sys1FallbackOnError

	sleepEnabled, err := getEnvBoolOrDefault("SLEEP_ENABLED", cfg.SleepEnabled)
	if err != nil {
		return nil, err
	}
	cfg.SleepEnabled = sleepEnabled

	if rawCron, ok := os.LookupEnv("SLEEP_CRON"); ok {
		cfg.SleepCron = strings.TrimSpace(rawCron)
		if cfg.SleepCron == "" {
			cfg.sleepCronExplicitInvalid = true
		}
	}
	cfg.SleepProposerModel = strings.TrimSpace(os.Getenv("SLEEP_PROPOSER_MODEL"))
	cfg.SleepProposerBaseURL = strings.TrimSpace(os.Getenv("SLEEP_PROPOSER_BASE_URL"))
	cfg.SleepProposerAPIKey = strings.TrimSpace(os.Getenv("SLEEP_PROPOSER_API_KEY"))

	sleepAllowUnauth, err := getEnvBoolOrDefault("SLEEP_PROPOSER_ALLOW_UNAUTHENTICATED", cfg.SleepProposerAllowUnauthenticated)
	if err != nil {
		return nil, err
	}
	cfg.SleepProposerAllowUnauthenticated = sleepAllowUnauth

	sleepAllowCrossOriginPriv, err := getEnvBoolOrDefault("SLEEP_PROPOSER_ALLOW_CROSS_ORIGIN_PRIVATE", cfg.SleepProposerAllowCrossOriginPrivate)
	if err != nil {
		return nil, err
	}
	cfg.SleepProposerAllowCrossOriginPrivate = sleepAllowCrossOriginPriv

	sleepMaxTraj, err := getEnvIntStrict("SLEEP_MAX_TRAJECTORIES_PER_CHAT", cfg.SleepMaxTrajectoriesPerChat)
	if err != nil {
		return nil, err
	}
	cfg.SleepMaxTrajectoriesPerChat = sleepMaxTraj

	sleepMaxCalls, err := getEnvIntStrict("SLEEP_MAX_PROPOSER_CALLS_PER_PASS", cfg.SleepMaxProposerCallsPerPass)
	if err != nil {
		return nil, err
	}
	cfg.SleepMaxProposerCallsPerPass = sleepMaxCalls

	sleepMaxPending, err := getEnvIntStrict("SLEEP_MAX_PENDING_PROPOSALS_PER_CHAT", cfg.SleepMaxPendingProposalsPerChat)
	if err != nil {
		return nil, err
	}
	cfg.SleepMaxPendingProposalsPerChat = sleepMaxPending

	sleepRetention, err := getEnvNonNegIntStrict("SLEEP_EPISODE_RETENTION_DAYS", cfg.SleepEpisodeRetentionDays)
	if err != nil {
		return nil, err
	}
	cfg.SleepEpisodeRetentionDays = sleepRetention

	sleepHistoryRetention, err := getEnvNonNegIntStrict("SLEEP_HISTORY_RETENTION_DAYS", cfg.SleepHistoryRetentionDays)
	if err != nil {
		return nil, err
	}
	cfg.SleepHistoryRetentionDays = sleepHistoryRetention

	sleepNotifyDM, err := getEnvBoolOrDefault("SLEEP_NOTIFY_DM", cfg.SleepNotifyDM)
	if err != nil {
		return nil, err
	}
	cfg.SleepNotifyDM = sleepNotifyDM

	sleepChatTimeout, err := getEnvDurationStrict("SLEEP_CHAT_TIMEOUT", cfg.SleepChatTimeout)
	if err != nil {
		return nil, err
	}
	cfg.SleepChatTimeout = sleepChatTimeout

	adapterIPCEnabled, err := getEnvBoolOrDefault("ADAPTER_IPC_ENABLED", cfg.AdapterIPCEnabled)
	if err != nil {
		return nil, err
	}
	cfg.AdapterIPCEnabled = adapterIPCEnabled
	cfg.AdapterIPCSocketPath = strings.TrimSpace(getEnvOrDefault("ADAPTER_IPC_SOCKET", cfg.AdapterIPCSocketPath))

	cfg.SandboxDrivers = getEnvSliceOrDefault("SANDBOX_DRIVERS", cfg.SandboxDrivers)
	cfg.SandboxDockerSocket = getEnvOrDefault("SANDBOX_DOCKER_SOCKET", cfg.SandboxDockerSocket)
	cfg.SandboxAllowedImages = getEnvSliceOrDefault("SANDBOX_ALLOWED_IMAGES", cfg.SandboxAllowedImages)
	cfg.SandboxRegistryAuth = getEnvOrDefault("SANDBOX_REGISTRY_AUTH", cfg.SandboxRegistryAuth)
	cfg.SandboxAllowedNetworkModes = getEnvSliceOrDefault("SANDBOX_ALLOWED_NETWORK_MODES", cfg.SandboxAllowedNetworkModes)
	cfg.SandboxMaxLifetime = getEnvDurationOrDefault("SANDBOX_MAX_LIFETIME", cfg.SandboxMaxLifetime)
	cfg.SandboxDefaultExecTimeout = getEnvDurationOrDefault("SANDBOX_DEFAULT_EXEC_TIMEOUT", cfg.SandboxDefaultExecTimeout)
	cfg.SandboxMaxExecTimeout = getEnvDurationOrDefault("SANDBOX_MAX_EXEC_TIMEOUT", cfg.SandboxMaxExecTimeout)
	cfg.SandboxCPULimit = getEnvFloatOrDefault("SANDBOX_CPU_LIMIT", cfg.SandboxCPULimit)
	cfg.SandboxMemoryLimitMB = getEnvIntOrDefault("SANDBOX_MEMORY_LIMIT_MB", cfg.SandboxMemoryLimitMB)
	if val := os.Getenv("BOB_SANDBOX_TASKS_MAX"); strings.TrimSpace(val) != "" {
		cfg.SandboxTasksMax = getEnvIntOrDefault("BOB_SANDBOX_TASKS_MAX", cfg.SandboxTasksMax)
	} else if val := os.Getenv("SANDBOX_TASKS_MAX"); strings.TrimSpace(val) != "" {
		cfg.SandboxTasksMax = getEnvIntOrDefault("SANDBOX_TASKS_MAX", cfg.SandboxTasksMax)
	}
	cfg.SandboxHostDataDir = getEnvOrDefault("SANDBOX_HOST_DATA_DIR", cfg.SandboxHostDataDir)
	cfg.SandboxProxyFwdPath = getEnvOrDefault("SANDBOX_PROXY_FWD_PATH", cfg.SandboxProxyFwdPath)

	if val := os.Getenv("BOB_SANDBOX_EXTRA_PATHS"); strings.TrimSpace(val) != "" {
		cfg.SandboxExtraPaths = parsePathList(val)
	} else if val := os.Getenv("SANDBOX_EXTRA_PATHS"); strings.TrimSpace(val) != "" {
		cfg.SandboxExtraPaths = parsePathList(val)
	}

	if val := os.Getenv("BOB_SANDBOX_AUTO_TOOLCHAINS"); strings.TrimSpace(val) != "" {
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

	if cfg.SandboxHostDataDir != "" {
		cfg.SandboxHostDataDir = filepath.Clean(cfg.SandboxHostDataDir)
	}

	// Normalize bot handle to ensure it starts with @
	if !strings.HasPrefix(cfg.BotHandle, "@") {
		cfg.BotHandle = "@" + cfg.BotHandle
	}

	// Avoid IPv6 loopback connection reset issues in containerized environments by normalizing localhost to 127.0.0.1
	if strings.Contains(cfg.BesedkaURL, "localhost") {
		cfg.BesedkaURL = strings.ReplaceAll(cfg.BesedkaURL, "localhost", "127.0.0.1")
	}

	// Normalize base URLs to ensure trailing slash
	if cfg.OpenAIBaseURL != "" && !strings.HasSuffix(cfg.OpenAIBaseURL, "/") {
		cfg.OpenAIBaseURL = cfg.OpenAIBaseURL + "/"
	}
	cfg.GeminiBaseURL = cfg.OpenAIBaseURL
	if cfg.TeacherBaseURL != "" && !strings.HasSuffix(cfg.TeacherBaseURL, "/") {
		cfg.TeacherBaseURL = cfg.TeacherBaseURL + "/"
	}

	return cfg, nil
}

// DBPath returns the joined path to a SQLite database file inside DataDir.
func (c *Config) DBPath(filename string) string {
	return filepath.Join(c.DataDir, filename)
}

// SandboxConfig derives a sandbox.Config from the application Config.
func (c *Config) SandboxConfig() sandbox.Config {
	return sandbox.Config{
		Enabled:             c.SandboxEnabled,
		Drivers:             c.SandboxDrivers,
		DockerSocket:        c.SandboxDockerSocket,
		AllowedImages:       c.SandboxAllowedImages,
		RegistryAuth:        c.SandboxRegistryAuth,
		AllowedNetworkModes: c.SandboxAllowedNetworkModes,
		MaxLifetime:         c.SandboxMaxLifetime,
		DefaultExecTimeout:  c.SandboxDefaultExecTimeout,
		MaxExecTimeout:      c.SandboxMaxExecTimeout,
		CPULimit:            c.SandboxCPULimit,
		MemoryLimitMB:       c.SandboxMemoryLimitMB,
		TasksMax:            c.SandboxTasksMax,
		DataDir:             c.DataDir,
		HostDataDir:         c.SandboxHostDataDir,
		ProxyFwdPath:        c.SandboxProxyFwdPath,
		AllowRuntimeBuild:   c.SandboxAllowRuntimeBuild,
		ExtraPaths:          append([]string(nil), c.SandboxExtraPaths...),
		AutoToolchains:      c.SandboxAutoToolchains,
	}
}

// Validate checks required fields for runtime readiness.
func (c *Config) Validate(requireAPIKey bool) error {
	if requireAPIKey {
		if !c.PrimaryLLMConfigured() {
			return errors.New("OPENAI_API_KEY (or GEMINI_API_KEY) is required unless primary base URL is loopback")
		}
		if strings.TrimSpace(c.OpenAIModel) == "" && strings.TrimSpace(c.GeminiModel) == "" {
			return errors.New("OPENAI_MODEL (or GEMINI_MODEL) cannot be empty")
		}
	}
	if strings.TrimSpace(c.BesedkaURL) != "" {
		if err := validateURL(c.BesedkaURL); err != nil {
			return fmt.Errorf("invalid BESEDKA_URL: %w", err)
		}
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
		return fmt.Errorf("invalid LLM_MAX_TOKENS: %d", c.LLMMaxTokens)
	}
	if c.LLMReasoningBudgetTokens < 0 {
		return fmt.Errorf("invalid LLM_REASONING_BUDGET_TOKENS: %d", c.LLMReasoningBudgetTokens)
	}
	c.LLMReasoningEffort = strings.ToLower(strings.TrimSpace(c.LLMReasoningEffort))
	if err := ValidateReasoningEffort(c.LLMReasoningEffort); err != nil {
		return err
	}
	if c.TownhallMaxParagraphs <= 0 {
		return fmt.Errorf("invalid TOWNHALL_MAX_PARAGRAPHS: %d", c.TownhallMaxParagraphs)
	}
	if c.DMMaxParagraphs <= 0 {
		return fmt.Errorf("invalid DM_MAX_PARAGRAPHS: %d", c.DMMaxParagraphs)
	}
	if c.MsgRingBufferSize <= 0 {
		return fmt.Errorf("invalid MSG_RING_BUFFER_SIZE: %d", c.MsgRingBufferSize)
	}
	if c.TownhallToolMaxIterations <= 0 {
		c.TownhallToolMaxIterations = 10
	}
	if c.DMToolMaxIterations <= 0 {
		c.DMToolMaxIterations = 20
	}
	if c.FSMRetentionDays <= 0 {
		c.FSMRetentionDays = 7
	}
	if c.SchedulerMinRunTimeout <= 0 {
		c.SchedulerMinRunTimeout = 1 * time.Minute
	}
	if c.SchedulerMaxRunTimeout <= 0 {
		c.SchedulerMaxRunTimeout = 1 * time.Hour
	}
	if c.SchedulerMaxRunTimeout < c.SchedulerMinRunTimeout {
		return fmt.Errorf("SCHEDULER_MAX_RUN_TIMEOUT (%v) cannot be less than SCHEDULER_MIN_RUN_TIMEOUT (%v)", c.SchedulerMaxRunTimeout, c.SchedulerMinRunTimeout)
	}
	if c.SchedulerMinMaxTurns <= 0 {
		c.SchedulerMinMaxTurns = 10
	}
	if c.SchedulerMaxMaxTurns <= 0 {
		c.SchedulerMaxMaxTurns = 100
	}
	if c.SchedulerMaxMaxTurns < c.SchedulerMinMaxTurns {
		return fmt.Errorf("SCHEDULER_MAX_MAX_TURNS (%d) cannot be less than SCHEDULER_MIN_MAX_TURNS (%d)", c.SchedulerMaxMaxTurns, c.SchedulerMinMaxTurns)
	}
	if c.MaxAttachmentSizeBytes <= 0 {
		c.MaxAttachmentSizeBytes = DefaultMaxAttachmentSizeBytes
	}
	if c.KnowledgeMaxLoadedMemories <= 0 {
		c.KnowledgeMaxLoadedMemories = 8
	}
	if c.KnowledgeMaxLoadedMemoryBytes <= 0 {
		c.KnowledgeMaxLoadedMemoryBytes = 16384
	}
	if c.KnowledgeMaxLoadedSkills <= 0 {
		c.KnowledgeMaxLoadedSkills = 3
	}
	if c.KnowledgeMaxLoadedSkillBytes <= 0 {
		c.KnowledgeMaxLoadedSkillBytes = 24576
	}
	if c.KnowledgeDefaultDiscoveryLimit <= 0 {
		c.KnowledgeDefaultDiscoveryLimit = 5
	}
	if c.KnowledgeMaxDiscoveryLimit <= 0 {
		c.KnowledgeMaxDiscoveryLimit = 10
	}
	if c.KnowledgeMaxDiscoveryLimit < c.KnowledgeDefaultDiscoveryLimit {
		return fmt.Errorf("KNOWLEDGE_MAX_DISCOVERY_LIMIT (%d) cannot be less than KNOWLEDGE_DEFAULT_DISCOVERY_LIMIT (%d)", c.KnowledgeMaxDiscoveryLimit, c.KnowledgeDefaultDiscoveryLimit)
	}
	if c.KnowledgeReconcileInterval <= 0 {
		c.KnowledgeReconcileInterval = 1 * time.Minute
	}
	if c.FSMCompactionMinIterations <= 0 {
		c.FSMCompactionMinIterations = 10
	}
	if c.FSMCompactionIntervalIterations <= 0 {
		c.FSMCompactionIntervalIterations = 10
	}
	if c.FSMCompactionTailIterations <= 0 {
		c.FSMCompactionTailIterations = 1
	}
	if c.FSMCompactionSoftThresholdBytes <= 0 {
		c.FSMCompactionSoftThresholdBytes = 131072
	}
	if c.FSMCompactionHardThresholdBytes <= 0 {
		c.FSMCompactionHardThresholdBytes = 262144
	}
	if c.FSMCompactionHardThresholdBytes < c.FSMCompactionSoftThresholdBytes {
		return fmt.Errorf("FSM_COMPACTION_HARD_THRESHOLD_BYTES (%d) cannot be less than FSM_COMPACTION_SOFT_THRESHOLD_BYTES (%d)", c.FSMCompactionHardThresholdBytes, c.FSMCompactionSoftThresholdBytes)
	}
	if err := c.validateCompactionProbeTimeout(); err != nil {
		return err
	}
	if c.S3Bucket != "" && c.S3Endpoint == "" {
		return errors.New("S3_BUCKET and S3_ENDPOINT must be set together")
	}
	if c.S3Bucket == "" && (!c.TrajectoryEnabled || c.TrajectoryBucket() == "") && c.S3Endpoint != "" {
		return errors.New("S3_BUCKET and S3_ENDPOINT must be set together")
	}
	if err := c.ValidateBackupEncryption(); err != nil {
		return err
	}
	if c.S3Enabled() {
		if strings.TrimSpace(c.S3AccessKey) == "" || strings.TrimSpace(c.S3SecretKey) == "" {
			return errors.New("S3_ACCESS_KEY and S3_SECRET_KEY are required when S3 backup is enabled")
		}
		if c.S3BackupInterval <= 0 {
			return errors.New("S3_BACKUP_INTERVAL must be greater than 0")
		}
		if c.S3BackupKeep <= 0 || c.S3BackupKeep > MaxBackupKeep {
			return fmt.Errorf("S3_BACKUP_KEEP must be between 1 and %d", MaxBackupKeep)
		}
	}
	if c.TrajectoryEnabled {
		bucket := c.TrajectoryBucket()
		if strings.TrimSpace(bucket) == "" {
			return errors.New("TRAJECTORY_S3_BUCKET (or S3_BUCKET) is required when TRAJECTORY_ENABLED is true")
		}
		if strings.TrimSpace(c.S3Endpoint) == "" {
			return errors.New("S3_ENDPOINT is required when TRAJECTORY_ENABLED is true")
		}
		if strings.TrimSpace(c.S3AccessKey) == "" || strings.TrimSpace(c.S3SecretKey) == "" {
			return errors.New("S3_ACCESS_KEY and S3_SECRET_KEY are required when TRAJECTORY_ENABLED is true")
		}
		if c.TrajectoryFlushDelay <= 0 {
			return errors.New("TRAJECTORY_FLUSH_DELAY must be greater than 0")
		}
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
	sbxCfg := c.SandboxConfig()
	if err := sbxCfg.Validate(); err != nil {
		return err
	}
	return nil
}

func (c *Config) validateCompactionProbeTimeout() error {
	if c.FSMCompactionProbeTimeout < 0 {
		return fmt.Errorf("invalid FSM compaction probe timeout: %v", c.FSMCompactionProbeTimeout)
	}
	if c.FSMCompactionProbeTimeout == 0 {
		c.FSMCompactionProbeTimeout = DefaultCompactionProbeTimeout
	}
	return nil
}

func (c *Config) primaryLLMBaseURL() string {
	if c == nil {
		return ""
	}
	if baseURL := strings.TrimSpace(c.OpenAIBaseURL); baseURL != "" {
		return baseURL
	}
	return strings.TrimSpace(c.GeminiBaseURL)
}

func (c *Config) primaryLLMAPIKey() string {
	if c == nil {
		return ""
	}
	if apiKey := strings.TrimSpace(c.OpenAIAPIKey); apiKey != "" {
		return apiKey
	}
	return strings.TrimSpace(c.GeminiAPIKey)
}

// PrimaryLLMConfigured reports whether the primary actor endpoint has credentials
// or explicitly targets a loopback URL (allowing keyless local inference).
func (c *Config) PrimaryLLMConfigured() bool {
	if c == nil {
		return false
	}
	if c.primaryLLMAPIKey() != "" {
		return true
	}
	return IsLoopbackURL(c.primaryLLMBaseURL())
}

// TeacherConfigured reports whether any Tier 2 teacher configuration field is set.
func (c *Config) TeacherConfigured() bool {
	if c == nil {
		return false
	}
	return strings.TrimSpace(c.TeacherBaseURL) != "" ||
		strings.TrimSpace(c.TeacherAPIKey) != "" ||
		strings.TrimSpace(c.TeacherModel) != ""
}

// EffectiveTeacherConfig resolves and validates Tier 2 teacher settings while enforcing
// SameOrigin cross-origin credential isolation and loopback keyless allowance.
func (c *Config) EffectiveTeacherConfig() (TeacherConfig, error) {
	if c == nil {
		return TeacherConfig{}, errors.New("configuration is required")
	}
	if c.teacherRequestTimeoutExplicitInv || c.TeacherRequestTimeout < 0 {
		return TeacherConfig{}, fmt.Errorf("invalid TEACHER_REQUEST_TIMEOUT: %v", c.TeacherRequestTimeout)
	}
	if c.teacherFirstByteTimeoutExplicitInv || c.TeacherFirstByteTimeout < 0 {
		return TeacherConfig{}, fmt.Errorf("invalid TEACHER_FIRST_BYTE_TIMEOUT: %v", c.TeacherFirstByteTimeout)
	}
	if c.TeacherReasoningBudgetTokens < 0 {
		return TeacherConfig{}, fmt.Errorf("invalid TEACHER_REASONING_BUDGET_TOKENS: %d", c.TeacherReasoningBudgetTokens)
	}
	effort := strings.ToLower(strings.TrimSpace(c.TeacherReasoningEffort))
	if err := validateReasoningEffortForKey("TEACHER_REASONING_EFFORT", effort); err != nil {
		return TeacherConfig{}, err
	}

	if !c.TeacherConfigured() {
		return TeacherConfig{Configured: false}, nil
	}

	model := strings.TrimSpace(c.TeacherModel)
	if model == "" {
		return TeacherConfig{}, errors.New("TEACHER_MODEL (teacher.model) is required when teacher is configured")
	}

	primaryBase := c.primaryLLMBaseURL()
	primaryKey := c.primaryLLMAPIKey()
	teacherBase := strings.TrimSpace(c.TeacherBaseURL)
	teacherKey := strings.TrimSpace(c.TeacherAPIKey)

	effectiveBase := teacherBase
	if effectiveBase == "" {
		effectiveBase = primaryBase
	}
	if err := validateStrictEndpointURL(effectiveBase); err != nil {
		return TeacherConfig{}, fmt.Errorf("invalid TEACHER_BASE_URL: %w", err)
	}
	origin, err := NormalizeOrigin(effectiveBase)
	if err != nil {
		return TeacherConfig{}, fmt.Errorf("invalid TEACHER_BASE_URL: %w", err)
	}
	if !strings.HasSuffix(effectiveBase, "/") {
		effectiveBase += "/"
	}

	sameOrigin := false
	if teacherBase == "" {
		sameOrigin = primaryBase != ""
	} else if primaryBase != "" {
		same, originErr := SameOrigin(effectiveBase, primaryBase)
		if originErr == nil && same {
			sameOrigin = true
		}
	}

	effectiveKey := teacherKey
	if sameOrigin {
		if effectiveKey == "" {
			effectiveKey = primaryKey
		}
		if effectiveKey == "" && !IsLoopbackURL(effectiveBase) {
			return TeacherConfig{}, errors.New("TEACHER_API_KEY is required when teacher endpoint is non-loopback and primary API key is unset")
		}
	} else if effectiveKey == "" && !IsLoopbackURL(effectiveBase) {
		return TeacherConfig{}, errors.New("TEACHER_API_KEY is required when TEACHER_BASE_URL uses a different remote origin from the primary LLM endpoint")
	}

	reqTimeout := c.TeacherRequestTimeout
	if reqTimeout == 0 {
		reqTimeout = c.LLMRequestTimeout
	}
	if reqTimeout <= 0 {
		reqTimeout = 10 * time.Minute
	}
	fbTimeout := c.TeacherFirstByteTimeout
	if fbTimeout == 0 {
		fbTimeout = c.LLMFirstByteTimeout
	}
	if fbTimeout <= 0 {
		fbTimeout = 1 * time.Minute
	}

	return TeacherConfig{
		Configured:              true,
		BaseURL:                 effectiveBase,
		Origin:                  origin,
		APIKey:                  effectiveKey,
		Model:                   model,
		ReasoningEffort:         effort,
		ReasoningBudgetTokens:   c.TeacherReasoningBudgetTokens,
		ReasoningBudgetExplicit: c.TeacherReasoningBudgetExplicit,
		RequestTimeout:          reqTimeout,
		FirstByteTimeout:        fbTimeout,
	}, nil
}

// BuildTeacherLLMConfig creates an isolated Config clone for constructing the Tier 2 teacher
// *llm.Client, clearing primary actor Gemini* aliases and reasoning defaults.
func (c *Config) BuildTeacherLLMConfig() (*Config, TeacherConfig, error) {
	tc, err := c.EffectiveTeacherConfig()
	if err != nil {
		return nil, TeacherConfig{}, err
	}
	if !tc.Configured {
		return nil, tc, nil
	}
	cloned := *c
	cloned.OpenAIBaseURL = tc.BaseURL
	cloned.OpenAIAPIKey = tc.APIKey
	cloned.OpenAIModel = tc.Model
	cloned.GeminiBaseURL = ""
	cloned.GeminiAPIKey = ""
	cloned.GeminiModel = ""
	cloned.LLMAdapterID = ""
	cloned.LLMReasoningEffort = tc.ReasoningEffort
	cloned.LLMMaxTokens = 0
	cloned.LLMReasoningBudgetTokens = tc.ReasoningBudgetTokens
	cloned.LLMReasoningBudgetExplicit = tc.ReasoningBudgetExplicit
	cloned.LLMRequestTimeout = tc.RequestTimeout
	cloned.LLMFirstByteTimeout = tc.FirstByteTimeout
	return &cloned, tc, nil
}

// ValidateRouter validates router mode and optional Tier 2 teacher configuration.
func (c *Config) ValidateRouter() error {
	if c == nil {
		return nil
	}
	mode := strings.ToLower(strings.TrimSpace(c.RouterMode))
	if mode == "" {
		mode = DefaultRouterMode
	}
	if err := ValidateRouterMode(mode); err != nil {
		return err
	}
	c.RouterMode = mode
	if _, err := c.EffectiveTeacherConfig(); err != nil {
		return err
	}
	return nil
}

// IsLoopbackURL reports whether rawURL is a valid http/https URL targeting a loopback host
// (localhost, 127.0.0.0/8, or ::1) without userinfo.
func IsLoopbackURL(rawURL string) bool {
	trimmed := strings.TrimSpace(rawURL)
	if strings.Contains(trimmed, "#") {
		return false
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return false
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return false
	}
	if u.User != nil {
		return false
	}
	host := strings.TrimSuffix(strings.ToLower(strings.TrimSpace(u.Hostname())), ".")
	if host == "" {
		return false
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// HasActiveEmbeddingModel reports whether EmbeddingModel selects a remote OpenAI-compatible
// embedding model (non-empty and not none/disabled/off).
func (c *Config) HasActiveEmbeddingModel() bool {
	if c == nil {
		return false
	}
	modelSetting := strings.ToLower(strings.TrimSpace(c.EmbeddingModel))
	return modelSetting != "" && modelSetting != "none" && modelSetting != "disabled" && modelSetting != "off"
}

// HasDedicatedEmbeddingEndpoint reports whether an active remote embedding model is routed
// to an explicit EMBEDDING_BASE_URL distinct from the primary LLM base URL.
func (c *Config) HasDedicatedEmbeddingEndpoint() bool {
	if c == nil || !c.HasActiveEmbeddingModel() {
		return false
	}
	embBase := strings.TrimSpace(c.EmbeddingBaseURL)
	if embBase == "" {
		return false
	}
	return strings.TrimRight(embBase, "/") != strings.TrimRight(c.primaryLLMBaseURL(), "/")
}

// EffectiveEmbeddingConfig resolves the effective base URL and API key for OpenAI-compatible
// embedding requests, enforcing cross-origin secret isolation.
func (c *Config) EffectiveEmbeddingConfig() (baseURL, apiKey string, err error) {
	if c == nil {
		return "", "", errors.New("configuration is required")
	}

	primaryBase := c.primaryLLMBaseURL()
	primaryKey := c.primaryLLMAPIKey()
	embBase := strings.TrimSpace(c.EmbeddingBaseURL)
	embKey := strings.TrimSpace(c.EmbeddingAPIKey)

	if embBase == "" {
		apiKey = embKey
		if apiKey == "" {
			apiKey = primaryKey
		}
		return primaryBase, apiKey, nil
	}

	if err := validateEmbeddingBaseURL(embBase); err != nil {
		return "", "", fmt.Errorf("invalid EMBEDDING_BASE_URL: %w", err)
	}

	sameOrigin, originErr := SameOrigin(embBase, primaryBase)
	if originErr == nil && sameOrigin {
		apiKey = embKey
		if apiKey == "" {
			apiKey = primaryKey
		}
		return embBase, apiKey, nil
	}

	if embKey != "" {
		return embBase, embKey, nil
	}
	if IsLoopbackURL(embBase) {
		return embBase, "", nil
	}
	return "", "", errors.New("EMBEDDING_API_KEY is required when EMBEDDING_BASE_URL uses a different remote origin from the primary LLM endpoint")
}

func validateEmbeddingBaseURL(rawURL string) error {
	return validateStrictEndpointURL(rawURL)
}

func validateStrictEndpointURL(rawURL string) error {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return errors.New("URL cannot be empty")
	}
	if strings.Contains(trimmed, "#") {
		return errors.New("URL must not contain fragments")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return errors.New("invalid URL syntax")
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return fmt.Errorf("invalid URL scheme %q, must be http or https", u.Scheme)
	}
	if u.User != nil {
		return errors.New("URL must not contain userinfo")
	}
	if u.ForceQuery || u.RawQuery != "" {
		return errors.New("URL must not contain query parameters")
	}
	if u.Fragment != "" {
		return errors.New("URL must not contain fragments")
	}
	if strings.TrimSpace(u.Hostname()) == "" {
		return errors.New("URL must specify a hostname")
	}
	if strings.HasSuffix(u.Host, ":") {
		return errors.New("URL has empty port")
	}
	if rawPort := u.Port(); rawPort != "" {
		portNum, convErr := strconv.Atoi(rawPort)
		if convErr != nil || portNum < 1 || portNum > 65535 {
			return errors.New("URL port must be between 1 and 65535")
		}
	}
	if _, err := NormalizeOrigin(trimmed); err != nil {
		return err
	}
	return nil
}

func (c *Config) validateEmbedding() error {
	c.EmbeddingBaseURL = strings.TrimSpace(c.EmbeddingBaseURL)
	c.EmbeddingAPIKey = strings.TrimSpace(c.EmbeddingAPIKey)
	c.EmbeddingModel = strings.TrimSpace(c.EmbeddingModel)

	if c.EmbeddingBaseURL != "" {
		if err := validateEmbeddingBaseURL(c.EmbeddingBaseURL); err != nil {
			return fmt.Errorf("invalid EMBEDDING_BASE_URL: %w", err)
		}
	}
	if c.HasActiveEmbeddingModel() {
		if _, _, err := c.EffectiveEmbeddingConfig(); err != nil {
			return err
		}
	}
	return nil
}

func (c *Config) validateSystemOne() error {
	proto, err := NormalizeSystemOneProtocol(c.SystemOneProtocol)
	if err != nil {
		return err
	}
	c.SystemOneProtocol = proto

	if c.systemOneTimeoutExplicitInvalid || c.SystemOneTimeout < 0 {
		return fmt.Errorf("invalid SYSTEM1_TIMEOUT: %v", c.SystemOneTimeout)
	}
	if c.SystemOneMaxSeqLen < 0 || (c.SystemOneMaxSeqLen > 0 && (c.SystemOneMaxSeqLen < MinSystemOneMaxSeqLen || c.SystemOneMaxSeqLen > MaxSystemOneMaxSeqLen)) {
		return fmt.Errorf("invalid SYSTEM1_MAX_SEQ_LEN (%d): must be 0 or in %d..%d", c.SystemOneMaxSeqLen, MinSystemOneMaxSeqLen, MaxSystemOneMaxSeqLen)
	}
	if c.systemOneDimsExplicitInvalid || (c.SystemOneEmbeddingDims != 0 && c.SystemOneEmbeddingDims != 128 && c.SystemOneEmbeddingDims != 256 && c.SystemOneEmbeddingDims != 384) {
		return fmt.Errorf("invalid SYSTEM1_EMBEDDING_DIMS (%d): must be 128, 256, or 384", c.SystemOneEmbeddingDims)
	}
	if math.IsNaN(c.SystemOneCompactionDeferThreshold) || math.IsInf(c.SystemOneCompactionDeferThreshold, 0) || c.SystemOneCompactionDeferThreshold > 1.0 {
		return fmt.Errorf("invalid SYSTEM1_COMPACTION_DEFER_THRESHOLD (%v): must be finite and <= 1.0", c.SystemOneCompactionDeferThreshold)
	}
	mode := strings.ToLower(strings.TrimSpace(c.SystemOneLoopGuardMode))
	if c.systemOneLoopGuardExplicitInvalid || (mode != "" && mode != "off" && mode != "shadow" && mode != "warn" && mode != "hybrid" && mode != "enforce") {
		return fmt.Errorf("invalid SYSTEM1_LOOP_GUARD_MODE %q: must be off, shadow, warn, hybrid, or enforce", c.SystemOneLoopGuardMode)
	}
	c.SystemOneLoopGuardMode = mode
	if math.IsNaN(c.SystemOneLoopGuardStallThreshold) || math.IsInf(c.SystemOneLoopGuardStallThreshold, 0) || c.SystemOneLoopGuardStallThreshold > 1.0 {
		return fmt.Errorf("invalid SYSTEM1_LOOP_GUARD_STALL_THRESHOLD (%v): must be finite and <= 1.0", c.SystemOneLoopGuardStallThreshold)
	}

	if proto == SystemOneProtocolJev {
		if strings.TrimSpace(c.SystemOneModel) == "" {
			return errors.New("SYSTEM1_MODEL is required when SYSTEM1_PROTOCOL=jev")
		}
		c.SystemOneModel = strings.TrimSpace(c.SystemOneModel)
		if c.SystemOneEmbeddingsEnabled {
			return errors.New("SYSTEM1_EMBEDDINGS_ENABLED=true is not supported when SYSTEM1_PROTOCOL=jev; disable it and configure EMBEDDING_* instead")
		}
	}

	if !c.SystemOneEnabled() {
		return nil
	}

	if _, _, err := NormalizeSystemOneURLsForProtocol(c.SystemOneBaseURL, proto); err != nil {
		return fmt.Errorf("invalid SYSTEM1_BASE_URL: %w", err)
	}
	c.SystemOneBaseURL = strings.TrimSpace(c.SystemOneBaseURL)
	if proto != SystemOneProtocolJev {
		if strings.TrimSpace(c.SystemOneModel) == "" {
			c.SystemOneModel = DefaultSystemOneModel
		} else {
			c.SystemOneModel = strings.TrimSpace(c.SystemOneModel)
		}
	}
	if c.SystemOneTimeout == 0 {
		c.SystemOneTimeout = DefaultSystemOneTimeout
	}
	if c.SystemOneEmbeddingDims == 0 {
		c.SystemOneEmbeddingDims = DefaultSystemOneEmbeddingDims
	}
	if c.SystemOneLoopGuardMode == "" {
		c.SystemOneLoopGuardMode = DefaultSystemOneLoopGuardMode
	}
	return nil
}

func (c *Config) validateWebSearch() error {
	if strings.TrimSpace(c.ExaBaseURL) != "" {
		c.ExaBaseURL = strings.TrimSuffix(strings.TrimSpace(c.ExaBaseURL), "/")
		if err := validateURL(c.ExaBaseURL); err != nil {
			return fmt.Errorf("invalid exa_base_url: %w", err)
		}
	}
	if strings.TrimSpace(c.ParallelBaseURL) != "" {
		c.ParallelBaseURL = strings.TrimSuffix(strings.TrimSpace(c.ParallelBaseURL), "/")
		if err := validateURL(c.ParallelBaseURL); err != nil {
			return fmt.Errorf("invalid parallel_base_url: %w", err)
		}
	}
	if strings.TrimSpace(c.SearXNGURL) != "" {
		c.SearXNGURL = strings.TrimSuffix(strings.TrimSpace(c.SearXNGURL), "/")
		if err := validateURL(c.SearXNGURL); err != nil {
			return fmt.Errorf("invalid searxng_url: %w", err)
		}
	}

	if !c.webSearchProvidersExplicit && c.WebSearchProviders == nil {
		c.WebSearchProviders = append([]string(nil), DefaultWebSearchProviders...)
	} else {
		seen := make(map[string]struct{}, len(c.WebSearchProviders))
		normalized := make([]string, 0, len(c.WebSearchProviders))
		for _, raw := range c.WebSearchProviders {
			p := strings.ToLower(strings.TrimSpace(raw))
			switch p {
			case WebSearchProviderExa, WebSearchProviderTavily, WebSearchProviderParallel, WebSearchProviderSearXNG, WebSearchProviderWikipedia:
			default:
				return fmt.Errorf("unknown web_search provider %q: allowed values are exa, tavily, parallel, searxng, wikipedia", raw)
			}
			if _, dup := seen[p]; dup {
				return fmt.Errorf("duplicate web_search provider %q", p)
			}
			seen[p] = struct{}{}
			normalized = append(normalized, p)
		}
		c.WebSearchProviders = normalized
	}

	if c.tavilyQuotaExplicitInvalid || c.TavilyQuotaCooldown < 0 {
		return fmt.Errorf("invalid tavily_quota_cooldown: must be positive, got %v", c.TavilyQuotaCooldown)
	}
	if c.TavilyQuotaCooldown == 0 {
		c.TavilyQuotaCooldown = DefaultTavilyQuotaCooldown
	}

	if c.tavilyRateExplicitInvalid || c.TavilyRateLimitCooldown < 0 {
		return fmt.Errorf("invalid tavily_rate_limit_cooldown: must be positive, got %v", c.TavilyRateLimitCooldown)
	}
	if c.TavilyRateLimitCooldown == 0 {
		c.TavilyRateLimitCooldown = DefaultTavilyRateLimitCooldown
	}

	return nil
}

// NormalizeOrigin extracts and normalizes the scheme://host:port origin of rawURL.
func NormalizeOrigin(rawURL string) (string, error) {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return "", errors.New("URL cannot be empty")
	}
	if strings.Contains(trimmed, "#") {
		return "", errors.New("URL must not contain fragments")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", errors.New("invalid URL syntax")
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return "", fmt.Errorf("invalid URL scheme %q, must be http or https", u.Scheme)
	}
	host := strings.TrimSuffix(strings.ToLower(strings.TrimSpace(u.Hostname())), ".")
	if host == "" {
		return "", errors.New("URL must specify a hostname")
	}
	if ip := net.ParseIP(host); ip != nil {
		host = ip.String()
	}
	if strings.HasSuffix(u.Host, ":") {
		return "", errors.New("URL has empty port")
	}
	port := u.Port()
	if port == "" {
		if scheme == "https" {
			port = "443"
		} else {
			port = "80"
		}
	} else {
		portNum, convErr := strconv.Atoi(port)
		if convErr != nil || portNum < 1 || portNum > 65535 {
			return "", errors.New("URL port must be between 1 and 65535")
		}
		port = strconv.Itoa(portNum)
	}
	return fmt.Sprintf("%s://%s", scheme, net.JoinHostPort(host, port)), nil
}

// SameOrigin reports whether two HTTP(S) URLs share the exact same normalized scheme, host, and effective port.
func SameOrigin(rawA, rawB string) (bool, error) {
	if strings.TrimSpace(rawA) == "" || strings.TrimSpace(rawB) == "" {
		return false, nil
	}
	origA, err := NormalizeOrigin(rawA)
	if err != nil {
		return false, err
	}
	origB, err := NormalizeOrigin(rawB)
	if err != nil {
		return false, err
	}
	return origA == origB, nil
}

// ValidateSleep validates Phase 2 non-parametric sleep configuration and cross-origin proposer credentials.
func (c *Config) ValidateSleep() error {
	if c == nil {
		return errors.New("config is nil")
	}
	if c.sleepCronExplicitInvalid {
		return errors.New("invalid sleep.cron / SLEEP_CRON: cannot be empty")
	}
	if strings.TrimSpace(c.SleepCron) == "" {
		c.SleepCron = DefaultSleepCron
	}
	if _, err := scheduler.ParseCronSchedule(c.SleepCron); err != nil {
		return fmt.Errorf("invalid sleep.cron %q: %w", c.SleepCron, err)
	}

	if c.sleepMaxTrajectoriesExplicitInvalid || c.SleepMaxTrajectoriesPerChat < 0 {
		return fmt.Errorf("invalid sleep.max_trajectories_per_chat: must be >= 1, got %d", c.SleepMaxTrajectoriesPerChat)
	}
	if c.SleepMaxTrajectoriesPerChat == 0 {
		c.SleepMaxTrajectoriesPerChat = DefaultSleepMaxTrajectoriesPerChat
	}

	if c.sleepMaxProposerCallsExplicitInvalid || c.SleepMaxProposerCallsPerPass < 0 {
		return fmt.Errorf("invalid sleep.max_proposer_calls_per_pass: must be >= 1, got %d", c.SleepMaxProposerCallsPerPass)
	}
	if c.SleepMaxProposerCallsPerPass == 0 {
		c.SleepMaxProposerCallsPerPass = DefaultSleepMaxProposerCallsPerPass
	}

	if c.sleepMaxPendingExplicitInvalid || c.SleepMaxPendingProposalsPerChat < 0 {
		return fmt.Errorf("invalid sleep.max_pending_proposals_per_chat: must be >= 1, got %d", c.SleepMaxPendingProposalsPerChat)
	}
	if c.SleepMaxPendingProposalsPerChat == 0 {
		c.SleepMaxPendingProposalsPerChat = DefaultSleepMaxPendingProposalsPerChat
	}

	if c.sleepEpisodeRetentionExplicitInvalid || c.SleepEpisodeRetentionDays < 0 {
		return fmt.Errorf("invalid sleep.episode_retention_days: must be >= 0, got %d", c.SleepEpisodeRetentionDays)
	}

	if c.sleepHistoryRetentionExplicitInvalid || c.SleepHistoryRetentionDays < 0 {
		return fmt.Errorf("invalid sleep.history_retention_days: must be >= 0, got %d", c.SleepHistoryRetentionDays)
	}

	if c.sleepChatTimeoutExplicitInvalid || c.SleepChatTimeout < 0 {
		return fmt.Errorf("invalid sleep.chat_timeout: must be positive, got %v", c.SleepChatTimeout)
	}
	if c.SleepChatTimeout == 0 {
		c.SleepChatTimeout = DefaultSleepChatTimeout
	}

	c.SleepProposerModel = strings.TrimSpace(c.SleepProposerModel)
	c.SleepProposerBaseURL = strings.TrimSpace(c.SleepProposerBaseURL)
	c.SleepProposerAPIKey = strings.TrimSpace(c.SleepProposerAPIKey)

	if c.SleepProposerBaseURL != "" {
		if err := validateURL(c.SleepProposerBaseURL); err != nil {
			return fmt.Errorf("invalid sleep.proposer_base_url: %w", err)
		}
		primaryBaseURL := strings.TrimSpace(c.OpenAIBaseURL)
		if primaryBaseURL == "" {
			primaryBaseURL = strings.TrimSpace(c.GeminiBaseURL)
		}
		sameOrigin, err := SameOrigin(c.SleepProposerBaseURL, primaryBaseURL)
		if err != nil {
			sameOrigin = false
		}
		if !sameOrigin && c.SleepProposerAPIKey == "" && !c.SleepProposerAllowUnauthenticated {
			return errors.New("sleep.proposer_api_key (or sleep.proposer_allow_unauthenticated: true) is required when sleep.proposer_base_url uses a distinct origin from the primary LLM endpoint")
		}
	}

	return nil
}

// SleepProposerOrigin returns the scheme://host:port origin of SleepProposerBaseURL
// without userinfo, path, or query parameters, suitable for safe logging.
func (c *Config) SleepProposerOrigin() string {
	if c == nil {
		return ""
	}
	proposerBaseURL := strings.TrimSpace(c.SleepProposerBaseURL)
	if proposerBaseURL == "" {
		return ""
	}
	origin, err := NormalizeOrigin(proposerBaseURL)
	if err != nil {
		return "[invalid-url]"
	}
	return origin
}

// SleepCrossOriginPrivateBlocked reports whether sleep.proposer_base_url uses a distinct origin
// from the primary LLM endpoint while sleep.proposer_allow_cross_origin_private is false.
func (c *Config) SleepCrossOriginPrivateBlocked() bool {
	if c == nil || c.SleepProposerAllowCrossOriginPrivate {
		return false
	}
	proposerBaseURL := strings.TrimSpace(c.SleepProposerBaseURL)
	if proposerBaseURL == "" {
		return false
	}
	primaryBaseURL := strings.TrimSpace(c.OpenAIBaseURL)
	if primaryBaseURL == "" {
		primaryBaseURL = strings.TrimSpace(c.GeminiBaseURL)
	}
	sameOrigin, err := SameOrigin(proposerBaseURL, primaryBaseURL)
	return err != nil || !sameOrigin
}

// UsableWebSearchProviders returns the ordered subset of configured WebSearchProviders
// that have all required credentials/endpoints present.
func (c *Config) UsableWebSearchProviders() []string {
	if c == nil {
		return nil
	}
	usable := make([]string, 0, len(c.WebSearchProviders))
	for _, raw := range c.WebSearchProviders {
		p := strings.ToLower(strings.TrimSpace(raw))
		switch p {
		case WebSearchProviderExa:
			if strings.TrimSpace(c.ExaAPIKey) != "" {
				usable = append(usable, p)
			}
		case WebSearchProviderTavily:
			if strings.TrimSpace(c.TavilyAPIKey) != "" {
				usable = append(usable, p)
			}
		case WebSearchProviderParallel:
			if strings.TrimSpace(c.ParallelAPIKey) != "" {
				usable = append(usable, p)
			}
		case WebSearchProviderSearXNG:
			if strings.TrimSpace(c.SearXNGURL) != "" {
				usable = append(usable, p)
			}
		case WebSearchProviderWikipedia:
			usable = append(usable, p)
		}
	}
	return usable
}

// ValidateBesedka checks both general runtime configuration and daemon-specific Besedka requirements.
func (c *Config) ValidateBesedka(requireAPIKey ...bool) error {
	reqKey := true
	if len(requireAPIKey) > 0 {
		reqKey = requireAPIKey[0]
	}
	if err := c.Validate(reqKey); err != nil {
		return err
	}
	if strings.TrimSpace(c.BesedkaURL) == "" {
		return errors.New("BESEDKA_URL cannot be empty")
	}
	return nil
}

func validateURL(rawURL string) error {
	u, err := url.ParseRequestURI(rawURL)
	if err != nil {
		return fmt.Errorf("invalid URL: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("invalid URL scheme %q, must be http or https", u.Scheme)
	}
	if u.Host == "" {
		return errors.New("URL must specify a host")
	}
	return nil
}

func getEnvOrDefault(key, defaultValue string) string {
	if val := strings.TrimSpace(os.Getenv(key)); val != "" {
		return val
	}
	return defaultValue
}

func getEnvIntOrDefault(key string, defaultValue int) int {
	if valStr := strings.TrimSpace(os.Getenv(key)); valStr != "" {
		if val, err := strconv.Atoi(valStr); err == nil && val > 0 {
			return val
		}
	}
	return defaultValue
}

func getEnvBoolOrDefault(key string, defaultValue bool) (bool, error) {
	val := strings.TrimSpace(os.Getenv(key))
	if val == "" {
		return defaultValue, nil
	}
	lower := strings.ToLower(val)
	switch lower {
	case "true", "1", "yes", "y", "on", "enable", "enabled":
		return true, nil
	case "false", "0", "no", "n", "off", "disable", "disabled":
		return false, nil
	default:
		return false, fmt.Errorf("invalid boolean value %q for %s: must be true/false, yes/no, on/off, enabled/disabled, 1/0", val, key)
	}
}

func getEnvSliceOrDefault(key string, defaultValue []string) []string {
	if val := strings.TrimSpace(os.Getenv(key)); val != "" {
		parts := strings.Split(val, ",")
		var res []string
		for _, p := range parts {
			if trimmed := strings.TrimSpace(p); trimmed != "" {
				res = append(res, trimmed)
			}
		}
		if len(res) > 0 {
			return res
		}
	}
	return defaultValue
}

func getEnvDurationOrDefault(key string, defaultValue time.Duration) time.Duration {
	if val := strings.TrimSpace(os.Getenv(key)); val != "" {
		if d, err := time.ParseDuration(val); err == nil && d > 0 {
			return d
		}
	}
	return defaultValue
}

func getEnvFloatOrDefault(key string, defaultValue float64) float64 {
	if valStr := strings.TrimSpace(os.Getenv(key)); valStr != "" {
		if val, err := strconv.ParseFloat(valStr, 64); err == nil && val > 0 {
			return val
		}
	}
	return defaultValue
}

func getEnvDurationStrict(key string, defaultValue time.Duration) (time.Duration, error) {
	val := strings.TrimSpace(os.Getenv(key))
	if val == "" {
		return defaultValue, nil
	}
	d, err := time.ParseDuration(val)
	if err != nil || d <= 0 {
		return 0, fmt.Errorf("invalid duration for %s: %q", key, val)
	}
	return d, nil
}

func getEnvIntStrict(key string, defaultValue int) (int, error) {
	val := strings.TrimSpace(os.Getenv(key))
	if val == "" {
		return defaultValue, nil
	}
	i, err := strconv.Atoi(val)
	if err != nil || i <= 0 {
		return 0, fmt.Errorf("invalid integer for %s: %q", key, val)
	}
	return i, nil
}

func getEnvNonNegIntStrict(key string, defaultValue int) (int, error) {
	val := strings.TrimSpace(os.Getenv(key))
	if val == "" {
		return defaultValue, nil
	}
	i, err := strconv.Atoi(val)
	if err != nil || i < 0 {
		return 0, fmt.Errorf("invalid non-negative integer for %s: %q", key, val)
	}
	return i, nil
}

func getEnvFloatStrict(key string, defaultValue float64) (float64, error) {
	val := strings.TrimSpace(os.Getenv(key))
	if val == "" {
		return defaultValue, nil
	}
	f, err := strconv.ParseFloat(val, 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, fmt.Errorf("invalid float for %s: %q", key, val)
	}
	return f, nil
}

func parsePathList(val string) []string {
	var sep string
	if strings.Contains(val, ":") {
		sep = ":"
	} else {
		sep = ","
	}
	var out []string
	for _, p := range strings.Split(val, sep) {
		trimmed := strings.TrimSpace(p)
		if trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

// LoadDotEnv parses a simple .env file and populates environment variables that are not yet set.
// Supports both 'KEY=VAL' and 'export KEY=VAL' syntax, including quoted values.
func LoadDotEnv(filename string) {
	data, err := os.ReadFile(filename)
	if err != nil {
		return
	}
	lines := strings.Split(string(data), "\n")
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") {
			line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
		}
		parts := strings.SplitN(line, "=", 2)
		if len(parts) == 2 {
			key := strings.TrimSpace(parts[0])
			val := strings.TrimSpace(parts[1])
			if len(val) >= 2 && ((strings.HasPrefix(val, `"`) && strings.HasSuffix(val, `"`)) || (strings.HasPrefix(val, `'`) && strings.HasSuffix(val, `'`))) {
				val = val[1 : len(val)-1]
			}
			if _, exists := os.LookupEnv(key); !exists {
				if err := os.Setenv(key, val); err != nil {
					slog.Warn("failed to set environment variable from dot env", "key", key, "err", err)
				}
			}
		}
	}
}

// parseAttachmentSize parses a byte size string like "25MB", "10M", "1024", or returns defaultValue if empty.
func parseAttachmentSize(val string, defaultValue int64) (int64, error) {
	s := strings.TrimSpace(val)
	if s == "" {
		return defaultValue, nil
	}

	var numPart strings.Builder
	var unitPart strings.Builder
	seenUnit := false
	for _, r := range s {
		if !seenUnit && r >= '0' && r <= '9' {
			numPart.WriteRune(r)
		} else {
			seenUnit = true
			unitPart.WriteRune(r)
		}
	}

	if numPart.Len() == 0 {
		return 0, fmt.Errorf("invalid byte size %q: missing numeric value", val)
	}

	base, err := strconv.ParseInt(numPart.String(), 10, 64)
	if err != nil || base <= 0 {
		return 0, fmt.Errorf("invalid byte size %q: value must be a positive integer", val)
	}

	unit := strings.ToUpper(strings.TrimSpace(unitPart.String()))
	var multiplier int64
	switch unit {
	case "", "B":
		multiplier = 1
	case "K", "KB", "KIB":
		multiplier = 1024
	case "M", "MB", "MIB":
		multiplier = 1024 * 1024
	case "G", "GB", "GIB":
		multiplier = 1024 * 1024 * 1024
	default:
		return 0, fmt.Errorf("invalid byte size unit %q in %q", unit, val)
	}

	if multiplier > 1 && base > math.MaxInt64/multiplier {
		return 0, fmt.Errorf("byte size %q causes int64 overflow", val)
	}

	return base * multiplier, nil
}
