package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadFromEnvDefaults(t *testing.T) {
	// Clear relevant env vars
	_ = os.Unsetenv("BOT_HANDLE")
	_ = os.Unsetenv("BESEDKA_URL")
	_ = os.Unsetenv("BESEDKA_API_KEY")
	_ = os.Unsetenv("OPENAI_API_KEY")
	_ = os.Unsetenv("OPENAI_MODEL")
	_ = os.Unsetenv("OPENAI_BASE_URL")
	_ = os.Unsetenv("GEMINI_API_KEY")
	_ = os.Unsetenv("GEMINI_MODEL")
	_ = os.Unsetenv("GEMINI_BASE_URL")
	_ = os.Unsetenv("TOWNHALL_MAX_PARAGRAPHS")
	_ = os.Unsetenv("DM_MAX_PARAGRAPHS")
	_ = os.Unsetenv("MSG_RING_BUFFER_SIZE")
	_ = os.Unsetenv("TOWNHALL_TOOL_MAX_ITERATIONS")
	_ = os.Unsetenv("DM_TOOL_MAX_ITERATIONS")
	_ = os.Unsetenv("FSM_RETENTION_DAYS")
	t.Setenv("LLM_MAX_TOKENS", "")
	_ = os.Unsetenv("LLM_REASONING_BUDGET_TOKENS")
	_ = os.Unsetenv("LLM_REASONING_EFFORT")
	_ = os.Unsetenv("EXA_API_KEY")
	_ = os.Unsetenv("EXA_BASE_URL")
	_ = os.Unsetenv("TAVILY_API_KEY")
	_ = os.Unsetenv("TAVILY_BASE_URL")
	_ = os.Unsetenv("PARALLEL_API_KEY")
	_ = os.Unsetenv("PARALLEL_BASE_URL")
	_ = os.Unsetenv("SEARXNG_URL")
	_ = os.Unsetenv("WEB_SEARCH_PROVIDERS")
	_ = os.Unsetenv("DATA_DIR")
	_ = os.Unsetenv("EMBEDDING_MODEL")
	_ = os.Unsetenv("EMBEDDING_PRECISION")

	_ = os.Unsetenv("SECRET")
	_ = os.Unsetenv("AUTH_SECRET")
	_ = os.Unsetenv("S3_ENDPOINT")
	_ = os.Unsetenv("S3_REGION")
	_ = os.Unsetenv("S3_BUCKET")
	_ = os.Unsetenv("S3_ACCESS_KEY")
	_ = os.Unsetenv("S3_SECRET_KEY")
	_ = os.Unsetenv("S3_PATH_STYLE")
	_ = os.Unsetenv("S3_BACKUP_INTERVAL")
	_ = os.Unsetenv("S3_BACKUP_KEEP")
	_ = os.Unsetenv("S3_BACKUP_PREFIX")
	_ = os.Unsetenv("SANDBOX_ENABLED")
	_ = os.Unsetenv("SANDBOX_DRIVERS")
	_ = os.Unsetenv("SANDBOX_DOCKER_SOCKET")
	_ = os.Unsetenv("SANDBOX_ALLOWED_IMAGES")
	_ = os.Unsetenv("SANDBOX_ALLOWED_NETWORK_MODES")
	_ = os.Unsetenv("SANDBOX_MAX_LIFETIME")
	_ = os.Unsetenv("SANDBOX_DEFAULT_EXEC_TIMEOUT")
	_ = os.Unsetenv("SANDBOX_MAX_EXEC_TIMEOUT")
	_ = os.Unsetenv("SANDBOX_CPU_LIMIT")
	_ = os.Unsetenv("SANDBOX_MEMORY_LIMIT_MB")
	_ = os.Unsetenv("BOB_SANDBOX_TASKS_MAX")
	_ = os.Unsetenv("SANDBOX_TASKS_MAX")
	_ = os.Unsetenv("SANDBOX_HOST_DATA_DIR")
	_ = os.Unsetenv("SCHEDULER_MIN_RUN_TIMEOUT")
	_ = os.Unsetenv("SCHEDULER_MAX_RUN_TIMEOUT")
	_ = os.Unsetenv("SCHEDULER_MIN_MAX_TURNS")
	_ = os.Unsetenv("SCHEDULER_MAX_MAX_TURNS")
	_ = os.Unsetenv("MAX_ATTACHMENT_SIZE")
	_ = os.Unsetenv("KNOWLEDGE_MAX_LOADED_MEMORIES")
	_ = os.Unsetenv("KNOWLEDGE_MAX_LOADED_MEMORY_BYTES")
	_ = os.Unsetenv("KNOWLEDGE_MAX_LOADED_SKILLS")
	_ = os.Unsetenv("KNOWLEDGE_MAX_LOADED_SKILL_BYTES")
	_ = os.Unsetenv("KNOWLEDGE_DEFAULT_DISCOVERY_LIMIT")
	_ = os.Unsetenv("KNOWLEDGE_MAX_DISCOVERY_LIMIT")
	_ = os.Unsetenv("TRAJECTORY_ENABLED")
	_ = os.Unsetenv("TRAJECTORY_S3_BUCKET")
	_ = os.Unsetenv("TRAJECTORY_S3_PREFIX")
	_ = os.Unsetenv("TRAJECTORY_FLUSH_DELAY")
	_ = os.Unsetenv("TRAJECTORY_ALLOW_PRIVATE")
	_ = os.Unsetenv("FSM_COMPACTION_ENABLED")
	_ = os.Unsetenv("FSM_COMPACTION_MIN_ITERATIONS")
	_ = os.Unsetenv("FSM_COMPACTION_INTERVAL_ITERATIONS")
	_ = os.Unsetenv("FSM_COMPACTION_TAIL_ITERATIONS")
	_ = os.Unsetenv("FSM_COMPACTION_SOFT_THRESHOLD_BYTES")
	_ = os.Unsetenv("FSM_COMPACTION_HARD_THRESHOLD_BYTES")
	t.Setenv("LLM_RETRY_ON_TIMEOUT", "")
	t.Setenv("FSM_COMPACTION_PROBE_TIMEOUT", "")
	t.Setenv("FSM_COMPACTION_PRESSURE_ONLY", "")
	_ = os.Unsetenv("SYSTEM1_BASE_URL")
	_ = os.Unsetenv("SYSTEM1_API_KEY")
	_ = os.Unsetenv("SYSTEM1_MODEL")
	_ = os.Unsetenv("SYSTEM1_TIMEOUT")
	_ = os.Unsetenv("SYSTEM1_MAX_SEQ_LEN")
	_ = os.Unsetenv("SYSTEM1_EMBEDDING_DIMS")
	_ = os.Unsetenv("SYSTEM1_EMBEDDINGS_ENABLED")
	_ = os.Unsetenv("SYSTEM1_COMPACTION_ENABLED")
	_ = os.Unsetenv("SYSTEM1_COMPACTION_DEFER_THRESHOLD")
	_ = os.Unsetenv("SYSTEM1_LOOP_GUARD_MODE")
	_ = os.Unsetenv("SYSTEM1_EPISODES_ENABLED")
	_ = os.Unsetenv("SYSTEM1_FALLBACK_ON_ERROR")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, "@bot", cfg.BotHandle)
	assert.Equal(t, "http://127.0.0.1:8080", cfg.BesedkaURL)
	assert.Equal(t, "", cfg.BesedkaAPIKey)
	assert.Equal(t, "", cfg.OpenAIAPIKey)
	assert.Equal(t, "gemini-3.8-flash", cfg.OpenAIModel)
	assert.Equal(t, "gemini-3.8-flash", cfg.GeminiModel)
	assert.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai/", cfg.OpenAIBaseURL)
	assert.True(t, cfg.LLMRetryOnTimeout)
	assert.Zero(t, cfg.LLMMaxTokens)
	assert.Equal(t, 0, cfg.LLMReasoningBudgetTokens)
	assert.Equal(t, "", cfg.ExaAPIKey)
	assert.Equal(t, DefaultExaBaseURL, cfg.ExaBaseURL)
	assert.Equal(t, "", cfg.TavilyAPIKey)
	assert.Equal(t, "https://api.tavily.com", cfg.TavilyBaseURL)
	assert.Equal(t, "", cfg.ParallelAPIKey)
	assert.Equal(t, DefaultParallelBaseURL, cfg.ParallelBaseURL)
	assert.Equal(t, 2, cfg.TownhallMaxParagraphs)
	assert.Equal(t, 10, cfg.DMMaxParagraphs)
	assert.Equal(t, 100, cfg.MsgRingBufferSize)
	assert.Equal(t, 10, cfg.TownhallToolMaxIterations)
	assert.Equal(t, 20, cfg.DMToolMaxIterations)
	assert.Equal(t, 7, cfg.FSMRetentionDays)
	assert.Equal(t, "./data", cfg.DataDir)
	assert.Equal(t, "", cfg.EmbeddingBaseURL)
	assert.Equal(t, "", cfg.EmbeddingAPIKey)
	assert.Equal(t, "", cfg.EmbeddingModel)
	assert.Equal(t, "bf16", cfg.EmbeddingPrecision)
	assert.Equal(t, "data/bob.db", cfg.DBPath("bob.db"))
	assert.False(t, cfg.S3Enabled())
	assert.Equal(t, "bob_agent/", cfg.S3BackupPrefix)
	assert.Equal(t, "us-east-1", cfg.S3Region)
	assert.True(t, cfg.S3PathStyle)
	assert.Equal(t, 7, cfg.S3BackupKeep)
	assert.True(t, cfg.SandboxEnabled)
	assert.Equal(t, []string{"bwrap", "docker"}, cfg.SandboxDrivers)
	assert.Equal(t, "/var/run/docker.sock", cfg.SandboxDockerSocket)
	assert.Equal(t, []string{"alpine:latest", "golang:alpine", "python:3.11-slim", "node:20-slim"}, cfg.SandboxAllowedImages)
	assert.Equal(t, []string{"none", "restricted"}, cfg.SandboxAllowedNetworkModes)
	assert.Equal(t, 30*time.Minute, cfg.SandboxMaxLifetime)
	assert.Equal(t, 1*time.Minute, cfg.SandboxDefaultExecTimeout)
	assert.Equal(t, 10*time.Minute, cfg.SandboxMaxExecTimeout)
	assert.Equal(t, 1.0, cfg.SandboxCPULimit)
	assert.Equal(t, 512, cfg.SandboxMemoryLimitMB)
	assert.Equal(t, 64, cfg.SandboxTasksMax)
	assert.Equal(t, "", cfg.SandboxHostDataDir)
	assert.Equal(t, 1*time.Minute, cfg.SchedulerMinRunTimeout)
	assert.Equal(t, 1*time.Hour, cfg.SchedulerMaxRunTimeout)
	assert.Equal(t, 10, cfg.SchedulerMinMaxTurns)
	assert.Equal(t, 100, cfg.SchedulerMaxMaxTurns)
	assert.Equal(t, int64(25*1024*1024), cfg.MaxAttachmentSizeBytes)
	assert.Equal(t, 8, cfg.KnowledgeMaxLoadedMemories)
	assert.Equal(t, 16384, cfg.KnowledgeMaxLoadedMemoryBytes)
	assert.Equal(t, 3, cfg.KnowledgeMaxLoadedSkills)
	assert.Equal(t, 24576, cfg.KnowledgeMaxLoadedSkillBytes)
	assert.Equal(t, 5, cfg.KnowledgeDefaultDiscoveryLimit)
	assert.Equal(t, 10, cfg.KnowledgeMaxDiscoveryLimit)
	assert.False(t, cfg.TrajectoryEnabled)
	assert.Equal(t, "", cfg.TrajectoryS3Bucket)
	assert.Equal(t, "trajectories/", cfg.TrajectoryS3Prefix)
	assert.Equal(t, 15*time.Minute, cfg.TrajectoryFlushDelay)
	assert.False(t, cfg.TrajectoryAllowPrivate)
	assert.True(t, cfg.FSMCompactionEnabled)
	assert.Equal(t, 10, cfg.FSMCompactionMinIterations)
	assert.Equal(t, 10, cfg.FSMCompactionIntervalIterations)
	assert.Equal(t, 1, cfg.FSMCompactionTailIterations)
	assert.Equal(t, 131072, cfg.FSMCompactionSoftThresholdBytes)
	assert.Equal(t, 262144, cfg.FSMCompactionHardThresholdBytes)
	assert.Equal(t, 5*time.Minute, cfg.FSMCompactionProbeTimeout)
	assert.True(t, cfg.FSMCompactionPressureOnly)
	assert.False(t, cfg.SystemOneEnabled())
	assert.Equal(t, "", cfg.SystemOneBaseURL)
	assert.Equal(t, "", cfg.SystemOneAPIKey)
	assert.Equal(t, DefaultSystemOneProtocol, cfg.SystemOneProtocol)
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
}

func TestLoadFromEnvStandardOpenAI(t *testing.T) {
	_ = os.Unsetenv("GEMINI_API_KEY")
	_ = os.Unsetenv("GEMINI_MODEL")
	_ = os.Unsetenv("GEMINI_BASE_URL")

	t.Setenv("BOT_HANDLE", "assistant")
	t.Setenv("BESEDKA_URL", "http://besedka.local:8080")
	t.Setenv("OPENAI_API_KEY", "sk-openai-test-key")
	t.Setenv("OPENAI_MODEL", "gpt-4o-mini")
	t.Setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
	t.Setenv("TOWNHALL_MAX_PARAGRAPHS", "3")
	t.Setenv("DM_MAX_PARAGRAPHS", "15")
	t.Setenv("MSG_RING_BUFFER_SIZE", "50")
	t.Setenv("TAVILY_API_KEY", "tvly-test-key-12345")
	t.Setenv("TAVILY_BASE_URL", "https://custom.tavily.api/v1")
	t.Setenv("DATA_DIR", "/var/lib/bob")
	t.Setenv("EMBEDDING_MODEL", "gemini-embedding-2")
	t.Setenv("EMBEDDING_PRECISION", "int8")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, "@assistant", cfg.BotHandle)
	assert.Equal(t, "http://besedka.local:8080", cfg.BesedkaURL)
	assert.Equal(t, "sk-openai-test-key", cfg.OpenAIAPIKey)
	assert.Equal(t, "gpt-4o-mini", cfg.OpenAIModel)
	assert.Equal(t, "https://api.openai.com/v1/", cfg.OpenAIBaseURL)
	assert.Equal(t, "tvly-test-key-12345", cfg.TavilyAPIKey)
	assert.Equal(t, "https://custom.tavily.api/v1", cfg.TavilyBaseURL)
	assert.Equal(t, 3, cfg.TownhallMaxParagraphs)
	assert.Equal(t, 15, cfg.DMMaxParagraphs)
	assert.Equal(t, 50, cfg.MsgRingBufferSize)
	assert.Equal(t, "/var/lib/bob", cfg.DataDir)
	assert.Equal(t, "gemini-embedding-2", cfg.EmbeddingModel)
	assert.Equal(t, "int8", cfg.EmbeddingPrecision)
	assert.Equal(t, "/var/lib/bob/custom.db", cfg.DBPath("custom.db"))
}

func TestLoadFromEnvS3(t *testing.T) {
	t.Setenv("SECRET", "custom-secret")
	t.Setenv("S3_ENDPOINT", "http://127.0.0.1:9000")
	t.Setenv("S3_REGION", "eu-central-1")
	t.Setenv("S3_BUCKET", "bob-backups")
	t.Setenv("S3_ACCESS_KEY", "access-123")
	t.Setenv("S3_SECRET_KEY", "secret-456")
	t.Setenv("S3_PATH_STYLE", "false")
	t.Setenv("S3_BACKUP_INTERVAL", "2h")
	t.Setenv("S3_BACKUP_KEEP", "14")
	t.Setenv("S3_BACKUP_PREFIX", "custom_bob")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.True(t, cfg.S3Enabled())
	assert.Equal(t, "custom-secret", cfg.Secret)
	assert.Equal(t, "http://127.0.0.1:9000", cfg.S3Endpoint)
	assert.Equal(t, "eu-central-1", cfg.S3Region)
	assert.Equal(t, "bob-backups", cfg.S3Bucket)
	assert.Equal(t, "access-123", cfg.S3AccessKey)
	assert.Equal(t, "secret-456", cfg.S3SecretKey)
	assert.False(t, cfg.S3PathStyle)
	assert.Equal(t, 2*time.Hour, cfg.S3BackupInterval)
	assert.Equal(t, 14, cfg.S3BackupKeep)
	assert.Equal(t, "custom_bob/", cfg.S3BackupPrefix)
}

func TestLoadFromEnvTrajectory(t *testing.T) {
	t.Setenv("TRAJECTORY_ENABLED", "true")
	t.Setenv("TRAJECTORY_S3_BUCKET", "custom-traj-bucket")
	t.Setenv("TRAJECTORY_S3_PREFIX", "custom-prefix")
	t.Setenv("TRAJECTORY_FLUSH_DELAY", "5m")
	t.Setenv("TRAJECTORY_ALLOW_PRIVATE", "true")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.True(t, cfg.TrajectoryEnabled)
	assert.Equal(t, "custom-traj-bucket", cfg.TrajectoryS3Bucket)
	assert.Equal(t, "custom-traj-bucket", cfg.TrajectoryBucket())
	assert.Equal(t, "custom-prefix/", cfg.TrajectoryS3Prefix)
	assert.Equal(t, 5*time.Minute, cfg.TrajectoryFlushDelay)
	assert.True(t, cfg.TrajectoryAllowPrivate)

	// Fallback to S3_BUCKET when TRAJECTORY_S3_BUCKET is empty
	t.Setenv("S3_BUCKET", "fallback-bucket")
	t.Setenv("TRAJECTORY_S3_BUCKET", "")
	cfgFallback, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, "fallback-bucket", cfgFallback.TrajectoryBucket())
}

func TestTrajectoryValidation(t *testing.T) {
	cfg := Defaults()
	cfg.OpenAIAPIKey = "test-key"
	cfg.OpenAIModel = "test-model"

	// Trajectory disabled: does not require S3 credentials
	cfg.TrajectoryEnabled = false
	assert.NoError(t, cfg.Validate(true))

	// Trajectory enabled: missing bucket
	cfg.TrajectoryEnabled = true
	cfg.TrajectoryS3Bucket = ""
	cfg.S3Bucket = ""
	err := cfg.Validate(true)
	assert.ErrorContains(t, err, "TRAJECTORY_S3_BUCKET (or S3_BUCKET) is required")

	// Missing endpoint
	cfg.TrajectoryS3Bucket = "traj-bucket"
	cfg.S3Endpoint = ""
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "S3_ENDPOINT is required when TRAJECTORY_ENABLED is true")

	// Missing credentials
	cfg.S3Endpoint = "http://127.0.0.1:9000"
	cfg.S3AccessKey = ""
	cfg.S3SecretKey = ""
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "S3_ACCESS_KEY and S3_SECRET_KEY are required")

	// Invalid flush delay
	cfg.S3AccessKey = "access"
	cfg.S3SecretKey = "secret"
	cfg.TrajectoryFlushDelay = 0
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "TRAJECTORY_FLUSH_DELAY must be greater than 0")

	// Valid configuration
	cfg.TrajectoryFlushDelay = 15 * time.Minute
	assert.NoError(t, cfg.Validate(true))
}

func TestLoadFromEnvGeminiFallback(t *testing.T) {
	_ = os.Unsetenv("OPENAI_API_KEY")
	_ = os.Unsetenv("OPENAI_MODEL")
	_ = os.Unsetenv("OPENAI_BASE_URL")

	t.Setenv("BOT_HANDLE", "assistant")
	t.Setenv("BESEDKA_URL", "http://besedka.local:8080")
	t.Setenv("GEMINI_API_KEY", "gemini-legacy-key")
	t.Setenv("GEMINI_MODEL", "gemini-2.5-pro")
	t.Setenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, "gemini-legacy-key", cfg.OpenAIAPIKey)
	assert.Equal(t, "gemini-legacy-key", cfg.GeminiAPIKey)
	assert.Equal(t, "gemini-2.5-pro", cfg.OpenAIModel)
	assert.Equal(t, "gemini-2.5-pro", cfg.GeminiModel)
	assert.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai/", cfg.OpenAIBaseURL)
	assert.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai/", cfg.GeminiBaseURL)
}

func TestConfigValidation(t *testing.T) {
	cfg := &Config{
		BesedkaURL:            "http://localhost:8080",
		TownhallMaxParagraphs: 2,
		DMMaxParagraphs:       10,
		MsgRingBufferSize:     100,
	}

	err := cfg.Validate(true)
	assert.ErrorContains(t, err, "OPENAI_API_KEY (or GEMINI_API_KEY) is required")

	cfg.OpenAIAPIKey = "valid-key"
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "OPENAI_MODEL (or GEMINI_MODEL) cannot be empty")

	cfg.OpenAIModel = "test-model"
	err = cfg.Validate(true)
	assert.NoError(t, err)

	cfg.BesedkaURL = ""
	err = cfg.Validate(false)
	assert.NoError(t, err)

	err = cfg.ValidateBesedka(false)
	assert.ErrorContains(t, err, "BESEDKA_URL cannot be empty")

	cfg.BesedkaURL = "ftp://invalid-scheme"
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "invalid URL scheme")

	cfg.BesedkaURL = "http://localhost:8080"
	cfg.MsgRingBufferSize = 0
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "invalid MSG_RING_BUFFER_SIZE: 0")

	// S3 validation tests
	cfg.MsgRingBufferSize = 100
	cfg.S3Bucket = "my-bucket"
	cfg.S3Endpoint = ""
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "S3_BUCKET and S3_ENDPOINT must be set together")

	cfg.S3Endpoint = "http://localhost:9000"
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "BACKUP_ENCRYPTION_KEY (or BACKUP_ENCRYPTION_KEY_FILE) is required")

	cfg.BackupEncryptionKey = "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE="
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "S3_ACCESS_KEY and S3_SECRET_KEY are required")

	cfg.S3AccessKey = "access"
	cfg.S3SecretKey = "secret"
	cfg.S3BackupInterval = 1 * time.Hour
	cfg.S3BackupKeep = 0
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "S3_BACKUP_KEEP must be between 1 and")

	cfg.S3BackupKeep = MaxBackupKeep + 1
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "S3_BACKUP_KEEP must be between 1 and")

	cfg.S3BackupKeep = 7
	cfg.S3BackupInterval = 0
	err = cfg.Validate(false)
	assert.ErrorContains(t, err, "S3_BACKUP_INTERVAL must be greater than 0")

	cfg.S3BackupInterval = 1 * time.Hour
	err = cfg.Validate(false)
	assert.NoError(t, err)
}

func TestLoadDotEnv(t *testing.T) {
	tempFile, err := os.CreateTemp(t.TempDir(), ".env*")
	require.NoError(t, err)
	defer func() { _ = tempFile.Close() }()

	content := `
# Comment line
PLAIN_KEY=plain_val
export EXPORTED_KEY=exported_val
export DOUBLE_QUOTED="hello world"
export SINGLE_QUOTED='single world'
export PRE_EXISTING=new_val
`
	_, err = tempFile.WriteString(content)
	require.NoError(t, err)

	_ = os.Unsetenv("PLAIN_KEY")
	_ = os.Unsetenv("EXPORTED_KEY")
	_ = os.Unsetenv("DOUBLE_QUOTED")
	_ = os.Unsetenv("SINGLE_QUOTED")
	t.Setenv("PRE_EXISTING", "original_val")

	LoadDotEnv(tempFile.Name())

	assert.Equal(t, "plain_val", os.Getenv("PLAIN_KEY"))
	assert.Equal(t, "exported_val", os.Getenv("EXPORTED_KEY"))
	assert.Equal(t, "hello world", os.Getenv("DOUBLE_QUOTED"))
	assert.Equal(t, "single world", os.Getenv("SINGLE_QUOTED"))
	assert.Equal(t, "original_val", os.Getenv("PRE_EXISTING"))
}

func TestSandboxConfigValidation(t *testing.T) {
	cfg := &Config{
		OpenAIAPIKey:               "test-key",
		OpenAIModel:                "test-model",
		BesedkaURL:                 "http://127.0.0.1:8080",
		TownhallMaxParagraphs:      2,
		DMMaxParagraphs:            10,
		MsgRingBufferSize:          100,
		SandboxEnabled:             true,
		SandboxDrivers:             []string{"bwrap"},
		SandboxAllowedNetworkModes: []string{"none", "restricted"},
		SandboxMaxLifetime:         30 * time.Minute,
		SandboxDefaultExecTimeout:  1 * time.Minute,
		SandboxMaxExecTimeout:      10 * time.Minute,
		SandboxCPULimit:            1.0,
		SandboxMemoryLimitMB:       512,
		SandboxTasksMax:            1024,
	}
	require.NoError(t, cfg.Validate(true))

	// Drivers cannot be empty
	cfg.SandboxDrivers = nil
	err := cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_DRIVERS cannot be empty")
	cfg.SandboxDrivers = []string{"docker"}

	// Allowed network modes cannot be empty
	cfg.SandboxAllowedNetworkModes = nil
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_ALLOWED_NETWORK_MODES cannot be empty")
	cfg.SandboxAllowedNetworkModes = []string{"invalid_mode"}
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "invalid network mode in SANDBOX_ALLOWED_NETWORK_MODES")
	cfg.SandboxAllowedNetworkModes = []string{"none", "restricted"}

	// Max lifetime > 0
	cfg.SandboxMaxLifetime = 0
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_MAX_LIFETIME must be greater than 0")
	cfg.SandboxMaxLifetime = 30 * time.Minute

	// Default exec timeout > 0
	cfg.SandboxDefaultExecTimeout = 0
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_DEFAULT_EXEC_TIMEOUT must be greater than 0")
	cfg.SandboxDefaultExecTimeout = 1 * time.Minute

	// Max exec timeout >= default
	cfg.SandboxMaxExecTimeout = 30 * time.Second
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_MAX_EXEC_TIMEOUT cannot be less than SANDBOX_DEFAULT_EXEC_TIMEOUT")
	cfg.SandboxMaxExecTimeout = 10 * time.Minute

	// CPU limit > 0
	cfg.SandboxCPULimit = 0
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_CPU_LIMIT must be greater than 0")
	cfg.SandboxCPULimit = 1.5

	// Memory limit > 0
	cfg.SandboxMemoryLimitMB = 0
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_MEMORY_LIMIT_MB must be greater than 0")
	cfg.SandboxMemoryLimitMB = 1024

	// Tasks max > 0
	cfg.SandboxTasksMax = 0
	err = cfg.Validate(true)
	assert.ErrorContains(t, err, "SANDBOX_TASKS_MAX must be greater than 0")
	cfg.SandboxTasksMax = 1024

	// Valid now
	assert.NoError(t, cfg.Validate(true))

	// When disabled, invalid sandbox values are ignored
	cfg.SandboxEnabled = false
	cfg.SandboxDrivers = nil
	cfg.SandboxAllowedNetworkModes = nil
	assert.NoError(t, cfg.Validate(true))
}

func TestSandboxCustomEnv(t *testing.T) {
	t.Setenv("SANDBOX_ENABLED", "false")
	t.Setenv("SANDBOX_DRIVERS", "docker, bwrap")
	t.Setenv("SANDBOX_DOCKER_SOCKET", "/custom/docker.sock")
	t.Setenv("SANDBOX_ALLOWED_IMAGES", "custom/image:tag, other:latest")
	t.Setenv("SANDBOX_REGISTRY_AUTH", `{"auths":{"gcr.io":{"username":"u","password":"p"}}}`)
	t.Setenv("SANDBOX_ALLOWED_NETWORK_MODES", "none, restricted, full")
	t.Setenv("SANDBOX_MAX_LIFETIME", "1h")
	t.Setenv("SANDBOX_DEFAULT_EXEC_TIMEOUT", "2m")
	t.Setenv("SANDBOX_MAX_EXEC_TIMEOUT", "15m")
	t.Setenv("SANDBOX_CPU_LIMIT", "2.5")
	t.Setenv("SANDBOX_MEMORY_LIMIT_MB", "1024")
	t.Setenv("SANDBOX_TASKS_MAX", "2048")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.False(t, cfg.SandboxEnabled)
	assert.Equal(t, []string{"docker", "bwrap"}, cfg.SandboxDrivers)
	assert.Equal(t, "/custom/docker.sock", cfg.SandboxDockerSocket)
	assert.Equal(t, []string{"custom/image:tag", "other:latest"}, cfg.SandboxAllowedImages)
	assert.Equal(t, `{"auths":{"gcr.io":{"username":"u","password":"p"}}}`, cfg.SandboxRegistryAuth)
	assert.Equal(t, `{"auths":{"gcr.io":{"username":"u","password":"p"}}}`, cfg.SandboxConfig().RegistryAuth)
	assert.Equal(t, []string{"none", "restricted", "full"}, cfg.SandboxAllowedNetworkModes)
	assert.Equal(t, 1*time.Hour, cfg.SandboxMaxLifetime)
	assert.Equal(t, 2*time.Minute, cfg.SandboxDefaultExecTimeout)
	assert.Equal(t, 15*time.Minute, cfg.SandboxMaxExecTimeout)
	assert.Equal(t, 2.5, cfg.SandboxCPULimit)
	assert.Equal(t, 1024, cfg.SandboxMemoryLimitMB)
	assert.Equal(t, 2048, cfg.SandboxTasksMax)
}

func TestLoadFromEnv_SandboxTasksMaxPrecedence(t *testing.T) {
	t.Setenv("SANDBOX_TASKS_MAX", "2048")
	t.Setenv("BOB_SANDBOX_TASKS_MAX", "4096")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, 4096, cfg.SandboxTasksMax)
}

func TestLoadFromEnv_SandboxEnabledParsing(t *testing.T) {
	falsyValues := []string{"false", "0", "no", "n", "off", "disable", "disabled", "OFF", "Disabled"}
	for _, v := range falsyValues {
		t.Setenv("SANDBOX_ENABLED", v)
		cfg, err := LoadFromEnv()
		require.NoErrorf(t, err, "SANDBOX_ENABLED=%q should parse as false", v)
		assert.Falsef(t, cfg.SandboxEnabled, "SANDBOX_ENABLED=%q must result in false", v)
	}

	truthyValues := []string{"true", "1", "yes", "y", "on", "enable", "enabled", "ON", "Enabled"}
	for _, v := range truthyValues {
		t.Setenv("SANDBOX_ENABLED", v)
		cfg, err := LoadFromEnv()
		require.NoErrorf(t, err, "SANDBOX_ENABLED=%q should parse as true", v)
		assert.Truef(t, cfg.SandboxEnabled, "SANDBOX_ENABLED=%q must result in true", v)
	}

	// Invalid value must return an error and fail closed
	t.Setenv("SANDBOX_ENABLED", "invalid_value")
	_, err := LoadFromEnv()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid boolean value \"invalid_value\" for SANDBOX_ENABLED")
}

func TestLoadFromEnv_SandboxHostDataDir(t *testing.T) {
	t.Setenv("SANDBOX_HOST_DATA_DIR", "/var/besedka-data/bob/")
	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, "/var/besedka-data/bob", cfg.SandboxHostDataDir)
}

func TestConfig_Validate_SandboxHostDataDir(t *testing.T) {
	baseCfg := Config{
		OpenAIAPIKey:               "test-key",
		OpenAIModel:                "test-model",
		BesedkaURL:                 "http://127.0.0.1:8080",
		TownhallMaxParagraphs:      2,
		DMMaxParagraphs:            10,
		MsgRingBufferSize:          100,
		SandboxEnabled:             true,
		SandboxDrivers:             []string{"docker"},
		SandboxAllowedNetworkModes: []string{"none"},
		SandboxMaxLifetime:         30 * time.Minute,
		SandboxDefaultExecTimeout:  1 * time.Minute,
		SandboxMaxExecTimeout:      10 * time.Minute,
		SandboxCPULimit:            1.0,
		SandboxMemoryLimitMB:       512,
		SandboxTasksMax:            1024,
	}

	// Valid absolute path passes validation
	cfgValid := baseCfg
	cfgValid.SandboxHostDataDir = "/tmp/besedka-data/opt/besedka/bob"
	require.NoError(t, cfgValid.Validate(true))

	// Empty path passes validation
	cfgEmpty := baseCfg
	cfgEmpty.SandboxHostDataDir = ""
	require.NoError(t, cfgEmpty.Validate(true))

	// Relative path fails validation
	cfgInvalid := baseCfg
	cfgInvalid.SandboxHostDataDir = "relative/path"
	err := cfgInvalid.Validate(true)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "SANDBOX_HOST_DATA_DIR must be an absolute path")
}

func TestLoadFromEnv_FSMConfig(t *testing.T) {
	t.Setenv("TOWNHALL_TOOL_MAX_ITERATIONS", "15")
	t.Setenv("DM_TOOL_MAX_ITERATIONS", "25")
	t.Setenv("FSM_RETENTION_DAYS", "14")

	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, 15, cfg.TownhallToolMaxIterations)
	assert.Equal(t, 25, cfg.DMToolMaxIterations)
	assert.Equal(t, 14, cfg.FSMRetentionDays)
}

func TestConfig_Validate_FSMConfig(t *testing.T) {
	baseCfg := Config{
		OpenAIAPIKey:          "test-key",
		OpenAIModel:           "test-model",
		BesedkaURL:            "http://127.0.0.1:8080",
		TownhallMaxParagraphs: 2,
		DMMaxParagraphs:       10,
		MsgRingBufferSize:     100,
		SandboxEnabled:        false,
	}
	require.NoError(t, baseCfg.Validate(true))
	assert.Equal(t, 10, baseCfg.TownhallToolMaxIterations)
	assert.Equal(t, 20, baseCfg.DMToolMaxIterations)
	assert.Equal(t, 7, baseCfg.FSMRetentionDays)

	// Explicit values are preserved
	customCfg := Config{
		OpenAIAPIKey:              "test-key",
		OpenAIModel:               "test-model",
		BesedkaURL:                "http://127.0.0.1:8080",
		TownhallMaxParagraphs:     2,
		DMMaxParagraphs:           10,
		MsgRingBufferSize:         100,
		TownhallToolMaxIterations: 15,
		DMToolMaxIterations:       30,
		FSMRetentionDays:          14,
		SandboxEnabled:            false,
	}
	require.NoError(t, customCfg.Validate(true))
	assert.Equal(t, 15, customCfg.TownhallToolMaxIterations)
	assert.Equal(t, 30, customCfg.DMToolMaxIterations)
	assert.Equal(t, 14, customCfg.FSMRetentionDays)
}

func TestConfig_SchedulerConfig(t *testing.T) {
	t.Run("custom env parsing", func(t *testing.T) {
		t.Setenv("SCHEDULER_MIN_RUN_TIMEOUT", "2m")
		t.Setenv("SCHEDULER_MAX_RUN_TIMEOUT", "30m")
		t.Setenv("SCHEDULER_MIN_MAX_TURNS", "15")
		t.Setenv("SCHEDULER_MAX_MAX_TURNS", "50")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, 2*time.Minute, cfg.SchedulerMinRunTimeout)
		assert.Equal(t, 30*time.Minute, cfg.SchedulerMaxRunTimeout)
		assert.Equal(t, 15, cfg.SchedulerMinMaxTurns)
		assert.Equal(t, 50, cfg.SchedulerMaxMaxTurns)
	})

	t.Run("validation rules", func(t *testing.T) {
		baseCfg := Config{
			OpenAIAPIKey:           "test-key",
			OpenAIModel:            "test-model",
			BesedkaURL:             "http://127.0.0.1:8080",
			TownhallMaxParagraphs:  2,
			DMMaxParagraphs:        10,
			MsgRingBufferSize:      100,
			SchedulerMinRunTimeout: 1 * time.Minute,
			SchedulerMaxRunTimeout: 1 * time.Hour,
			SchedulerMinMaxTurns:   10,
			SchedulerMaxMaxTurns:   100,
		}
		require.NoError(t, baseCfg.Validate(true))

		invalidMaxTimeout := baseCfg
		invalidMaxTimeout.SchedulerMaxRunTimeout = 30 * time.Second
		assert.ErrorContains(t, invalidMaxTimeout.Validate(true), "cannot be less than SCHEDULER_MIN_RUN_TIMEOUT")

		invalidMaxTurns := baseCfg
		invalidMaxTurns.SchedulerMaxMaxTurns = 5
		assert.ErrorContains(t, invalidMaxTurns.Validate(true), "cannot be less than SCHEDULER_MIN_MAX_TURNS")
	})

	t.Run("strict invalid env values fail", func(t *testing.T) {
		t.Setenv("SCHEDULER_MIN_RUN_TIMEOUT", "invalid-duration")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid duration for SCHEDULER_MIN_RUN_TIMEOUT")

		t.Setenv("SCHEDULER_MIN_RUN_TIMEOUT", "1m")
		t.Setenv("SCHEDULER_MIN_MAX_TURNS", "abc")
		_, err = LoadFromEnv()
		assert.ErrorContains(t, err, "invalid integer for SCHEDULER_MIN_MAX_TURNS")
	})
}

func TestParseAttachmentSize(t *testing.T) {
	const defaultVal int64 = 25 * 1024 * 1024

	tests := []struct {
		input       string
		expected    int64
		expectError bool
		errContains string
	}{
		{input: "", expected: defaultVal},
		{input: "   ", expected: defaultVal},
		{input: "12345", expected: 12345},
		{input: "1K", expected: 1024},
		{input: "1KB", expected: 1024},
		{input: "1KiB", expected: 1024},
		{input: "1k", expected: 1024},
		{input: "10M", expected: 10 * 1024 * 1024},
		{input: "25MB", expected: 25 * 1024 * 1024},
		{input: "25MiB", expected: 25 * 1024 * 1024},
		{input: "25mb", expected: 25 * 1024 * 1024},
		{input: "1G", expected: 1024 * 1024 * 1024},
		{input: "1GB", expected: 1024 * 1024 * 1024},
		{input: "1GiB", expected: 1024 * 1024 * 1024},
		{input: "1Gb", expected: 1024 * 1024 * 1024},
		{input: " 10M ", expected: 10 * 1024 * 1024},
		{input: " 10 MB ", expected: 10 * 1024 * 1024},
		{input: "100B", expected: 100},
		// Invalid cases
		{input: "0", expectError: true, errContains: "positive integer"},
		{input: "-10MB", expectError: true, errContains: "missing numeric value"},
		{input: "MB", expectError: true, errContains: "missing numeric value"},
		{input: "10TB", expectError: true, errContains: "invalid byte size unit"},
		{input: "10XB", expectError: true, errContains: "invalid byte size unit"},
		{input: "1.5MB", expectError: true, errContains: "invalid byte size unit"},
		{input: "abc", expectError: true, errContains: "missing numeric value"},
		{input: "10MBfoo", expectError: true, errContains: "invalid byte size unit"},
		{input: "+", expectError: true, errContains: "missing numeric value"},
		{input: "9223372036854775807GB", expectError: true, errContains: "overflow"},
	}

	for _, tc := range tests {
		t.Run(tc.input, func(t *testing.T) {
			got, err := parseAttachmentSize(tc.input, defaultVal)
			if tc.expectError {
				require.Error(t, err)
				if tc.errContains != "" {
					assert.Contains(t, err.Error(), tc.errContains)
				}
			} else {
				require.NoError(t, err)
				assert.Equal(t, tc.expected, got)
			}
		})
	}
}

func TestLoadFromEnvMaxAttachmentSize(t *testing.T) {
	t.Run("custom valid unit", func(t *testing.T) {
		t.Setenv("MAX_ATTACHMENT_SIZE", "50MB")
		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, int64(50*1024*1024), cfg.MaxAttachmentSizeBytes)
	})

	t.Run("custom valid plain bytes", func(t *testing.T) {
		t.Setenv("MAX_ATTACHMENT_SIZE", "1048576")
		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, int64(1048576), cfg.MaxAttachmentSizeBytes)
	})

	t.Run("invalid unit fails", func(t *testing.T) {
		t.Setenv("MAX_ATTACHMENT_SIZE", "invalid-size")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid MAX_ATTACHMENT_SIZE")
	})
}

func TestLoadFromEnvKnowledge(t *testing.T) {
	t.Run("custom valid values", func(t *testing.T) {
		t.Setenv("KNOWLEDGE_MAX_LOADED_MEMORIES", "12")
		t.Setenv("KNOWLEDGE_MAX_LOADED_MEMORY_BYTES", "32768")
		t.Setenv("KNOWLEDGE_MAX_LOADED_SKILLS", "5")
		t.Setenv("KNOWLEDGE_MAX_LOADED_SKILL_BYTES", "49152")
		t.Setenv("KNOWLEDGE_DEFAULT_DISCOVERY_LIMIT", "8")
		t.Setenv("KNOWLEDGE_MAX_DISCOVERY_LIMIT", "20")
		t.Setenv("KNOWLEDGE_RECONCILE_INTERVAL", "45s")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, 12, cfg.KnowledgeMaxLoadedMemories)
		assert.Equal(t, 32768, cfg.KnowledgeMaxLoadedMemoryBytes)
		assert.Equal(t, 5, cfg.KnowledgeMaxLoadedSkills)
		assert.Equal(t, 49152, cfg.KnowledgeMaxLoadedSkillBytes)
		assert.Equal(t, 8, cfg.KnowledgeDefaultDiscoveryLimit)
		assert.Equal(t, 20, cfg.KnowledgeMaxDiscoveryLimit)
		assert.Equal(t, 45*time.Second, cfg.KnowledgeReconcileInterval)
		require.NoError(t, cfg.Validate(false))
	})

	t.Run("default values when unset", func(t *testing.T) {
		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, 1*time.Minute, cfg.KnowledgeReconcileInterval)
	})

	t.Run("invalid non-integer", func(t *testing.T) {
		t.Setenv("KNOWLEDGE_MAX_LOADED_MEMORIES", "abc")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid integer for KNOWLEDGE_MAX_LOADED_MEMORIES")
	})

	t.Run("invalid non-positive", func(t *testing.T) {
		t.Setenv("KNOWLEDGE_MAX_LOADED_SKILLS", "0")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid integer for KNOWLEDGE_MAX_LOADED_SKILLS")
	})

	t.Run("invalid duration", func(t *testing.T) {
		t.Setenv("KNOWLEDGE_RECONCILE_INTERVAL", "not-a-duration")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid duration for KNOWLEDGE_RECONCILE_INTERVAL")
	})
}

func TestValidateKnowledgeBoundaries(t *testing.T) {
	baseCfg := func() *Config {
		cfg, err := LoadFromEnv()
		if err != nil {
			panic(err)
		}
		return cfg
	}

	t.Run("zero values fallback to defaults in validate", func(t *testing.T) {
		cfg := baseCfg()
		cfg.KnowledgeMaxLoadedMemories = 0
		cfg.KnowledgeMaxLoadedMemoryBytes = 0
		cfg.KnowledgeMaxLoadedSkills = 0
		cfg.KnowledgeMaxLoadedSkillBytes = 0
		cfg.KnowledgeDefaultDiscoveryLimit = 0
		cfg.KnowledgeMaxDiscoveryLimit = 0
		cfg.KnowledgeReconcileInterval = 0

		require.NoError(t, cfg.Validate(false))
		assert.Equal(t, 8, cfg.KnowledgeMaxLoadedMemories)
		assert.Equal(t, 16384, cfg.KnowledgeMaxLoadedMemoryBytes)
		assert.Equal(t, 3, cfg.KnowledgeMaxLoadedSkills)
		assert.Equal(t, 24576, cfg.KnowledgeMaxLoadedSkillBytes)
		assert.Equal(t, 5, cfg.KnowledgeDefaultDiscoveryLimit)
		assert.Equal(t, 10, cfg.KnowledgeMaxDiscoveryLimit)
		assert.Equal(t, 1*time.Minute, cfg.KnowledgeReconcileInterval)
	})

	t.Run("max discovery limit less than default", func(t *testing.T) {
		cfg := baseCfg()
		cfg.KnowledgeDefaultDiscoveryLimit = 10
		cfg.KnowledgeMaxDiscoveryLimit = 5
		assert.ErrorContains(t, cfg.Validate(false), "KNOWLEDGE_MAX_DISCOVERY_LIMIT (5) cannot be less than KNOWLEDGE_DEFAULT_DISCOVERY_LIMIT (10)")
	})
}

func TestValidateBesedka(t *testing.T) {
	validCfg := func() *Config {
		return &Config{
			BotHandle:             "@bot",
			BesedkaURL:            "http://127.0.0.1:8080",
			OpenAIAPIKey:          "sk-test",
			OpenAIModel:           "gpt-4",
			TownhallMaxParagraphs: 2,
			DMMaxParagraphs:       10,
			MsgRingBufferSize:     100,
		}
	}

	t.Run("valid configuration passes both Validate and ValidateBesedka", func(t *testing.T) {
		cfg := validCfg()
		require.NoError(t, cfg.Validate(true))
		require.NoError(t, cfg.ValidateBesedka())
		require.NoError(t, cfg.ValidateBesedka(true))
		require.NoError(t, cfg.ValidateBesedka(false))
	})

	t.Run("empty BesedkaURL valid for core, rejected by ValidateBesedka", func(t *testing.T) {
		cfg := validCfg()
		cfg.BesedkaURL = ""
		require.NoError(t, cfg.Validate(true))
		err := cfg.ValidateBesedka()
		assert.ErrorContains(t, err, "BESEDKA_URL cannot be empty")
	})

	t.Run("malformed BesedkaURL rejected by both", func(t *testing.T) {
		cfg := validCfg()
		cfg.BesedkaURL = "not-a-valid-url"
		assert.ErrorContains(t, cfg.Validate(false), "invalid BESEDKA_URL")
		assert.ErrorContains(t, cfg.ValidateBesedka(), "invalid BESEDKA_URL")

		cfg.BesedkaURL = "ftp://example.com/chat"
		assert.ErrorContains(t, cfg.Validate(false), "invalid URL scheme")
		assert.ErrorContains(t, cfg.ValidateBesedka(), "invalid URL scheme")
	})

	t.Run("missing required credentials rejected by ValidateBesedka with requireAPIKey", func(t *testing.T) {
		cfg := validCfg()
		cfg.OpenAIAPIKey = ""
		assert.ErrorContains(t, cfg.ValidateBesedka(), "OPENAI_API_KEY (or GEMINI_API_KEY) is required")
		assert.NoError(t, cfg.ValidateBesedka(false))
	})

	t.Run("general invalid config rejected by ValidateBesedka", func(t *testing.T) {
		cfg := validCfg()
		cfg.TownhallMaxParagraphs = 0
		assert.ErrorContains(t, cfg.ValidateBesedka(), "invalid TOWNHALL_MAX_PARAGRAPHS: 0")
	})
}

func TestLLMRetryOnTimeoutFromEnv(t *testing.T) {
	t.Setenv("LLM_RETRY_ON_TIMEOUT", "false")
	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.False(t, cfg.LLMRetryOnTimeout)

	t.Setenv("LLM_RETRY_ON_TIMEOUT", "maybe")
	_, err = LoadFromEnv()
	assert.ErrorContains(t, err, "for LLM_RETRY_ON_TIMEOUT")
}

func TestFSMCompactionConfig(t *testing.T) {
	t.Run("custom values from env", func(t *testing.T) {
		t.Setenv("FSM_COMPACTION_ENABLED", "false")
		t.Setenv("FSM_COMPACTION_MIN_ITERATIONS", "5")
		t.Setenv("FSM_COMPACTION_INTERVAL_ITERATIONS", "4")
		t.Setenv("FSM_COMPACTION_TAIL_ITERATIONS", "2")
		t.Setenv("FSM_COMPACTION_SOFT_THRESHOLD_BYTES", "32768")
		t.Setenv("FSM_COMPACTION_HARD_THRESHOLD_BYTES", "131072")
		t.Setenv("FSM_COMPACTION_PROBE_TIMEOUT", "12m30s")
		t.Setenv("FSM_COMPACTION_PRESSURE_ONLY", "false")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.False(t, cfg.FSMCompactionEnabled)
		assert.Equal(t, 5, cfg.FSMCompactionMinIterations)
		assert.Equal(t, 4, cfg.FSMCompactionIntervalIterations)
		assert.Equal(t, 2, cfg.FSMCompactionTailIterations)
		assert.Equal(t, 32768, cfg.FSMCompactionSoftThresholdBytes)
		assert.Equal(t, 131072, cfg.FSMCompactionHardThresholdBytes)
		assert.Equal(t, 12*time.Minute+30*time.Second, cfg.FSMCompactionProbeTimeout)
		assert.False(t, cfg.FSMCompactionPressureOnly)
		require.NoError(t, cfg.Validate(false))
	})

	t.Run("invalid probe settings", func(t *testing.T) {
		t.Setenv("FSM_COMPACTION_PROBE_TIMEOUT", "invalid")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid duration for FSM_COMPACTION_PROBE_TIMEOUT")

		t.Setenv("FSM_COMPACTION_PROBE_TIMEOUT", "7m")
		t.Setenv("FSM_COMPACTION_PRESSURE_ONLY", "maybe")
		_, err = LoadFromEnv()
		assert.ErrorContains(t, err, "for FSM_COMPACTION_PRESSURE_ONLY")
	})

	t.Run("invalid boolean for FSM_COMPACTION_ENABLED", func(t *testing.T) {
		t.Setenv("FSM_COMPACTION_ENABLED", "maybe")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid boolean value")
	})

	t.Run("invalid integer for FSM_COMPACTION_MIN_ITERATIONS", func(t *testing.T) {
		t.Setenv("FSM_COMPACTION_MIN_ITERATIONS", "0")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid integer for FSM_COMPACTION_MIN_ITERATIONS")
	})

	t.Run("validate enforces hard threshold >= soft threshold and defaults zero values", func(t *testing.T) {
		cfg := Defaults()
		cfg.FSMCompactionMinIterations = 0
		cfg.FSMCompactionIntervalIterations = 0
		cfg.FSMCompactionTailIterations = 0
		cfg.FSMCompactionSoftThresholdBytes = 0
		cfg.FSMCompactionHardThresholdBytes = 0
		require.NoError(t, cfg.Validate(false))
		assert.Equal(t, 10, cfg.FSMCompactionMinIterations)
		assert.Equal(t, 10, cfg.FSMCompactionIntervalIterations)
		assert.Equal(t, 1, cfg.FSMCompactionTailIterations)
		assert.Equal(t, 131072, cfg.FSMCompactionSoftThresholdBytes)
		assert.Equal(t, 262144, cfg.FSMCompactionHardThresholdBytes)

		cfg.FSMCompactionSoftThresholdBytes = 100000
		cfg.FSMCompactionHardThresholdBytes = 50000
		assert.ErrorContains(t, cfg.Validate(false), "FSM_COMPACTION_HARD_THRESHOLD_BYTES (50000) cannot be less than FSM_COMPACTION_SOFT_THRESHOLD_BYTES (100000)")
	})
}

func TestLoadFromEnvSystemOne(t *testing.T) {
	t.Run("custom values from env", func(t *testing.T) {
		t.Setenv("SYSTEM1_BASE_URL", " http://127.0.0.1:8090/v1/ ")
		t.Setenv("SYSTEM1_API_KEY", "s1-secret")
		t.Setenv("SYSTEM1_MODEL", "bob-s1-custom")
		t.Setenv("SYSTEM1_TIMEOUT", "45s")
		t.Setenv("SYSTEM1_MAX_SEQ_LEN", "8192")
		t.Setenv("SYSTEM1_EMBEDDING_DIMS", "256")
		t.Setenv("SYSTEM1_EMBEDDINGS_ENABLED", "false")
		t.Setenv("SYSTEM1_COMPACTION_ENABLED", "false")
		t.Setenv("SYSTEM1_COMPACTION_DEFER_THRESHOLD", "-1")
		t.Setenv("SYSTEM1_LOOP_GUARD_MODE", "SHADOW")
		t.Setenv("SYSTEM1_EPISODES_ENABLED", "false")
		t.Setenv("SYSTEM1_FALLBACK_ON_ERROR", "false")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.True(t, cfg.SystemOneEnabled())
		assert.Equal(t, "http://127.0.0.1:8090/v1/", cfg.SystemOneBaseURL)
		assert.Equal(t, "s1-secret", cfg.SystemOneAPIKey)
		assert.Equal(t, "bob-s1-custom", cfg.SystemOneModel)
		assert.Equal(t, 45*time.Second, cfg.SystemOneTimeout)
		assert.Equal(t, 8192, cfg.SystemOneMaxSeqLen)
		assert.Equal(t, 256, cfg.SystemOneEmbeddingDims)
		assert.False(t, cfg.SystemOneEmbeddingsEnabled)
		assert.False(t, cfg.SystemOneCompactionEnabled)
		assert.Equal(t, -1.0, cfg.SystemOneCompactionDeferThreshold)
		assert.Equal(t, "shadow", cfg.SystemOneLoopGuardMode)
		assert.False(t, cfg.SystemOneEpisodesEnabled)
		assert.False(t, cfg.SystemOneFallbackOnError)
		t.Setenv("LLM_REASONING_BUDGET_TOKENS", "1024")
		cfg, err = LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, 1024, cfg.LLMReasoningBudgetTokens)
		require.NoError(t, cfg.Validate(false))
	})

	t.Run("invalid LLM_REASONING_BUDGET_TOKENS", func(t *testing.T) {
		t.Setenv("LLM_REASONING_BUDGET_TOKENS", "-1")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "LLM_REASONING_BUDGET_TOKENS")
	})

	t.Run("Qwen4 default reasoning budget and explicit zero override", func(t *testing.T) {
		modelCases := []struct {
			model string
			want  bool
		}{
			{model: "qwen4", want: true},
			{model: "qwen4-35B-A3B", want: true},
			{model: "Qwen4-35B-A3B-GGUF-UD-IQ4_XS", want: true},
			{model: "openrouter/qwen/qwen-4-35b", want: true},
			{model: "qwen_4_instruct", want: true},
			{model: "qwen40", want: false},
			{model: "myqwen4test", want: false},
			{model: "foo-qwen4bar", want: false},
			{model: "Qwen3.6-35B-A3B-MTP-GGUF", want: false},
			{model: "gemini-2.5-flash", want: false},
		}
		for _, tc := range modelCases {
			assert.Equal(t, tc.want, IsQwen4Model(tc.model), "model=%q", tc.model)
		}

		// Single canonical helper resolves request model overrides, explicit zero, and defaults.
		assert.Equal(t, 1024, ResolveReasoningBudgetTokens(0, false, "qwen4-35B-A3B", "gemini-2.5-flash"))
		assert.Equal(t, 0, ResolveReasoningBudgetTokens(0, false, "Qwen3.6-35B-A3B-MTP-GGUF", "qwen4-35B-A3B"))
		assert.Equal(t, 0, ResolveReasoningBudgetTokens(0, true, "qwen4-35B-A3B", "qwen4-35B-A3B"))
		assert.Equal(t, 512, ResolveReasoningBudgetTokens(512, true, "qwen4-35B-A3B", ""))

		t.Setenv("OPENAI_API_KEY", "test-key")
		t.Setenv("OPENAI_MODEL", "qwen4-35B-A3B")
		t.Setenv("LLM_REASONING_BUDGET_TOKENS", "")
		cfgUnset, err := LoadFromEnv()
		require.NoError(t, err)
		assert.False(t, cfgUnset.LLMReasoningBudgetExplicit)
		assert.Equal(t, 1024, cfgUnset.EffectiveLLMReasoningBudgetTokens(""))
		assert.Equal(t, 0, cfgUnset.EffectiveLLMReasoningBudgetTokens("Qwen3.6-35B-A3B-MTP-GGUF"))
		assert.Equal(t, 0, cfgUnset.EffectiveLLMReasoningBudgetTokens("qwen40"))

		t.Setenv("LLM_REASONING_BUDGET_TOKENS", "0")
		cfgExplicitZero, err := LoadFromEnv()
		require.NoError(t, err)
		assert.True(t, cfgExplicitZero.LLMReasoningBudgetExplicit)
		assert.Equal(t, 0, cfgExplicitZero.EffectiveLLMReasoningBudgetTokens(""))

		t.Setenv("LLM_REASONING_BUDGET_TOKENS", "512")
		cfgExplicit512, err := LoadFromEnv()
		require.NoError(t, err)
		assert.True(t, cfgExplicit512.LLMReasoningBudgetExplicit)
		assert.Equal(t, 512, cfgExplicit512.EffectiveLLMReasoningBudgetTokens(""))
	})

	t.Run("LLM_REASONING_EFFORT valid and invalid values", func(t *testing.T) {
		for _, tc := range []struct {
			raw  string
			want string
		}{
			{raw: "", want: ""},
			{raw: "low", want: "low"},
			{raw: " LOW ", want: "low"},
			{raw: "minimal", want: "minimal"},
			{raw: "medium", want: "medium"},
			{raw: "high", want: "high"},
			{raw: "xhigh", want: "xhigh"},
			{raw: "none", want: "none"},
		} {
			t.Setenv("LLM_REASONING_EFFORT", tc.raw)
			cfg, err := LoadFromEnv()
			require.NoError(t, err)
			assert.Equal(t, tc.want, cfg.LLMReasoningEffort)
		}

		t.Setenv("LLM_REASONING_EFFORT", "none")
		cfgNone, err := LoadFromEnv()
		require.NoError(t, err)
		cfgNone.OpenAIModel = "qwen4-35B-A3B"
		assert.Equal(t, 0, cfgNone.EffectiveLLMReasoningBudgetTokens(""))

		t.Setenv("LLM_REASONING_EFFORT", "ultra")
		_, err = LoadFromEnv()
		assert.ErrorContains(t, err, "LLM_REASONING_EFFORT")
	})

	t.Run("invalid SYSTEM1_TIMEOUT", func(t *testing.T) {
		t.Setenv("SYSTEM1_TIMEOUT", "0s")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid duration for SYSTEM1_TIMEOUT")
	})

	t.Run("invalid SYSTEM1_MAX_SEQ_LEN", func(t *testing.T) {
		t.Setenv("SYSTEM1_MAX_SEQ_LEN", "-5")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid non-negative integer for SYSTEM1_MAX_SEQ_LEN")
	})

	t.Run("invalid SYSTEM1_EMBEDDING_DIMS", func(t *testing.T) {
		t.Setenv("SYSTEM1_EMBEDDING_DIMS", "0")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid integer for SYSTEM1_EMBEDDING_DIMS")
	})

	t.Run("invalid SYSTEM1_COMPACTION_DEFER_THRESHOLD", func(t *testing.T) {
		t.Setenv("SYSTEM1_COMPACTION_DEFER_THRESHOLD", "NaN")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid float for SYSTEM1_COMPACTION_DEFER_THRESHOLD")

		t.Setenv("SYSTEM1_COMPACTION_DEFER_THRESHOLD", "not-a-float")
		_, err = LoadFromEnv()
		assert.ErrorContains(t, err, "invalid float for SYSTEM1_COMPACTION_DEFER_THRESHOLD")
	})

	t.Run("invalid SYSTEM1_EMBEDDINGS_ENABLED", func(t *testing.T) {
		t.Setenv("SYSTEM1_EMBEDDINGS_ENABLED", "maybe")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid boolean value")
	})

	t.Run("invalid SYSTEM1_COMPACTION_ENABLED", func(t *testing.T) {
		t.Setenv("SYSTEM1_COMPACTION_ENABLED", "maybe")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid boolean value")
	})

	t.Run("invalid SYSTEM1_EPISODES_ENABLED", func(t *testing.T) {
		t.Setenv("SYSTEM1_EPISODES_ENABLED", "maybe")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid boolean value")
	})

	t.Run("invalid SYSTEM1_FALLBACK_ON_ERROR", func(t *testing.T) {
		t.Setenv("SYSTEM1_FALLBACK_ON_ERROR", "maybe")
		_, err := LoadFromEnv()
		assert.ErrorContains(t, err, "invalid boolean value")
	})
}

func TestNormalizeSystemOneURLs(t *testing.T) {
	tests := []struct {
		name       string
		raw        string
		wantAPI    string
		wantHealth string
		wantErr    string
	}{
		{
			name:       "bare origin",
			raw:        "http://127.0.0.1:8090",
			wantAPI:    "http://127.0.0.1:8090/v1",
			wantHealth: "http://127.0.0.1:8090/healthz",
		},
		{
			name:       "origin with trailing slash",
			raw:        "http://127.0.0.1:8090/",
			wantAPI:    "http://127.0.0.1:8090/v1",
			wantHealth: "http://127.0.0.1:8090/healthz",
		},
		{
			name:       "origin with /v1",
			raw:        "http://127.0.0.1:8090/v1",
			wantAPI:    "http://127.0.0.1:8090/v1",
			wantHealth: "http://127.0.0.1:8090/healthz",
		},
		{
			name:       "origin with /v1/",
			raw:        "https://sidecar.local:8443/v1/",
			wantAPI:    "https://sidecar.local:8443/v1",
			wantHealth: "https://sidecar.local:8443/healthz",
		},
		{
			name:       "reverse proxy prefix",
			raw:        "https://gateway.local/bob-s1",
			wantAPI:    "https://gateway.local/bob-s1/v1",
			wantHealth: "https://gateway.local/bob-s1/healthz",
		},
		{
			name:       "reverse proxy prefix with /v1/",
			raw:        "https://gateway.local/bob-s1/v1/",
			wantAPI:    "https://gateway.local/bob-s1/v1",
			wantHealth: "https://gateway.local/bob-s1/healthz",
		},
		{
			name:       "escaped slash preserved in reverse proxy path",
			raw:        "https://gateway.local/a%2Fb/v1",
			wantAPI:    "https://gateway.local/a%2Fb/v1",
			wantHealth: "https://gateway.local/a%2Fb/healthz",
		},
		{
			name:       "escaped slash before v1 not treated as /v1 suffix",
			raw:        "https://gateway.local/a%2Fv1",
			wantAPI:    "https://gateway.local/a%2Fv1/v1",
			wantHealth: "https://gateway.local/a%2Fv1/healthz",
		},
		{
			name:       "escaped percent and space preserved",
			raw:        "https://gateway.local/100%25/my%20proxy/v1/",
			wantAPI:    "https://gateway.local/100%25/my%20proxy/v1",
			wantHealth: "https://gateway.local/100%25/my%20proxy/healthz",
		},
		{
			name:       "ipv6 origin",
			raw:        "http://[::1]:8090",
			wantAPI:    "http://[::1]:8090/v1",
			wantHealth: "http://[::1]:8090/healthz",
		},
		{
			name:    "empty",
			raw:     "   ",
			wantErr: "cannot be empty",
		},
		{
			name:    "unsupported scheme",
			raw:     "ftp://127.0.0.1:8090/v1",
			wantErr: "invalid URL scheme",
		},
		{
			name:    "missing host",
			raw:     "http:///v1",
			wantErr: "must specify a hostname",
		},
		{
			name:    "port only authority without hostname",
			raw:     "http://:8090/v1",
			wantErr: "must specify a hostname",
		},
		{
			name:    "query rejected",
			raw:     "http://127.0.0.1:8090/v1?foo=bar",
			wantErr: "query parameters and fragments are not supported",
		},
		{
			name:    "empty query delimiter on origin rejected",
			raw:     "http://127.0.0.1:8090?",
			wantErr: "query parameters and fragments are not supported",
		},
		{
			name:    "empty query delimiter on /v1 rejected",
			raw:     "http://127.0.0.1:8090/v1?",
			wantErr: "query parameters and fragments are not supported",
		},
		{
			name:    "fragment rejected",
			raw:     "http://127.0.0.1:8090/v1#section",
			wantErr: "fragment",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			apiURL, healthURL, err := NormalizeSystemOneURLs(tc.raw)
			if tc.wantErr != "" {
				require.Error(t, err)
				assert.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.wantAPI, apiURL)
			assert.Equal(t, tc.wantHealth, healthURL)
		})
	}
}

func TestSystemOneValidation(t *testing.T) {
	baseCfg := func() *Config {
		return &Config{
			BotHandle:             "@bot",
			TownhallMaxParagraphs: 2,
			DMMaxParagraphs:       10,
			MsgRingBufferSize:     100,
		}
	}

	t.Run("disabled zero struct literal passes and stays disabled", func(t *testing.T) {
		cfg := baseCfg()
		require.NoError(t, cfg.Validate(false))
		assert.False(t, cfg.SystemOneEnabled())
	})

	t.Run("enabled zero struct literal fills defaults cleanly", func(t *testing.T) {
		cfg := baseCfg()
		cfg.SystemOneBaseURL = "http://127.0.0.1:8090"
		require.NoError(t, cfg.Validate(false))
		assert.True(t, cfg.SystemOneEnabled())
		assert.Equal(t, DefaultSystemOneModel, cfg.SystemOneModel)
		assert.Equal(t, DefaultSystemOneTimeout, cfg.SystemOneTimeout)
		assert.Equal(t, DefaultSystemOneEmbeddingDims, cfg.SystemOneEmbeddingDims)
		assert.Equal(t, DefaultSystemOneLoopGuardMode, cfg.SystemOneLoopGuardMode)

		apiURL, healthURL, err := cfg.SystemOneURLs()
		require.NoError(t, err)
		assert.Equal(t, "http://127.0.0.1:8090/v1", apiURL)
		assert.Equal(t, "http://127.0.0.1:8090/healthz", healthURL)
	})

	t.Run("valid embedding dimensions accepted", func(t *testing.T) {
		for _, dims := range []int{128, 256, 384} {
			cfg := Defaults()
			cfg.SystemOneBaseURL = "http://127.0.0.1:8090/v1"
			cfg.SystemOneEmbeddingDims = dims
			require.NoError(t, cfg.Validate(false))
		}
	})

	t.Run("invalid fields rejected", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(c *Config)
			errSub string
		}{
			{
				name: "bad base url",
				mutate: func(c *Config) {
					c.SystemOneBaseURL = "ftp://127.0.0.1:8090"
				},
				errSub: "invalid SYSTEM1_BASE_URL",
			},
			{
				name: "bad embedding dims",
				mutate: func(c *Config) {
					c.SystemOneEmbeddingDims = 512
				},
				errSub: "invalid SYSTEM1_EMBEDDING_DIMS",
			},
			{
				name: "max_seq_len below min",
				mutate: func(c *Config) {
					c.SystemOneMaxSeqLen = 128
				},
				errSub: "invalid SYSTEM1_MAX_SEQ_LEN",
			},
			{
				name: "max_seq_len above max",
				mutate: func(c *Config) {
					c.SystemOneMaxSeqLen = 300000
				},
				errSub: "invalid SYSTEM1_MAX_SEQ_LEN",
			},
			{
				name: "negative max_seq_len",
				mutate: func(c *Config) {
					c.SystemOneMaxSeqLen = -1
				},
				errSub: "invalid SYSTEM1_MAX_SEQ_LEN",
			},
			{
				name: "negative timeout",
				mutate: func(c *Config) {
					c.SystemOneTimeout = -time.Second
				},
				errSub: "invalid SYSTEM1_TIMEOUT",
			},
			{
				name: "invalid loop guard mode",
				mutate: func(c *Config) {
					c.SystemOneLoopGuardMode = "strict"
				},
				errSub: "invalid SYSTEM1_LOOP_GUARD_MODE",
			},
			{
				name: "loop guard stall threshold above 1",
				mutate: func(c *Config) {
					c.SystemOneLoopGuardStallThreshold = 1.05
				},
				errSub: "invalid SYSTEM1_LOOP_GUARD_STALL_THRESHOLD",
			},
			{
				name: "loop guard stall threshold NaN",
				mutate: func(c *Config) {
					c.SystemOneLoopGuardStallThreshold = math.NaN()
				},
				errSub: "invalid SYSTEM1_LOOP_GUARD_STALL_THRESHOLD",
			},
			{
				name: "loop guard stall threshold Inf",
				mutate: func(c *Config) {
					c.SystemOneLoopGuardStallThreshold = math.Inf(1)
				},
				errSub: "invalid SYSTEM1_LOOP_GUARD_STALL_THRESHOLD",
			},
			{
				name: "defer threshold above 1",
				mutate: func(c *Config) {
					c.SystemOneCompactionDeferThreshold = 1.05
				},
				errSub: "invalid SYSTEM1_COMPACTION_DEFER_THRESHOLD",
			},
			{
				name: "defer threshold NaN",
				mutate: func(c *Config) {
					c.SystemOneCompactionDeferThreshold = math.NaN()
				},
				errSub: "invalid SYSTEM1_COMPACTION_DEFER_THRESHOLD",
			},
			{
				name: "defer threshold Inf",
				mutate: func(c *Config) {
					c.SystemOneCompactionDeferThreshold = math.Inf(1)
				},
				errSub: "invalid SYSTEM1_COMPACTION_DEFER_THRESHOLD",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cfg := Defaults()
				tc.mutate(cfg)
				assert.ErrorContains(t, cfg.Validate(false), tc.errSub)
			})
		}
	})
}

func TestWebSearchConfigEnvAndValidation(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		cfg := Defaults()
		require.NoError(t, cfg.Validate(false))
		assert.Equal(t, DefaultWebSearchProviders, cfg.WebSearchProviders)
		assert.Equal(t, []string{WebSearchProviderExa, WebSearchProviderTavily, WebSearchProviderParallel, WebSearchProviderSearXNG, WebSearchProviderWikipedia}, cfg.WebSearchProviders)
		assert.Equal(t, DefaultExaBaseURL, cfg.ExaBaseURL)
		assert.Equal(t, DefaultParallelBaseURL, cfg.ParallelBaseURL)
		assert.Equal(t, DefaultTavilyQuotaCooldown, cfg.TavilyQuotaCooldown)
		assert.Equal(t, DefaultTavilyRateLimitCooldown, cfg.TavilyRateLimitCooldown)
		assert.Empty(t, cfg.SearXNGURL)
	})

	t.Run("env_overrides", func(t *testing.T) {
		t.Setenv("EXA_API_KEY", "exa-test-key")
		t.Setenv("EXA_BASE_URL", "https://custom.exa.ai/")
		t.Setenv("PARALLEL_API_KEY", "parallel-test-key")
		t.Setenv("PARALLEL_BASE_URL", "https://custom.parallel.ai/")
		t.Setenv("SEARXNG_URL", "http://127.0.0.1:8088/sub/")
		t.Setenv("WEB_SEARCH_PROVIDERS", "exa, tavily, parallel, wikipedia")
		t.Setenv("TAVILY_QUOTA_COOLDOWN", "45m")
		t.Setenv("TAVILY_RATE_LIMIT_COOLDOWN", "90s")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		require.NoError(t, cfg.Validate(false))
		assert.Equal(t, "exa-test-key", cfg.ExaAPIKey)
		assert.Equal(t, "https://custom.exa.ai", cfg.ExaBaseURL)
		assert.Equal(t, "parallel-test-key", cfg.ParallelAPIKey)
		assert.Equal(t, "https://custom.parallel.ai", cfg.ParallelBaseURL)
		assert.Equal(t, "http://127.0.0.1:8088/sub", cfg.SearXNGURL)
		assert.Equal(t, []string{"exa", "tavily", "parallel", "wikipedia"}, cfg.WebSearchProviders)
		assert.Equal(t, 45*time.Minute, cfg.TavilyQuotaCooldown)
		assert.Equal(t, 90*time.Second, cfg.TavilyRateLimitCooldown)
		assert.Equal(t, []string{"exa", "parallel", "wikipedia"}, cfg.UsableWebSearchProviders())
	})

	t.Run("usable_providers_default_chain_order", func(t *testing.T) {
		cfg := Defaults()
		cfg.ExaAPIKey = "exa-k"
		cfg.TavilyAPIKey = "tavily-k"
		cfg.ParallelAPIKey = "parallel-k"
		assert.Equal(t, []string{"exa", "tavily", "parallel", "wikipedia"}, cfg.UsableWebSearchProviders())
	})

	t.Run("env_explicit_empty_providers", func(t *testing.T) {
		t.Setenv("WEB_SEARCH_PROVIDERS", "")
		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		require.NoError(t, cfg.Validate(false))
		assert.Empty(t, cfg.WebSearchProviders)
	})

	t.Run("validation_errors", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(*Config)
			errSub string
		}{
			{
				name:   "invalid exa_base_url scheme",
				mutate: func(c *Config) { c.ExaBaseURL = "ftp://exa.example.com" },
				errSub: "invalid exa_base_url",
			},
			{
				name:   "invalid parallel_base_url scheme",
				mutate: func(c *Config) { c.ParallelBaseURL = "ftp://parallel.example.com" },
				errSub: "invalid parallel_base_url",
			},
			{
				name:   "invalid searxng scheme",
				mutate: func(c *Config) { c.SearXNGURL = "ftp://example.com" },
				errSub: "invalid searxng_url",
			},
			{
				name:   "unknown provider",
				mutate: func(c *Config) { c.WebSearchProviders = []string{"tavily", "bing"} },
				errSub: "unknown web_search provider",
			},
			{
				name:   "removed ddg_html provider rejected",
				mutate: func(c *Config) { c.WebSearchProviders = []string{"tavily", "ddg_html"} },
				errSub: "unknown web_search provider",
			},
			{
				name:   "duplicate provider",
				mutate: func(c *Config) { c.WebSearchProviders = []string{"tavily", "tavily"} },
				errSub: "duplicate web_search provider",
			},
			{
				name:   "negative quota cooldown",
				mutate: func(c *Config) { c.TavilyQuotaCooldown = -5 * time.Second },
				errSub: "invalid tavily_quota_cooldown",
			},
			{
				name:   "negative rate limit cooldown",
				mutate: func(c *Config) { c.TavilyRateLimitCooldown = -1 * time.Second },
				errSub: "invalid tavily_rate_limit_cooldown",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cfg := Defaults()
				tc.mutate(cfg)
				assert.ErrorContains(t, cfg.Validate(false), tc.errSub)
			})
		}
	})
}

func TestSleepConfigEnvAndValidation(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		cfg := Defaults()
		assert.False(t, cfg.SleepEnabled)
		assert.Equal(t, DefaultSleepCron, cfg.SleepCron)
		assert.Equal(t, DefaultSleepMaxTrajectoriesPerChat, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, DefaultSleepMaxProposerCallsPerPass, cfg.SleepMaxProposerCallsPerPass)
		assert.Equal(t, DefaultSleepMaxPendingProposalsPerChat, cfg.SleepMaxPendingProposalsPerChat)
		assert.Equal(t, DefaultSleepEpisodeRetentionDays, cfg.SleepEpisodeRetentionDays)
		assert.Equal(t, DefaultSleepHistoryRetentionDays, cfg.SleepHistoryRetentionDays)
		assert.True(t, cfg.SleepNotifyDM)
		assert.Equal(t, DefaultSleepChatTimeout, cfg.SleepChatTimeout)
		require.NoError(t, cfg.Validate(false))
	})

	t.Run("env_overrides", func(t *testing.T) {
		t.Setenv("SLEEP_ENABLED", "true")
		t.Setenv("SLEEP_CRON", "30 4 * * *")
		t.Setenv("SLEEP_PROPOSER_MODEL", "gpt-proposer")
		t.Setenv("SLEEP_PROPOSER_BASE_URL", "http://127.0.0.1:8091/v1")
		t.Setenv("SLEEP_PROPOSER_ALLOW_UNAUTHENTICATED", "true")
		t.Setenv("SLEEP_PROPOSER_ALLOW_CROSS_ORIGIN_PRIVATE", "true")
		t.Setenv("SLEEP_MAX_TRAJECTORIES_PER_CHAT", "12")
		t.Setenv("SLEEP_MAX_PROPOSER_CALLS_PER_PASS", "3")
		t.Setenv("SLEEP_MAX_PENDING_PROPOSALS_PER_CHAT", "4")
		t.Setenv("SLEEP_EPISODE_RETENTION_DAYS", "0")
		t.Setenv("SLEEP_HISTORY_RETENTION_DAYS", "30")
		t.Setenv("SLEEP_NOTIFY_DM", "false")
		t.Setenv("SLEEP_CHAT_TIMEOUT", "5m")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		require.NoError(t, cfg.Validate(false))
		assert.True(t, cfg.SleepEnabled)
		assert.Equal(t, "30 4 * * *", cfg.SleepCron)
		assert.Equal(t, "gpt-proposer", cfg.SleepProposerModel)
		assert.Equal(t, "http://127.0.0.1:8091/v1", cfg.SleepProposerBaseURL)
		assert.True(t, cfg.SleepProposerAllowUnauthenticated)
		assert.True(t, cfg.SleepProposerAllowCrossOriginPrivate)
		assert.Equal(t, 12, cfg.SleepMaxTrajectoriesPerChat)
		assert.Equal(t, 3, cfg.SleepMaxProposerCallsPerPass)
		assert.Equal(t, 4, cfg.SleepMaxPendingProposalsPerChat)
		assert.Equal(t, 0, cfg.SleepEpisodeRetentionDays)
		assert.Equal(t, 30, cfg.SleepHistoryRetentionDays)
		assert.False(t, cfg.SleepNotifyDM)
		assert.Equal(t, 5*time.Minute, cfg.SleepChatTimeout)
	})

	t.Run("same_origin_vs_cross_origin_credentials", func(t *testing.T) {
		same, err := SameOrigin("https://api.example.com:443/v1", "https://API.EXAMPLE.COM/other")
		require.NoError(t, err)
		assert.True(t, same)

		sameDiffPort, err := SameOrigin("http://127.0.0.1:8080/v1", "http://127.0.0.1:8090/v1")
		require.NoError(t, err)
		assert.False(t, sameDiffPort)

		// Same origin permits inheriting primary LLM key without SleepProposerAPIKey.
		cfgSame := Defaults()
		cfgSame.OpenAIBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		cfgSame.OpenAIAPIKey = "primary-key"
		cfgSame.SleepProposerBaseURL = "https://generativelanguage.googleapis.com/v1/"
		require.NoError(t, cfgSame.ValidateBesedka(true))

		// Distinct origin without SleepProposerAPIKey or SleepProposerAllowUnauthenticated MUST fail.
		cfgCross := Defaults()
		cfgCross.OpenAIBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		cfgCross.OpenAIAPIKey = "primary-key"
		cfgCross.SleepProposerBaseURL = "http://127.0.0.1:8091/v1"
		assert.ErrorContains(t, cfgCross.ValidateBesedka(true), "sleep.proposer_api_key")

		// Distinct origin succeeds with explicit SleepProposerAPIKey, and SleepCrossOriginPrivateBlocked reflects flag.
		cfgCross.SleepProposerAPIKey = "proposer-key"
		require.NoError(t, cfgCross.ValidateBesedka(true))
		assert.True(t, cfgCross.SleepCrossOriginPrivateBlocked())
		cfgCross.SleepProposerAllowCrossOriginPrivate = true
		assert.False(t, cfgCross.SleepCrossOriginPrivateBlocked())
		assert.False(t, cfgSame.SleepCrossOriginPrivateBlocked())

		// SleepProposerOrigin strips userinfo, path, and query parameters safely for logging.
		cfgCredURL := Defaults()
		assert.Equal(t, "", cfgCredURL.SleepProposerOrigin())
		cfgCredURL.SleepProposerBaseURL = "https://user:secretpass@proposer.example.com:8443/v1?api_key=querysecret"
		assert.Equal(t, "https://proposer.example.com:8443", cfgCredURL.SleepProposerOrigin())
		cfgCredURL.SleepProposerBaseURL = "://user:badpass@broken"
		assert.Equal(t, "[invalid-url]", cfgCredURL.SleepProposerOrigin())
	})

	t.Run("validation_errors", func(t *testing.T) {
		t.Setenv("SLEEP_CRON", "")
		cfgEmptyCron, err := LoadFromEnv()
		require.NoError(t, err)
		assert.ErrorContains(t, cfgEmptyCron.Validate(false), "SLEEP_CRON")

		cases := []struct {
			name   string
			mutate func(*Config)
			errSub string
		}{
			{
				name:   "invalid cron",
				mutate: func(c *Config) { c.SleepCron = "not a cron" },
				errSub: "invalid sleep.cron",
			},
			{
				name:   "negative max trajectories",
				mutate: func(c *Config) { c.SleepMaxTrajectoriesPerChat = -1 },
				errSub: "invalid sleep.max_trajectories_per_chat",
			},
			{
				name:   "negative retention days",
				mutate: func(c *Config) { c.SleepEpisodeRetentionDays = -1 },
				errSub: "invalid sleep.episode_retention_days",
			},
			{
				name:   "negative history retention days",
				mutate: func(c *Config) { c.SleepHistoryRetentionDays = -1 },
				errSub: "invalid sleep.history_retention_days",
			},
			{
				name:   "negative chat timeout",
				mutate: func(c *Config) { c.SleepChatTimeout = -1 * time.Second },
				errSub: "invalid sleep.chat_timeout",
			},
			{
				name:   "invalid proposer url",
				mutate: func(c *Config) { c.SleepProposerBaseURL = "ftp://example.com" },
				errSub: "invalid sleep.proposer_base_url",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cfg := Defaults()
				tc.mutate(cfg)
				assert.ErrorContains(t, cfg.Validate(false), tc.errSub)
			})
		}
	})
}

func testB64Key(fill byte) string {
	raw := bytes.Repeat([]byte{fill}, BackupKeyLen)
	return base64.StdEncoding.EncodeToString(raw)
}

func TestBackupKeyConfigurationAndValidation(t *testing.T) {
	t.Run("LoadFromEnvAndDeterministicKID", func(t *testing.T) {
		kActive := testB64Key(0x11)
		kOld1 := testB64Key(0x22)
		decJSON, err := json.Marshal([]string{kOld1})
		require.NoError(t, err)

		t.Setenv("BACKUP_ENCRYPTION_KEY", kActive)
		t.Setenv("BACKUP_ENCRYPTION_KEY_FILE", "")
		t.Setenv("BACKUP_DECRYPTION_KEYS", string(decJSON))
		t.Setenv("BACKUP_DECRYPTION_KEYS_FILE", "")
		t.Setenv("BACKUP_ALLOW_LEGACY_V1", "true")
		t.Setenv("BACKUP_ALLOW_LEGACY_CI", "true")
		t.Setenv("BACKUP_REQUIRE_EXISTING", "true")
		t.Setenv("SECRET", "legacy-v1-secret")
		t.Setenv("S3_ENDPOINT", "http://127.0.0.1:9000")
		t.Setenv("S3_BUCKET", "bob-backups")
		t.Setenv("S3_ACCESS_KEY", "ak")
		t.Setenv("S3_SECRET_KEY", "sk")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		require.NoError(t, cfg.Validate(false))
		require.NotNil(t, cfg.BackupKeyring)
		assert.True(t, cfg.BackupKeyring.HasActive)
		assert.Len(t, cfg.BackupKeyring.Decryption, 1)
		assert.True(t, cfg.BackupAllowLegacyV1)
		assert.True(t, cfg.BackupAllowLegacyCI)
		assert.True(t, cfg.BackupRequireExisting)

		// Verify deterministic kid = SHA256("bob/backup/v2/kid" || key)[0:16]
		rawKey := bytes.Repeat([]byte{0x11}, BackupKeyLen)
		h := sha256.New()
		_, _ = h.Write([]byte("bob/backup/v2/kid"))
		_, _ = h.Write(rawKey)
		var wantID [BackupKeyIDLen]byte
		copy(wantID[:], h.Sum(nil)[:BackupKeyIDLen])
		assert.Equal(t, wantID, cfg.BackupKeyring.Active.ID)
		assert.Equal(t, wantID, ComputeBackupKeyID(rawKey))

		got, ok := cfg.BackupKeyring.Lookup(wantID)
		assert.True(t, ok)
		assert.Equal(t, cfg.BackupKeyring.Active, got)

		oldID := ComputeBackupKeyID(bytes.Repeat([]byte{0x22}, BackupKeyLen))
		gotOld, ok := cfg.BackupKeyring.Lookup(oldID)
		assert.True(t, ok)
		assert.Equal(t, oldID, gotOld.ID)

		// Redaction checks (%v, %#v, json.Marshal, slog.NewTextHandler)
		assert.NotContains(t, cfg.BackupKeyring.Active.String(), kActive)
		assert.Contains(t, cfg.BackupKeyring.Active.String(), cfg.BackupKeyring.Active.IDHex())
		assert.NotContains(t, fmt.Sprintf("%#v", cfg.BackupKeyring.Active), kActive)
		assert.NotContains(t, fmt.Sprintf("%#v", cfg.BackupKeyring.Active), fmt.Sprintf("%#v", rawKey))
		assert.Contains(t, fmt.Sprintf("%#v", cfg.BackupKeyring.Active), cfg.BackupKeyring.Active.IDHex())

		jsonKey, err := json.Marshal(cfg.BackupKeyring.Active)
		require.NoError(t, err)
		assert.NotContains(t, string(jsonKey), kActive)
		assert.NotContains(t, string(jsonKey), "17,17,17")

		var logBuf bytes.Buffer
		logger := slog.New(slog.NewTextHandler(&logBuf, nil))
		logger.Info("backup key", "key", cfg.BackupKeyring.Active)
		assert.NotContains(t, logBuf.String(), kActive)
		assert.Contains(t, logBuf.String(), cfg.BackupKeyring.Active.IDHex())

		// Unknown kid and nil keyring lookup
		var unknownID [BackupKeyIDLen]byte
		unknownID[0] = 0xff
		_, foundUnknown := cfg.BackupKeyring.Lookup(unknownID)
		assert.False(t, foundUnknown)
		var nilKR *BackupKeyring
		_, foundNil := nilKR.Lookup(wantID)
		assert.False(t, foundNil)
	})

	t.Run("FileLoadingPermissionsAndNewlineTrim", func(t *testing.T) {
		dir := t.TempDir()
		k1 := testB64Key(0x33)
		k2 := testB64Key(0x44)

		for _, tc := range []struct {
			name    string
			content string
			perm    os.FileMode
			wantErr string
		}{
			{name: "0600SingleLF", content: k1 + "\n", perm: 0o600},
			{name: "0400SingleCRLF", content: k1 + "\r\n", perm: 0o400},
			{name: "DoubleLFRejected", content: k1 + "\n\n", perm: 0o600, wantErr: "newline"},
			{name: "Insecure0644", content: k1 + "\n", perm: 0o644, wantErr: "insecure permissions"},
			{name: "Insecure0640", content: k1 + "\n", perm: 0o640, wantErr: "insecure permissions"},
			{name: "Insecure0604", content: k1 + "\n", perm: 0o604, wantErr: "insecure permissions"},
			{name: "Insecure0004", content: k1 + "\n", perm: 0o004, wantErr: "insecure permissions"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if runtime.GOOS == "windows" && strings.HasPrefix(tc.name, "Insecure") {
					t.Skip("POSIX permission bits are Unix-specific")
				}
				p := filepath.Join(dir, tc.name+".key")
				require.NoError(t, os.WriteFile(p, []byte(tc.content), 0o600))
				require.NoError(t, os.Chmod(p, tc.perm))

				cfg := Defaults()
				cfg.BackupEncryptionKeyFile = p
				kr, err := cfg.LoadBackupKeyring()
				if tc.wantErr != "" {
					require.Error(t, err)
					assert.ErrorContains(t, err, tc.wantErr)
					assert.NotContains(t, err.Error(), k1)
					return
				}
				require.NoError(t, err)
				require.NotNil(t, kr)
				assert.True(t, kr.HasActive)
			})
		}

		// Decryption keys file with 0600 and trailing newline
		decBytes, err := json.Marshal([]string{k2})
		require.NoError(t, err)
		decPath := filepath.Join(dir, "dec.json")
		require.NoError(t, os.WriteFile(decPath, append(decBytes, '\n'), 0o600))

		cfg := Defaults()
		cfg.BackupDecryptionKeysFile = decPath
		kr, err := cfg.LoadBackupKeyring()
		require.NoError(t, err)
		require.NotNil(t, kr)
		assert.False(t, kr.HasActive)
		assert.Len(t, kr.Decryption, 1)

		// Symlink rejected
		target := filepath.Join(dir, "real.key")
		require.NoError(t, os.WriteFile(target, []byte(k1), 0o600))
		link := filepath.Join(dir, "link.key")
		require.NoError(t, os.Symlink(target, link))
		cfgLink := Defaults()
		cfgLink.BackupEncryptionKeyFile = link
		_, err = cfgLink.LoadBackupKeyring()
		assert.ErrorContains(t, err, "symlink")

		// Directory rejected
		cfgDir := Defaults()
		cfgDir.BackupEncryptionKeyFile = dir
		_, err = cfgDir.LoadBackupKeyring()
		assert.ErrorContains(t, err, "regular file")

		// Oversized file > 64 KiB rejected
		bigPath := filepath.Join(dir, "big.key")
		require.NoError(t, os.WriteFile(bigPath, bytes.Repeat([]byte("A"), int(MaxBackupKeyFileBytes)+1), 0o600))
		cfgBig := Defaults()
		cfgBig.BackupEncryptionKeyFile = bigPath
		_, err = cfgBig.LoadBackupKeyring()
		assert.ErrorContains(t, err, "exceeds")
	})

	t.Run("MutualExclusivityAndInvalidKeyMaterial", func(t *testing.T) {
		valid := testB64Key(0x55)

		cfg := Defaults()
		cfg.BackupEncryptionKey = valid
		cfg.BackupEncryptionKeyFile = "/tmp/some-file"
		assert.ErrorContains(t, cfg.Validate(false), "mutually exclusive")

		cfg = Defaults()
		cfg.BackupDecryptionKeys = "[]"
		cfg.BackupDecryptionKeysFile = "/tmp/some-file"
		assert.ErrorContains(t, cfg.Validate(false), "mutually exclusive")

		unpadded := strings.TrimRight(valid, "=")
		shortKey := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{0x55}, 16))
		allZero := base64.StdEncoding.EncodeToString(make([]byte, BackupKeyLen))
		// Noncanonical padding bits in final base64 char before '=' (for 32 bytes, 32*8=256 bits -> 43 chars + '='; last char has 2 pad bits)
		nonCanonical := valid[:len(valid)-2] + "B="

		for _, tc := range []struct {
			name string
			raw  string
		}{
			{name: "InvalidBase64", raw: "not!valid!base64!"},
			{name: "UnpaddedBase64", raw: unpadded},
			{name: "NonCanonicalPadding", raw: nonCanonical},
			{name: "WrongLength", raw: shortKey},
			{name: "AllZeroKey", raw: allZero},
			{name: "InlineNewline", raw: valid + "\n"},
			{name: "WhitespaceOnly", raw: "   "},
		} {
			t.Run(tc.name, func(t *testing.T) {
				c := Defaults()
				c.BackupEncryptionKey = tc.raw
				err := c.Validate(false)
				require.Error(t, err)
				if strings.TrimSpace(tc.raw) != "" {
					assert.NotContains(t, err.Error(), strings.TrimSpace(tc.raw))
				}
			})
		}
	})

	t.Run("KeyringLimitsDuplicatesAndCollisions", func(t *testing.T) {
		// Exactly 8 decryption keys succeeds
		keys8 := make([]string, MaxBackupDecryptionKeys)
		for i := range keys8 {
			keys8[i] = testB64Key(byte(0x10 + i))
		}
		raw8, err := json.Marshal(keys8)
		require.NoError(t, err)

		cfg := Defaults()
		cfg.BackupEncryptionKey = testB64Key(0x99)
		cfg.BackupDecryptionKeys = string(raw8)
		kr, err := cfg.LoadBackupKeyring()
		require.NoError(t, err)
		assert.Len(t, kr.Decryption, MaxBackupDecryptionKeys)

		// 9 keys rejected
		keys9 := append(keys8, testB64Key(0x88))
		raw9, err := json.Marshal(keys9)
		require.NoError(t, err)
		cfg.BackupDecryptionKeys = string(raw9)
		_, err = cfg.LoadBackupKeyring()
		assert.ErrorContains(t, err, fmt.Sprintf("at most %d keys", MaxBackupDecryptionKeys))

		// Duplicate within decryption list rejected
		dupDec, _ := json.Marshal([]string{testB64Key(0x21), testB64Key(0x21)})
		cfg.BackupDecryptionKeys = string(dupDec)
		_, err = cfg.LoadBackupKeyring()
		assert.ErrorContains(t, err, "duplicate backup encryption key")

		// Duplicate matching active key rejected
		sameAsActive, _ := json.Marshal([]string{testB64Key(0x99)})
		cfg.BackupDecryptionKeys = string(sameAsActive)
		_, err = cfg.LoadBackupKeyring()
		assert.ErrorContains(t, err, "duplicate backup encryption key")

		// JSON null and trailing data rejected, empty [] accepted
		cfg.BackupEncryptionKey = ""
		cfg.BackupDecryptionKeys = "null"
		_, err = cfg.LoadBackupKeyring()
		assert.Error(t, err)

		cfg.BackupDecryptionKeys = "[] {}"
		_, err = cfg.LoadBackupKeyring()
		assert.ErrorContains(t, err, "trailing JSON")

		cfg.BackupDecryptionKeys = "[]"
		krEmpty, err := cfg.LoadBackupKeyring()
		require.NoError(t, err)
		assert.Nil(t, krEmpty)

		// Synthetic kid collision check
		kA := BackupKey{ID: [BackupKeyIDLen]byte{1, 2, 3}, Key: [BackupKeyLen]byte{1}}
		kB := BackupKey{ID: [BackupKeyIDLen]byte{1, 2, 3}, Key: [BackupKeyLen]byte{2}}
		err = validateKeyringCollisions(&BackupKeyring{Active: kA, HasActive: true, Decryption: []BackupKey{kB}})
		assert.ErrorContains(t, err, "collision")
	})

	t.Run("S3RequiresKeyButTrajectoryOnlyDoesNot", func(t *testing.T) {
		// Trajectory-only config succeeds without BACKUP_ENCRYPTION_KEY
		trajCfg := Defaults()
		trajCfg.TrajectoryEnabled = true
		trajCfg.TrajectoryS3Bucket = "traj-bucket"
		trajCfg.S3Bucket = ""
		trajCfg.S3Endpoint = "http://127.0.0.1:9000"
		trajCfg.S3AccessKey = "ak"
		trajCfg.S3SecretKey = "sk"
		assert.NoError(t, trajCfg.Validate(false))

		// S3 enabled with legacy V1 requires SECRET
		s3Cfg := Defaults()
		s3Cfg.S3Endpoint = "http://127.0.0.1:9000"
		s3Cfg.S3Bucket = "bob-backups"
		s3Cfg.S3AccessKey = "ak"
		s3Cfg.S3SecretKey = "sk"
		s3Cfg.BackupEncryptionKey = testB64Key(0xaa)
		s3Cfg.BackupAllowLegacyV1 = true
		s3Cfg.Secret = ""
		assert.ErrorContains(t, s3Cfg.Validate(false), "SECRET (or AUTH_SECRET) is required when BACKUP_ALLOW_LEGACY_V1 is enabled")

		s3Cfg.Secret = "legacy-secret"
		assert.NoError(t, s3Cfg.Validate(false))

		// Missing active key with populated historical keys and valid SECRET must still fail under S3
		histOnly := Defaults()
		histOnly.S3Endpoint = "http://127.0.0.1:9000"
		histOnly.S3Bucket = "bob-backups"
		histOnly.S3AccessKey = "ak"
		histOnly.S3SecretKey = "sk"
		histOnly.Secret = "legacy-secret"
		histJSON, _ := json.Marshal([]string{testB64Key(0xbb)})
		histOnly.BackupDecryptionKeys = string(histJSON)
		assert.ErrorContains(t, histOnly.Validate(false), "BACKUP_ENCRYPTION_KEY (or BACKUP_ENCRYPTION_KEY_FILE) is required")
	})

	t.Run("MalformedHistoricalJSONAndBooleanEnvDefaults", func(t *testing.T) {
		badZero, _ := json.Marshal([]string{base64.StdEncoding.EncodeToString(make([]byte, BackupKeyLen))})
		badNewline, _ := json.Marshal([]string{testB64Key(0x12) + "\n"})

		for _, raw := range []string{
			`["not-base64!"]`,
			string(badZero),
			`[123]`,
			string(badNewline),
		} {
			cfg := Defaults()
			cfg.BackupDecryptionKeys = raw
			_, err := cfg.LoadBackupKeyring()
			require.Error(t, err)
		}

		// Default false booleans
		t.Setenv("BACKUP_ALLOW_LEGACY_V1", "")
		t.Setenv("BACKUP_ALLOW_LEGACY_CI", "")
		t.Setenv("BACKUP_REQUIRE_EXISTING", "")
		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.False(t, cfg.BackupAllowLegacyV1)
		assert.False(t, cfg.BackupAllowLegacyCI)
		assert.False(t, cfg.BackupRequireExisting)

		// Invalid boolean env values rejected
		for _, envName := range []string{"BACKUP_ALLOW_LEGACY_V1", "BACKUP_ALLOW_LEGACY_CI", "BACKUP_REQUIRE_EXISTING"} {
			t.Setenv(envName, "maybe")
			_, err := LoadFromEnv()
			require.Error(t, err)
			t.Setenv(envName, "")
		}
	})
}

func TestEmbeddingConfig_EnvAndEffectiveResolution(t *testing.T) {
	t.Run("LoadFromEnv trims EMBEDDING_BASE_URL and EMBEDDING_API_KEY", func(t *testing.T) {
		t.Setenv("EMBEDDING_BASE_URL", "  https://generativelanguage.googleapis.com/v1beta/openai/  ")
		t.Setenv("EMBEDDING_API_KEY", "  emb-secret-key  ")
		t.Setenv("EMBEDDING_MODEL", "gemini-embedding-2")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, "https://generativelanguage.googleapis.com/v1beta/openai/", cfg.EmbeddingBaseURL)
		assert.Equal(t, "emb-secret-key", cfg.EmbeddingAPIKey)
		assert.Equal(t, "gemini-embedding-2", cfg.EmbeddingModel)
	})

	t.Run("EffectiveEmbeddingConfig matrix", func(t *testing.T) {
		cases := []struct {
			name        string
			cfg         Config
			wantBaseURL string
			wantAPIKey  string
			wantErrSub  string
		}{
			{
				name: "neither set inherits OpenAI",
				cfg: Config{
					OpenAIBaseURL: "https://api.openai.com/v1/",
					OpenAIAPIKey:  "sk-main",
				},
				wantBaseURL: "https://api.openai.com/v1/",
				wantAPIKey:  "sk-main",
			},
			{
				name: "neither set inherits Gemini fallback",
				cfg: Config{
					GeminiBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
					GeminiAPIKey:  "gm-main",
				},
				wantBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
				wantAPIKey:  "gm-main",
			},
			{
				name: "only api key set uses OpenAI base URL",
				cfg: Config{
					OpenAIBaseURL:   "https://api.openai.com/v1/",
					OpenAIAPIKey:    "sk-main",
					EmbeddingAPIKey: "sk-emb",
				},
				wantBaseURL: "https://api.openai.com/v1/",
				wantAPIKey:  "sk-emb",
			},
			{
				name: "same origin with default port equivalence inherits key",
				cfg: Config{
					OpenAIBaseURL:    "https://api.example.com/v1/",
					OpenAIAPIKey:     "sk-main",
					EmbeddingBaseURL: "https://api.example.com:443/embed/v1",
				},
				wantBaseURL: "https://api.example.com:443/embed/v1",
				wantAPIKey:  "sk-main",
			},
			{
				name: "same origin with explicit embedding key overrides",
				cfg: Config{
					OpenAIBaseURL:    "https://api.example.com/v1/",
					OpenAIAPIKey:     "sk-main",
					EmbeddingBaseURL: "https://api.example.com/custom/v1",
					EmbeddingAPIKey:  "sk-emb",
				},
				wantBaseURL: "https://api.example.com/custom/v1",
				wantAPIKey:  "sk-emb",
			},
			{
				name: "different remote origin with embedding key uses embedding values",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					OpenAIAPIKey:     "or-secret",
					EmbeddingBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
					EmbeddingAPIKey:  "gm-secret",
				},
				wantBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
				wantAPIKey:  "gm-secret",
			},
			{
				name: "different remote origin without embedding key fails closed",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					OpenAIAPIKey:     "or-secret",
					EmbeddingBaseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
				},
				wantErrSub: "EMBEDDING_API_KEY is required",
			},
			{
				name: "loopback localhost without key allows unauthenticated",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					OpenAIAPIKey:     "or-secret",
					EmbeddingBaseURL: "http://localhost:11434/v1",
				},
				wantBaseURL: "http://localhost:11434/v1",
				wantAPIKey:  "",
			},
			{
				name: "loopback ipv4 without key allows unauthenticated",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					OpenAIAPIKey:     "or-secret",
					EmbeddingBaseURL: "http://127.0.0.1:8080/v1",
				},
				wantBaseURL: "http://127.0.0.1:8080/v1",
				wantAPIKey:  "",
			},
			{
				name: "loopback ipv6 without key allows unauthenticated",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					OpenAIAPIKey:     "or-secret",
					EmbeddingBaseURL: "http://[::1]:8080/v1",
				},
				wantBaseURL: "http://[::1]:8080/v1",
				wantAPIKey:  "",
			},
			{
				name: "invalid scheme rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "ftp://files.example.com/v1",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "invalid EMBEDDING_BASE_URL",
			},
			{
				name: "malformed url rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "not-a-url",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "invalid EMBEDDING_BASE_URL",
			},
			{
				name: "missing hostname rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://:443/v1",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "invalid EMBEDDING_BASE_URL",
			},
			{
				name: "userinfo rejected without leaking password",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://alice:super-secret-pw@api.example.com/v1",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "userinfo",
			},
			{
				name: "query string rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://api.example.com/v1?foo=bar",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "query",
			},
			{
				name: "fragment rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://api.example.com/v1#frag",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "fragment",
			},
			{
				name: "empty trailing fragment rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://api.example.com/v1#",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "fragment",
			},
			{
				name: "empty port rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://api.example.com:/v1",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "empty port",
			},
			{
				name: "out of range port rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://api.example.com:70000/v1",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "port must be between 1 and 65535",
			},
			{
				name: "zero port rejected",
				cfg: Config{
					OpenAIBaseURL:    "https://openrouter.ai/api/v1/",
					EmbeddingBaseURL: "https://api.example.com:0/v1",
					EmbeddingAPIKey:  "k",
				},
				wantErrSub: "port must be between 1 and 65535",
			},
			{
				name: "ipv6 canonical same origin inherits key",
				cfg: Config{
					OpenAIBaseURL:    "http://[0:0:0:0:0:0:0:1]:8080/v1",
					OpenAIAPIKey:     "sk-ipv6",
					EmbeddingBaseURL: "http://[::1]:8080/embed",
				},
				wantBaseURL: "http://[::1]:8080/embed",
				wantAPIKey:  "sk-ipv6",
			},
			{
				name: "zero padded port same origin inherits key",
				cfg: Config{
					OpenAIBaseURL:    "http://127.0.0.1:8080/v1",
					OpenAIAPIKey:     "sk-port",
					EmbeddingBaseURL: "http://127.0.0.1:08080/embed",
				},
				wantBaseURL: "http://127.0.0.1:08080/embed",
				wantAPIKey:  "sk-port",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				baseURL, apiKey, err := tc.cfg.EffectiveEmbeddingConfig()
				if tc.wantErrSub != "" {
					require.ErrorContains(t, err, tc.wantErrSub)
					assert.NotContains(t, err.Error(), "super-secret-pw")
					assert.Empty(t, apiKey)
					return
				}
				require.NoError(t, err)
				assert.Equal(t, tc.wantBaseURL, baseURL)
				assert.Equal(t, tc.wantAPIKey, apiKey)
			})
		}
	})

	t.Run("Validate enforces embedding URL and cross-origin key rules", func(t *testing.T) {
		badURL := Defaults()
		badURL.EmbeddingBaseURL = "ftp://bad.example.com"
		badURL.EmbeddingModel = "none"
		assert.ErrorContains(t, badURL.Validate(false), "invalid EMBEDDING_BASE_URL")

		crossOrigin := Defaults()
		crossOrigin.OpenAIBaseURL = "https://openrouter.ai/api/v1/"
		crossOrigin.OpenAIAPIKey = "or-key"
		crossOrigin.EmbeddingBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		crossOrigin.EmbeddingModel = "gemini-embedding-2"
		assert.ErrorContains(t, crossOrigin.Validate(true), "EMBEDDING_API_KEY is required")

		for _, inactive := range []string{"", "none", "disabled", "off", "NONE"} {
			cfg := Defaults()
			cfg.OpenAIBaseURL = "https://openrouter.ai/api/v1/"
			cfg.OpenAIAPIKey = "or-key"
			cfg.EmbeddingBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
			cfg.EmbeddingModel = inactive
			assert.NoError(t, cfg.Validate(true), "inactive model %q should pass", inactive)
		}

		loopback := Defaults()
		loopback.OpenAIBaseURL = "https://openrouter.ai/api/v1/"
		loopback.OpenAIAPIKey = "or-key"
		loopback.EmbeddingBaseURL = "http://127.0.0.1:11434/v1"
		loopback.EmbeddingModel = "nomic-embed-text"
		assert.NoError(t, loopback.Validate(true))
	})

	t.Run("API keys redacted from JSON serialization", func(t *testing.T) {
		cfg := Defaults()
		cfg.OpenAIAPIKey = "secret-openai-value"
		cfg.GeminiAPIKey = "secret-gemini-value"
		cfg.EmbeddingAPIKey = "secret-embedding-value"
		cfg.SystemOneAPIKey = "secret-system1-value"

		encoded, err := json.Marshal(cfg)
		require.NoError(t, err)
		body := string(encoded)
		assert.NotContains(t, body, "secret-openai-value")
		assert.NotContains(t, body, "secret-gemini-value")
		assert.NotContains(t, body, "secret-embedding-value")
		assert.NotContains(t, body, "secret-system1-value")
	})

	t.Run("HasDedicatedEmbeddingEndpoint", func(t *testing.T) {
		cfg := Defaults()
		cfg.OpenAIBaseURL = "https://openrouter.ai/api/v1/"
		cfg.EmbeddingModel = "gemini-embedding-2"
		assert.False(t, cfg.HasDedicatedEmbeddingEndpoint())

		cfg.EmbeddingBaseURL = "https://openrouter.ai/api/v1"
		assert.False(t, cfg.HasDedicatedEmbeddingEndpoint())

		cfg.EmbeddingBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		assert.True(t, cfg.HasDedicatedEmbeddingEndpoint())

		cfg.EmbeddingModel = "none"
		assert.False(t, cfg.HasDedicatedEmbeddingEndpoint())
	})
}

func TestSystemOneProtocol_ValidationAndURLNormalization(t *testing.T) {
	t.Run("ValidateSystemOneProtocol and NormalizeSystemOneProtocol", func(t *testing.T) {
		for _, tc := range []struct {
			raw  string
			want string
		}{
			{"", "bob-s1"},
			{"  ", "bob-s1"},
			{"bob-s1", "bob-s1"},
			{" BOB-S1 ", "bob-s1"},
			{"jev", "jev"},
			{"  JEV  ", "jev"},
		} {
			require.NoError(t, ValidateSystemOneProtocol(tc.raw))
			got, err := NormalizeSystemOneProtocol(tc.raw)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		}

		for _, bad := range []string{"openai", "clef", "bob-s2", "v1"} {
			assert.ErrorContains(t, ValidateSystemOneProtocol(bad), "invalid SYSTEM1_PROTOCOL")
			_, err := NormalizeSystemOneProtocol(bad)
			assert.ErrorContains(t, err, "invalid SYSTEM1_PROTOCOL")
		}
	})

	t.Run("NormalizeSystemOneURLsForProtocol jev", func(t *testing.T) {
		cases := []struct {
			name    string
			raw     string
			wantAPI string
			wantErr string
		}{
			{
				name:    "bare origin",
				raw:     "https://api.example.com",
				wantAPI: "https://api.example.com/v1/systemone",
			},
			{
				name:    "origin with trailing slash",
				raw:     "https://api.example.com/",
				wantAPI: "https://api.example.com/v1/systemone",
			},
			{
				name:    "prefix path",
				raw:     "https://openrouter.ai/api",
				wantAPI: "https://openrouter.ai/api/v1/systemone",
			},
			{
				name:    "prefix path with trailing slash",
				raw:     "https://proxy.local/sub/",
				wantAPI: "https://proxy.local/sub/v1/systemone",
			},
			{
				name:    "explicit /v1 base avoids double /v1/v1",
				raw:     "https://api.example.com/v1",
				wantAPI: "https://api.example.com/v1/systemone",
			},
			{
				name:    "explicit /api/v1/ avoids double /v1/v1",
				raw:     "https://openrouter.ai/api/v1/",
				wantAPI: "https://openrouter.ai/api/v1/systemone",
			},
			{
				name:    "full endpoint kept verbatim",
				raw:     "https://api.example.com/v1/systemone",
				wantAPI: "https://api.example.com/v1/systemone",
			},
			{
				name:    "full endpoint trailing slash trimmed",
				raw:     "https://openrouter.ai/api/v1/systemone/",
				wantAPI: "https://openrouter.ai/api/v1/systemone",
			},
			{
				name:    "escaped path preserved",
				raw:     "https://proxy.local/a%2Fb/v1",
				wantAPI: "https://proxy.local/a%2Fb/v1/systemone",
			},
			{
				name:    "userinfo rejected without leaking secret",
				raw:     "https://alice:super-secret-pw@api.example.com/v1",
				wantErr: "userinfo",
			},
			{
				name:    "query rejected",
				raw:     "https://api.example.com/v1?foo=bar",
				wantErr: "query",
			},
			{
				name:    "fragment rejected",
				raw:     "https://api.example.com/v1#frag",
				wantErr: "fragment",
			},
			{
				name:    "invalid scheme rejected",
				raw:     "ftp://api.example.com",
				wantErr: "invalid URL scheme",
			},
			{
				name:    "empty port rejected",
				raw:     "https://api.example.com:/v1",
				wantErr: "empty port",
			},
			{
				name:    "out of range port rejected",
				raw:     "https://api.example.com:70000/v1",
				wantErr: "port must be between 1 and 65535",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				apiURL, healthURL, err := NormalizeSystemOneURLsForProtocol(tc.raw, SystemOneProtocolJev)
				if tc.wantErr != "" {
					require.ErrorContains(t, err, tc.wantErr)
					assert.NotContains(t, err.Error(), "super-secret-pw")
					return
				}
				require.NoError(t, err)
				assert.Equal(t, tc.wantAPI, apiURL)
				assert.Empty(t, healthURL)
			})
		}

		_, _, err := NormalizeSystemOneURLsForProtocol("https://api.example.com", "unknown")
		require.ErrorContains(t, err, "invalid SYSTEM1_PROTOCOL")
	})

	t.Run("LoadFromEnv and Validate rules for SYSTEM1_PROTOCOL=jev", func(t *testing.T) {
		t.Setenv("SYSTEM1_BASE_URL", "https://api.example.com/v1")
		t.Setenv("SYSTEM1_PROTOCOL", " JEV ")
		t.Setenv("SYSTEM1_MODEL", "")
		t.Setenv("SYSTEM1_EMBEDDINGS_ENABLED", "")

		cfgMissingModel, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, SystemOneProtocolJev, cfgMissingModel.SystemOneProtocol)
		assert.Equal(t, "", cfgMissingModel.SystemOneModel)
		assert.False(t, cfgMissingModel.SystemOneEmbeddingsEnabled)
		assert.ErrorContains(t, cfgMissingModel.Validate(false), "SYSTEM1_MODEL is required when SYSTEM1_PROTOCOL=jev")

		t.Setenv("SYSTEM1_MODEL", "clef-flash")
		cfgOK, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, "clef-flash", cfgOK.SystemOneModel)
		assert.False(t, cfgOK.SystemOneEmbeddingsEnabled)
		assert.NoError(t, cfgOK.Validate(false))

		t.Setenv("SYSTEM1_EMBEDDINGS_ENABLED", "true")
		cfgConflict, err := LoadFromEnv()
		require.NoError(t, err)
		assert.ErrorContains(t, cfgConflict.Validate(false), "EMBEDDING_*")
	})

	t.Run("invalid SYSTEM1_PROTOCOL fails even when SYSTEM1_BASE_URL is empty", func(t *testing.T) {
		cfg := Defaults()
		cfg.SystemOneBaseURL = ""
		cfg.SystemOneProtocol = "bogus"
		assert.ErrorContains(t, cfg.Validate(false), "invalid SYSTEM1_PROTOCOL")
	})

	t.Run("jev missing model or embeddings_enabled fails even when SYSTEM1_BASE_URL is empty", func(t *testing.T) {
		cfgNoModel := Defaults()
		cfgNoModel.SystemOneBaseURL = ""
		cfgNoModel.SystemOneProtocol = SystemOneProtocolJev
		cfgNoModel.SystemOneModel = ""
		cfgNoModel.SystemOneEmbeddingsEnabled = false
		assert.ErrorContains(t, cfgNoModel.Validate(false), "SYSTEM1_MODEL is required when SYSTEM1_PROTOCOL=jev")

		cfgEmb := Defaults()
		cfgEmb.SystemOneBaseURL = ""
		cfgEmb.SystemOneProtocol = SystemOneProtocolJev
		cfgEmb.SystemOneModel = "clef-flash"
		cfgEmb.SystemOneEmbeddingsEnabled = true
		assert.ErrorContains(t, cfgEmb.Validate(false), "EMBEDDING_*")
	})
}

func TestPhase5_PrimaryLoopbackTeacherAndRouterConfig(t *testing.T) {
	t.Run("PrimaryLLMConfigured allows loopback and rejects remote/google/empty", func(t *testing.T) {
		loopbackCases := []string{
			"http://127.0.0.1:15432/v1",
			"http://localhost:8080/v1/",
			"http://[::1]:8000/v1",
			"https://127.0.0.1:8443/v1",
		}
		for _, baseURL := range loopbackCases {
			cfg := Defaults()
			cfg.OpenAIAPIKey = ""
			cfg.GeminiAPIKey = ""
			cfg.OpenAIBaseURL = baseURL
			cfg.GeminiBaseURL = baseURL
			cfg.OpenAIModel = "qwen4-35B-A3B"
			assert.True(t, cfg.PrimaryLLMConfigured(), "loopback %s should pass", baseURL)
			assert.NoError(t, cfg.Validate(true), "Validate(true) for loopback %s", baseURL)
		}

		rejectedCases := []string{
			"",
			"https://generativelanguage.googleapis.com/v1beta/openai/",
			"https://openrouter.ai/api/v1",
			"http://192.168.1.50:8080/v1",
			"http://user:pass@127.0.0.1:8080/v1",
		}
		for _, baseURL := range rejectedCases {
			cfg := Defaults()
			cfg.OpenAIAPIKey = ""
			cfg.GeminiAPIKey = ""
			cfg.OpenAIBaseURL = baseURL
			cfg.GeminiBaseURL = baseURL
			cfg.OpenAIModel = "qwen4-35B-A3B"
			assert.False(t, cfg.PrimaryLLMConfigured(), "non-loopback %s should fail", baseURL)
			assert.ErrorContains(t, cfg.Validate(true), "OPENAI_API_KEY")
		}

		// Missing model still fails when loopback is keyless.
		noModel := Defaults()
		noModel.OpenAIAPIKey = ""
		noModel.GeminiAPIKey = ""
		noModel.OpenAIBaseURL = "http://127.0.0.1:15432/v1"
		noModel.OpenAIModel = ""
		noModel.GeminiModel = ""
		assert.ErrorContains(t, noModel.Validate(true), "OPENAI_MODEL")

		// Validate(false) management-only bootstrap remains unchanged.
		mgmt := Defaults()
		mgmt.OpenAIAPIKey = ""
		mgmt.GeminiAPIKey = ""
		mgmt.OpenAIBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		assert.NoError(t, mgmt.Validate(false))
	})

	t.Run("EffectiveTeacherConfig enforces SameOrigin secret isolation and loopback keyless", func(t *testing.T) {
		// Same origin inherits primary API key when teacher.api_key is unset.
		same := Defaults()
		same.OpenAIBaseURL = "https://api.example.com/v1/"
		same.OpenAIAPIKey = "primary-secret"
		same.TeacherModel = "teacher-large"
		tc, err := same.EffectiveTeacherConfig()
		require.NoError(t, err)
		assert.True(t, tc.Configured)
		assert.Equal(t, "primary-secret", tc.APIKey)
		assert.Equal(t, "https://api.example.com:443", tc.Origin)

		// Distinct remote origin NEVER inherits primary API key.
		cross := Defaults()
		cross.OpenAIBaseURL = "https://api.example.com/v1/"
		cross.OpenAIAPIKey = "primary-secret"
		cross.TeacherBaseURL = "https://openrouter.ai/api/v1"
		cross.TeacherModel = "anthropic/claude-sonnet"
		_, err = cross.EffectiveTeacherConfig()
		require.ErrorContains(t, err, "TEACHER_API_KEY is required")

		// Distinct remote origin with explicit key works and stays isolated.
		cross.TeacherAPIKey = "teacher-secret"
		tc, err = cross.EffectiveTeacherConfig()
		require.NoError(t, err)
		assert.Equal(t, "teacher-secret", tc.APIKey)
		assert.Equal(t, "https://openrouter.ai:443", tc.Origin)

		// Distinct loopback origin allows keyless teacher.
		loopback := Defaults()
		loopback.OpenAIBaseURL = "https://api.example.com/v1/"
		loopback.OpenAIAPIKey = "primary-secret"
		loopback.TeacherBaseURL = "http://127.0.0.1:9001/v1"
		loopback.TeacherModel = "local-teacher"
		tc, err = loopback.EffectiveTeacherConfig()
		require.NoError(t, err)
		assert.Empty(t, tc.APIKey)
		assert.Equal(t, "http://127.0.0.1:9001", tc.Origin)

		// Partial teacher config missing model fails.
		partial := Defaults()
		partial.TeacherBaseURL = "http://127.0.0.1:9001/v1"
		_, err = partial.EffectiveTeacherConfig()
		require.ErrorContains(t, err, "TEACHER_MODEL")

		// Userinfo/query/fragment rejected without leaking credentials.
		bad := Defaults()
		bad.TeacherBaseURL = "https://alice:super-secret@openrouter.ai/api/v1?x=1"
		bad.TeacherAPIKey = "k"
		bad.TeacherModel = "m"
		_, err = bad.EffectiveTeacherConfig()
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "super-secret")
	})

	t.Run("BuildTeacherLLMConfig clears primary aliases and preserves explicit-0 budget", func(t *testing.T) {
		cfg := Defaults()
		cfg.OpenAIBaseURL = "http://127.0.0.1:15432/v1/"
		cfg.OpenAIAPIKey = "primary-key"
		cfg.OpenAIModel = "qwen4-35B-A3B"
		cfg.GeminiBaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
		cfg.GeminiAPIKey = "gemini-key"
		cfg.GeminiModel = "gemini-3.8-flash"
		cfg.LLMAdapterID = "lora-v1"
		cfg.LLMReasoningEffort = "high"
		cfg.LLMReasoningBudgetTokens = 2048
		cfg.LLMReasoningBudgetExplicit = true
		cfg.LLMRequestTimeout = 10 * time.Minute
		cfg.LLMFirstByteTimeout = 1 * time.Minute

		cfg.TeacherBaseURL = "https://openrouter.ai/api/v1"
		cfg.TeacherAPIKey = "teacher-key"
		cfg.TeacherModel = "qwen/qwen4-235b"
		cfg.TeacherReasoningBudgetTokens = 0
		cfg.TeacherReasoningBudgetExplicit = true
		cfg.TeacherRequestTimeout = 2 * time.Minute
		cfg.TeacherFirstByteTimeout = 15 * time.Second

		teacherCfg, tc, err := cfg.BuildTeacherLLMConfig()
		require.NoError(t, err)
		require.True(t, tc.Configured)
		assert.Equal(t, "teacher-key", teacherCfg.OpenAIAPIKey)
		assert.Equal(t, "qwen/qwen4-235b", teacherCfg.OpenAIModel)
		assert.Empty(t, teacherCfg.GeminiAPIKey)
		assert.Empty(t, teacherCfg.GeminiBaseURL)
		assert.Empty(t, teacherCfg.GeminiModel)
		assert.Empty(t, teacherCfg.LLMAdapterID)
		assert.Empty(t, teacherCfg.LLMReasoningEffort)
		assert.Equal(t, 0, teacherCfg.LLMReasoningBudgetTokens)
		assert.True(t, teacherCfg.LLMReasoningBudgetExplicit)
		assert.Equal(t, 0, teacherCfg.EffectiveLLMReasoningBudgetTokens("qwen/qwen4-235b"))
		assert.Equal(t, 2*time.Minute, teacherCfg.LLMRequestTimeout)
		assert.Equal(t, 15*time.Second, teacherCfg.LLMFirstByteTimeout)
	})

	t.Run("LoadFromEnv parses adapter, teacher, and router settings and redacts TeacherAPIKey", func(t *testing.T) {
		t.Setenv("LLM_ADAPTER_ID", "bob-lora-v2")
		t.Setenv("TEACHER_BASE_URL", "https://openrouter.ai/api/v1")
		t.Setenv("TEACHER_API_KEY", "secret-teacher-value")
		t.Setenv("TEACHER_MODEL", "qwen/qwen4-235b")
		t.Setenv("TEACHER_REASONING_EFFORT", "medium")
		t.Setenv("TEACHER_REASONING_BUDGET_TOKENS", "0")
		t.Setenv("TEACHER_REQUEST_TIMEOUT", "3m")
		t.Setenv("TEACHER_FIRST_BYTE_TIMEOUT", "20s")
		t.Setenv("ROUTER_MODE", "AUTO")
		t.Setenv("ROUTER_ALLOW_PRIVATE", "true")
		t.Setenv("ROUTER_ESCALATE_ON_STALL", "true")

		cfg, err := LoadFromEnv()
		require.NoError(t, err)
		assert.Equal(t, "bob-lora-v2", cfg.LLMAdapterID)
		assert.Equal(t, "https://openrouter.ai/api/v1/", cfg.TeacherBaseURL)
		assert.Equal(t, "secret-teacher-value", cfg.TeacherAPIKey)
		assert.Equal(t, "qwen/qwen4-235b", cfg.TeacherModel)
		assert.Equal(t, "medium", cfg.TeacherReasoningEffort)
		assert.Equal(t, 0, cfg.TeacherReasoningBudgetTokens)
		assert.True(t, cfg.TeacherReasoningBudgetExplicit)
		assert.Equal(t, 3*time.Minute, cfg.TeacherRequestTimeout)
		assert.Equal(t, 20*time.Second, cfg.TeacherFirstByteTimeout)
		assert.Equal(t, RouterModeAuto, cfg.RouterMode)
		assert.True(t, cfg.RouterAllowPrivate)
		assert.True(t, cfg.RouterEscalateOnStall)

		encoded, err := json.Marshal(cfg)
		require.NoError(t, err)
		assert.NotContains(t, string(encoded), "secret-teacher-value")

		t.Setenv("ROUTER_MODE", "bogus")
		_, err = LoadFromEnv()
		assert.ErrorContains(t, err, "invalid ROUTER_MODE")
	})

	t.Run("sleep.proposer_allow_unauthenticated remains independent of loopback primary", func(t *testing.T) {
		cfg := Defaults()
		cfg.OpenAIAPIKey = ""
		cfg.GeminiAPIKey = ""
		cfg.OpenAIBaseURL = "http://127.0.0.1:15432/v1/"
		cfg.OpenAIModel = "qwen4-35B-A3B"
		cfg.SleepEnabled = true
		cfg.SleepProposerBaseURL = "http://127.0.0.1:9999/v1"
		cfg.SleepProposerAPIKey = ""
		cfg.SleepProposerAllowUnauthenticated = false

		assert.True(t, cfg.PrimaryLLMConfigured())
		assert.Error(t, cfg.Validate(true))
	})

	t.Run("Validate and ValidateCLI enforce identical teacher origin and missing-key rules", func(t *testing.T) {
		badCases := []struct {
			name    string
			mutate  func(*Config)
			wantErr string
		}{
			{
				name: "invalid teacher URL with userinfo",
				mutate: func(c *Config) {
					c.TeacherBaseURL = "https://user:pw@openrouter.ai/api/v1"
					c.TeacherAPIKey = "k"
					c.TeacherModel = "m"
				},
				wantErr: "userinfo",
			},
			{
				name: "cross-origin teacher missing API key",
				mutate: func(c *Config) {
					c.OpenAIBaseURL = "https://api.example.com/v1/"
					c.OpenAIAPIKey = "primary-key"
					c.TeacherBaseURL = "https://openrouter.ai/api/v1"
					c.TeacherAPIKey = ""
					c.TeacherModel = "teacher-m"
				},
				wantErr: "TEACHER_API_KEY is required",
			},
		}
		for _, tc := range badCases {
			t.Run(tc.name, func(t *testing.T) {
				cfg1 := Defaults()
				cfg1.OpenAIBaseURL = "http://127.0.0.1:8080/v1/"
				cfg1.OpenAIModel = "qwen4-35B-A3B"
				cfg1.SandboxEnabled = false
				tc.mutate(cfg1)

				cfg2 := *cfg1
				assert.ErrorContains(t, cfg1.Validate(true), tc.wantErr)
				assert.ErrorContains(t, cfg2.ValidateCLI(), tc.wantErr)
			})
		}
	})
}

func TestLLMMaxTokens(t *testing.T) {
	t.Setenv("LLM_MAX_TOKENS", "512")
	cfg, err := LoadFromEnv()
	require.NoError(t, err)
	assert.Equal(t, 512, cfg.LLMMaxTokens)
	for _, invalid := range []string{"-1", "bad"} {
		t.Setenv("LLM_MAX_TOKENS", invalid)
		_, err = LoadFromEnv()
		assert.ErrorContains(t, err, "LLM_MAX_TOKENS")
	}
	t.Setenv("LLM_MAX_TOKENS", "")
	path := filepath.Join(t.TempDir(), "config.yaml")
	for _, limit := range []int{0, 256, -1} {
		data := fmt.Sprintf("llm:\n  api_key: test\n  model: test\n  max_tokens: %d\n", limit)
		require.NoError(t, os.WriteFile(path, []byte(data), 0600))
		cfg, err = LoadFromFile(path)
		require.NoError(t, err)
		assert.Equal(t, limit, cfg.LLMMaxTokens)
		if limit < 0 {
			assert.ErrorContains(t, cfg.ValidateCLI(), "max_tokens")
		}
	}
}
