package main

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"bob/internal/backup"
	bobconfig "bob/internal/config"
	"bob/internal/fsm"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/objectstore"
	"bob/internal/sleep"
	"bob/internal/store"
	"bob/internal/trajectory"

	_ "modernc.org/sqlite"
)

type backupMeta struct {
	Format       string `json:"format"`
	Prefix       string `json:"prefix"`
	GenerationID string `json:"generation_id,omitempty"`
	Revision     uint64 `json:"revision,omitempty"`
	DatabaseCnt  int    `json:"database_count,omitempty"`
}

type dbClassStat struct {
	Class string `json:"class"`
	Count int    `json:"count"`
	Bytes int64  `json:"bytes"`
}

type sqlitePipelineStats struct {
	RowCount            int            `json:"row_count"`
	ExportedRows        int            `json:"exported_rows"`
	UnexportedRows      int            `json:"unexported_rows"`
	ApprovedRows        int            `json:"approved_rows"`
	ApprovedUnexported  int            `json:"approved_unexported"`
	StatusCounts        map[string]int `json:"status_counts"`
	ConsolidationCounts map[string]int `json:"consolidation_counts,omitempty"`
	LegacySchemaDBs     int            `json:"legacy_schema_dbs,omitempty"`
	ParseErrors         int            `json:"parse_errors,omitempty"`
}

type tokenDistSummary struct {
	Count int     `json:"count"`
	Sum   int64   `json:"sum"`
	P50   float64 `json:"p50"`
	P95   float64 `json:"p95"`
	Max   int     `json:"max"`
}

type llmEventStats struct {
	TotalCalls       int              `json:"total_calls"`
	WithUsage        int              `json:"with_usage"`
	PromptTokens     tokenDistSummary `json:"prompt_tokens"`
	CompletionTokens tokenDistSummary `json:"completion_tokens"`
	TotalTokens      tokenDistSummary `json:"total_tokens"`
	WithReasoning    int              `json:"with_reasoning"`
	ReasoningChars   tokenDistSummary `json:"reasoning_chars"`
	WithToolCalls    int              `json:"with_tool_calls"`
	ByTier           map[string]int   `json:"by_tier"`
	ByModel          map[string]int   `json:"by_model"`
	ByAdapterID      map[string]int   `json:"by_adapter_id,omitempty"`
	ParseErrors      int              `json:"parse_errors,omitempty"`
}

type compactionEventStats struct {
	TotalProbes             int              `json:"total_probes"`
	ShouldCompactTrue       int              `json:"should_compact_true"`
	ShouldCompactFalse      int              `json:"should_compact_false"`
	RubricVerdicts          map[string]int   `json:"rubric_verdicts"`
	DecisionSources         map[string]int   `json:"decision_sources"`
	InputBytes              tokenDistSummary `json:"input_bytes"`
	OutputBytes             tokenDistSummary `json:"output_bytes"`
	AvgCompressionRatio     float64          `json:"avg_compression_ratio"`
	System1LatencyMs        tokenDistSummary `json:"system1_latency_ms"`
	SummarizerLatencyMs     tokenDistSummary `json:"summarizer_latency_ms"`
	CompactedTrajectories   int              `json:"compacted_trajectories"`
	PostCompactionRecallCnt int              `json:"post_compaction_recall_trajectories"`
	ParseErrors             int              `json:"parse_errors,omitempty"`
}

type system1TaskStats struct {
	Task                string           `json:"task"`
	TotalProbes         int              `json:"total_probes"`
	Choices             map[string]int   `json:"choices"`
	AppliedActions      map[string]int   `json:"applied_actions"`
	HeuristicActions    map[string]int   `json:"heuristic_actions"`
	ShadowMode          int              `json:"shadow_mode"`
	FallbackUsed        int              `json:"fallback_used"`
	Truncated           int              `json:"truncated"`
	CacheHit            int              `json:"cache_hit"`
	CalibrationApplied  int              `json:"calibration_applied"`
	CalibrationProfiles map[string]int   `json:"calibration_profiles"`
	MismatchReasons     map[string]int   `json:"mismatch_reasons,omitempty"`
	DeferReasons        map[string]int   `json:"defer_reasons,omitempty"`
	ErrorCount          int              `json:"error_count"`
	PrefixTokens        tokenDistSummary `json:"prefix_tokens"`
	LatencyMs           tokenDistSummary `json:"latency_ms"`
}

type modelRouteEventStats struct {
	TotalEvents  int              `json:"total_events"`
	Phases       map[string]int   `json:"phases"`
	Transitions  map[string]int   `json:"transitions"`
	Outcomes     map[string]int   `json:"outcomes"`
	Reasons      map[string]int   `json:"reasons"`
	ErrorClasses map[string]int   `json:"error_classes,omitempty"`
	LatencyMs    tokenDistSummary `json:"latency_ms"`
	ParseErrors  int              `json:"parse_errors,omitempty"`
}

type eventOutboxStats struct {
	EventTypeCounts map[string]int       `json:"event_type_counts"`
	LLMResponses    llmEventStats        `json:"llm_responses"`
	Compactions     compactionEventStats `json:"compactions"`
	System1ByTask   []system1TaskStats   `json:"system1_by_task,omitempty"`
	System1Errors   int                  `json:"system1_parse_errors,omitempty"`
	ModelRoutes     modelRouteEventStats `json:"model_routes"`
}

type feedbackTableStats struct {
	Total    int `json:"total"`
	Positive int `json:"positive"`
	Neutral  int `json:"neutral"`
	Negative int `json:"negative"`
	WithNote int `json:"with_note"`
}

type fsmStats struct {
	RunsTotal          int            `json:"runs_total"`
	RunStatuses        map[string]int `json:"run_statuses,omitempty"`
	RunTypes           map[string]int `json:"run_types,omitempty"`
	ActiveTiers        map[string]int `json:"active_tiers,omitempty"`
	PrivacySensitivity map[string]int `json:"privacy_sensitivity,omitempty"`
	Iterations         intSummary     `json:"iterations"`
	StepsTotal         int            `json:"steps_total"`
	StepTools          map[string]int `json:"step_tools,omitempty"`
	StepStatuses       map[string]int `json:"step_statuses,omitempty"`
	CompactionsTotal   int            `json:"compactions_total"`
	CompactionVerdicts map[string]int `json:"compaction_verdicts,omitempty"`
}

type sqliteAuditSection struct {
	Backup         *backupMeta         `json:"backup,omitempty"`
	Databases      []dbClassStat       `json:"databases"`
	TotalDBs       int                 `json:"total_dbs"`
	TotalDBBytes   int64               `json:"total_db_bytes"`
	SkippedFiles   int                 `json:"skipped_files,omitempty"`
	Pipeline       sqlitePipelineStats `json:"pipeline"`
	Events         eventOutboxStats    `json:"events"`
	FeedbackTable  feedbackTableStats  `json:"feedback_table"`
	FSM            fsmStats            `json:"fsm"`
	KnowledgeItems map[string]int      `json:"knowledge_items,omitempty"`
	SleepRuns      map[string]int      `json:"sleep_runs,omitempty"`
	SleepTriggers  map[string]int      `json:"sleep_triggers,omitempty"`
}

type dbTrajRecord struct {
	id                  string
	revision            int
	exportedRevision    int
	status              string
	consolidationStatus string
	exportApproved      bool
	privacyLevel        string
	createdDate         string
	sizeBytes           int64
	traj                *trajectory.Trajectory
}

func resolveBackupConfig(env map[string]string, dataDir string) (*bobconfig.Config, *objectstore.Client, error) {
	endpoint := firstNonEmpty(env, "S3_ENDPOINT", "R2_ENDPOINT", "AWS_ENDPOINT_URL")
	region := firstNonEmpty(env, "S3_REGION", "AWS_REGION", "AWS_DEFAULT_REGION")
	if region == "" {
		region = defaultRegion
	}
	bucket := firstNonEmpty(env, "S3_BUCKET", "R2_BUCKET")
	accessKey := firstNonEmpty(env, "S3_ACCESS_KEY", "R2_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID")
	secretKey := firstNonEmpty(env, "S3_SECRET_KEY", "R2_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY")

	pathStyle := true
	if raw := strings.ToLower(strings.TrimSpace(env["S3_PATH_STYLE"])); raw != "" {
		switch raw {
		case "true", "1":
			pathStyle = true
		case "false", "0":
			pathStyle = false
		default:
			return nil, nil, errors.New("invalid S3_PATH_STYLE value (expected true/false/1/0)")
		}
	}

	var missing []string
	if endpoint == "" {
		missing = append(missing, "S3_ENDPOINT")
	}
	if bucket == "" {
		missing = append(missing, "S3_BUCKET")
	}
	if accessKey == "" {
		missing = append(missing, "S3_ACCESS_KEY")
	}
	if secretKey == "" {
		missing = append(missing, "S3_SECRET_KEY")
	}
	if len(missing) > 0 {
		return nil, nil, fmt.Errorf("missing required S3/R2 backup variables: %s", strings.Join(missing, ", "))
	}

	cfg := bobconfig.Defaults()
	cfg.DataDir = dataDir
	cfg.S3Endpoint = endpoint
	cfg.S3Region = region
	cfg.S3Bucket = bucket
	cfg.S3AccessKey = accessKey
	cfg.S3SecretKey = secretKey
	cfg.S3PathStyle = pathStyle

	backupPrefix := strings.TrimSpace(env["S3_BACKUP_PREFIX"])
	if backupPrefix != "" {
		cfg.S3BackupPrefix = normalizePrefix(backupPrefix)
	} else {
		cfg.S3BackupPrefix = "bob_agent/"
	}

	cfg.BackupEncryptionKey = env["BACKUP_ENCRYPTION_KEY"]
	cfg.BackupEncryptionKeyFile = strings.TrimSpace(env["BACKUP_ENCRYPTION_KEY_FILE"])
	cfg.BackupDecryptionKeys = env["BACKUP_DECRYPTION_KEYS"]
	cfg.BackupDecryptionKeysFile = strings.TrimSpace(env["BACKUP_DECRYPTION_KEYS_FILE"])
	cfg.Secret = firstNonEmpty(env, "SECRET", "AUTH_SECRET")

	if raw := strings.ToLower(strings.TrimSpace(env["BACKUP_ALLOW_LEGACY_V1"])); raw == "true" || raw == "1" {
		cfg.BackupAllowLegacyV1 = true
	}
	if raw := strings.ToLower(strings.TrimSpace(env["BACKUP_ALLOW_LEGACY_CI"])); raw == "true" || raw == "1" {
		cfg.BackupAllowLegacyCI = true
	}
	if raw := strings.ToLower(strings.TrimSpace(env["BACKUP_REQUIRE_EXISTING"])); raw == "true" || raw == "1" {
		cfg.BackupRequireExisting = true
	}

	client, err := objectstore.New(objectstore.Config{
		Endpoint:   cfg.S3Endpoint,
		Region:     cfg.S3Region,
		Bucket:     cfg.S3Bucket,
		AccessKey:  cfg.S3AccessKey,
		SecretKey:  cfg.S3SecretKey,
		PathStyle:  cfg.S3PathStyle,
		HTTPClient: &http.Client{Timeout: httpTimeout},
	})
	if err != nil {
		return nil, nil, fmt.Errorf("init backup objectstore client: %w", err)
	}
	if client == nil {
		return nil, nil, errors.New("backup objectstore client is nil")
	}

	return cfg, client, nil
}

func runBackupSQLiteAudit(ctx context.Context, cfg config) (*auditReport, error) {
	var envMap map[string]string
	if cfg.envFile != "" {
		parsed, err := parseSecretFile(cfg.envFile)
		if err != nil {
			return nil, err
		}
		envMap = parsed
	} else {
		envMap = processEnvMap()
	}

	tmpDir, err := os.MkdirTemp("", "bob-trace-audit-*")
	if err != nil {
		return nil, fmt.Errorf("create temp backup dir: %w", err)
	}
	if chmodErr := os.Chmod(tmpDir, 0o700); chmodErr != nil {
		_ = os.RemoveAll(tmpDir)
		return nil, fmt.Errorf("chmod temp backup dir: %w", chmodErr)
	}
	defer func() {
		_ = os.RemoveAll(tmpDir)
	}()

	bobCfg, objClient, err := resolveBackupConfig(envMap, tmpDir)
	if err != nil {
		return nil, err
	}

	meta := &backupMeta{
		Prefix: bobCfg.S3BackupPrefix,
	}

	manifest, verifyErr := backup.VerifyBackup(ctx, bobCfg, objClient, tmpDir)
	if verifyErr == nil && manifest != nil {
		meta.Format = "bobb_v2"
		meta.GenerationID = manifest.CurrentGeneration
		meta.Revision = manifest.Revision
		if len(manifest.Generations) > 0 {
			meta.DatabaseCnt = len(manifest.Generations[0].Databases)
		}
		return runSQLiteDirAudit(ctx, cfg, tmpDir, meta)
	}

	// Only fall back to legacy v1 when v2 manifest/key is absent and SECRET/AUTH_SECRET is provided.
	if shouldFallbackLegacyV1(verifyErr, bobCfg) {
		bobCfg.BackupAllowLegacyV1 = true
		recovered, recErr := backup.RecoverDBsIfMissing(ctx, bobCfg, objClient, false)
		if recErr == nil && recovered {
			meta.Format = "legacy_v1"
			return runSQLiteDirAudit(ctx, cfg, tmpDir, meta)
		}
		if recErr != nil {
			return nil, fmt.Errorf("backup restore failed (v2: %s; legacy_v1: %s)", sanitizeBackupErr(verifyErr), sanitizeBackupErr(recErr))
		}
	}

	return nil, fmt.Errorf("backup restore failed: %s", sanitizeBackupErr(verifyErr))
}

func shouldFallbackLegacyV1(verifyErr error, cfg *bobconfig.Config) bool {
	if verifyErr == nil || cfg == nil || strings.TrimSpace(cfg.Secret) == "" {
		return false
	}
	msg := strings.ToLower(verifyErr.Error())
	return strings.Contains(msg, "manifest.bobb not found") ||
		strings.Contains(msg, "backup_encryption_key") ||
		strings.Contains(msg, "backup_decryption_keys")
}

func sanitizeBackupErr(err error) string {
	if err == nil {
		return ""
	}
	// Strip any path that might contain temporary dirs or sensitive strings; keep concise error text.
	s := err.Error()
	s = strings.ReplaceAll(s, "\n", " ")
	if len(s) > 240 {
		s = s[:240]
	}
	return s
}

func classifyDBFile(name string) string {
	lower := strings.ToLower(name)
	switch {
	case lower == "bob.db":
		return "bob.db"
	case lower == "townhall.db":
		return "townhall.db"
	case strings.HasPrefix(lower, "dm_"):
		return "dm_db"
	default:
		return "other_db"
	}
}

func parseSQLiteDate(raw sql.NullString, fallback time.Time) string {
	if raw.Valid {
		s := strings.TrimSpace(raw.String)
		if len(s) >= 10 && dateRegex.MatchString(s[:10]) {
			return s[:10]
		}
		if ts, err := strconv.ParseInt(s, 10, 64); err == nil && ts > 0 {
			return time.Unix(ts, 0).UTC().Format("2006-01-02")
		}
	}
	if !fallback.IsZero() {
		return fallback.UTC().Format("2006-01-02")
	}
	return ""
}

func summarizeInt64Dist(vals []int) tokenDistSummary {
	if len(vals) == 0 {
		return tokenDistSummary{}
	}
	fvals := make([]float64, len(vals))
	var sum int64
	maxVal := vals[0]
	for i, v := range vals {
		fvals[i] = float64(v)
		sum += int64(v)
		if v > maxVal {
			maxVal = v
		}
	}
	sort.Float64s(fvals)
	return tokenDistSummary{
		Count: len(vals),
		Sum:   sum,
		P50:   percentileSortedFloat(fvals, 0.50),
		P95:   percentileSortedFloat(fvals, 0.95),
		Max:   maxVal,
	}
}

func runSQLiteDirAudit(ctx context.Context, cfg config, dir string, meta *backupMeta) (*auditReport, error) {
	return auditSQLiteDir(ctx, cfg, dir, meta)
}

type system1Accum struct {
	task                string
	total               int
	choices             map[string]int
	appliedActions      map[string]int
	heuristicActions    map[string]int
	shadowMode          int
	fallbackUsed        int
	truncated           int
	cacheHit            int
	calibrationApplied  int
	calibrationProfiles map[string]int
	mismatchReasons     map[string]int
	deferReasons        map[string]int
	errorCount          int
	prefixTokens        []int
	latencies           []int
}

func newSystem1Accum(task string) *system1Accum {
	return &system1Accum{
		task:                task,
		choices:             make(map[string]int),
		appliedActions:      make(map[string]int),
		heuristicActions:    make(map[string]int),
		calibrationProfiles: make(map[string]int),
		mismatchReasons:     make(map[string]int),
		deferReasons:        make(map[string]int),
	}
}

func auditSQLiteDir(ctx context.Context, cfg config, dir string, meta *backupMeta) (*auditReport, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read sqlite dir: %w", err)
	}

	section := &sqliteAuditSection{
		Backup: meta,
		Pipeline: sqlitePipelineStats{
			StatusCounts:        make(map[string]int),
			ConsolidationCounts: make(map[string]int),
		},
		Events: eventOutboxStats{
			EventTypeCounts: make(map[string]int),
			LLMResponses: llmEventStats{
				ByTier:      make(map[string]int),
				ByModel:     make(map[string]int),
				ByAdapterID: make(map[string]int),
			},
			Compactions: compactionEventStats{
				RubricVerdicts:  make(map[string]int),
				DecisionSources: make(map[string]int),
			},
			ModelRoutes: modelRouteEventStats{
				Phases:       make(map[string]int),
				Transitions:  make(map[string]int),
				Outcomes:     make(map[string]int),
				Reasons:      make(map[string]int),
				ErrorClasses: make(map[string]int),
			},
		},
		FSM: fsmStats{
			RunStatuses:        make(map[string]int),
			RunTypes:           make(map[string]int),
			ActiveTiers:        make(map[string]int),
			PrivacySensitivity: make(map[string]int),
			StepTools:          make(map[string]int),
			StepStatuses:       make(map[string]int),
			CompactionVerdicts: make(map[string]int),
		},
		KnowledgeItems: make(map[string]int),
		SleepRuns:      make(map[string]int),
		SleepTriggers:  make(map[string]int),
	}

	dbClassMap := make(map[string]*dbClassStat)
	var dbPaths []string
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(name), ".db") {
			continue
		}
		fullPath := filepath.Join(dir, name)
		linfo, lerr := os.Lstat(fullPath)
		if lerr != nil || linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
			section.SkippedFiles++
			continue
		}
		if !backup.HasSQLiteMagic(fullPath) {
			section.SkippedFiles++
			continue
		}
		cls := classifyDBFile(name)
		stat, ok := dbClassMap[cls]
		if !ok {
			stat = &dbClassStat{Class: cls}
			dbClassMap[cls] = stat
		}
		stat.Count++
		stat.Bytes += linfo.Size()
		section.TotalDBs++
		section.TotalDBBytes += linfo.Size()
		dbPaths = append(dbPaths, fullPath)
	}
	sort.Strings(dbPaths)
	for _, stat := range dbClassMap {
		section.Databases = append(section.Databases, *stat)
	}
	sort.Slice(section.Databases, func(i, j int) bool {
		return section.Databases[i].Class < section.Databases[j].Class
	})

	// Collect trajectories across all DBs and deduplicate by ID keeping highest revision.
	bestTrajs := make(map[string]dbTrajRecord)
	revSeen := make(map[string]int)
	var totalBytes int64
	var maxRev int
	var rawMatched int

	// Accumulators for events & FSM
	var promptToks, compToks, totalToks, reasonChars []int
	var compInBytes, compOutBytes, compS1Lat, compSumLat []int
	var compRatioSum float64
	var compRatioCnt int
	var routeLats []int
	var fsmIters []int
	s1ByTask := make(map[string]*system1Accum)
	compactedTrajIDs := make(map[string]bool)
	recallTrajIDs := make(map[string]bool)
	var diagComps []diagCompactionEvent
	var diagS1 []diagSystem1Event
	knowledgeDB := knowledgeDiag{
		ItemScopes:            make(map[string]int),
		SkillVersionStatuses:  make(map[string]int),
		MemoryVersionStatuses: make(map[string]int),
	}

	type rawEventRow struct {
		dbIdx     int
		trajID    string
		eventType string
		phase     string
		payload   []byte
	}
	var allEvents []rawEventRow

	for dbIdx, dbPath := range dbPaths {
		absPath, absErr := filepath.Abs(dbPath)
		if absErr != nil {
			continue
		}
		dsn := fmt.Sprintf("file:%s?mode=ro", absPath)
		db, openErr := sql.Open("sqlite", dsn)
		if openErr != nil {
			return nil, fmt.Errorf("open sqlite db: %w", openErr)
		}

		tables, tErr := listSQLiteTables(ctx, db)
		if tErr != nil {
			_ = db.Close()
			return nil, fmt.Errorf("list sqlite tables: %w", tErr)
		}

		if tables["agent_trajectories"] {
			hasConsolidation, cErr := tableHasColumn(ctx, db, "agent_trajectories", "consolidation_status")
			if cErr != nil {
				_ = db.Close()
				return nil, fmt.Errorf("inspect agent_trajectories schema: %w", cErr)
			}
			if !hasConsolidation {
				section.Pipeline.LegacySchemaDBs++
			}
			rows, qErr := scanTrajectoriesTable(ctx, db, hasConsolidation)
			if qErr != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query agent_trajectories: %w", qErr)
			}
			for _, rec := range rows {
				rawMatched++
				totalBytes += rec.sizeBytes
				if rec.revision > maxRev {
					maxRev = rec.revision
				}
				revSeen[rec.id]++
				prev, exists := bestTrajs[rec.id]
				if !exists || rec.revision > prev.revision {
					bestTrajs[rec.id] = rec
				}
			}
		}

		if tables["agent_trajectory_events"] {
			evRows, evErr := scanEventsTable(ctx, db, dbIdx)
			if evErr != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query agent_trajectory_events: %w", evErr)
			}
			for _, ev := range evRows {
				allEvents = append(allEvents, rawEventRow(ev))
			}
		}

		if tables["agent_trajectory_feedback"] {
			if err := scanFeedbackTable(ctx, db, &section.FeedbackTable); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query agent_trajectory_feedback: %w", err)
			}
		}

		if tables["fsm_runs"] {
			iters, err := scanFSMRuns(ctx, db, &section.FSM)
			if err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query fsm_runs: %w", err)
			}
			fsmIters = append(fsmIters, iters...)
		}
		if tables["fsm_steps"] {
			if err := scanFSMSteps(ctx, db, &section.FSM); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query fsm_steps: %w", err)
			}
		}
		if tables["fsm_compactions"] {
			if err := scanFSMCompactions(ctx, db, &section.FSM); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query fsm_compactions: %w", err)
			}
		}
		if tables["knowledge_items"] {
			if err := scanKnowledgeItems(ctx, db, section.KnowledgeItems); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query knowledge_items: %w", err)
			}
		}
		if cfg.diagnose {
			if err := scanKnowledgeDiag(ctx, db, tables, &knowledgeDB); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query knowledge diagnostics: %w", err)
			}
		}
		if tables["sleep_runs"] {
			if err := scanSleepRuns(ctx, db, section.SleepRuns, section.SleepTriggers); err != nil {
				_ = db.Close()
				return nil, fmt.Errorf("query sleep_runs: %w", err)
			}
		}

		_ = db.Close()
	}

	// Build inventory & filter selected trajectories.
	inv := inventoryReport{
		RawMatchedObjects:  rawMatched,
		UniqueTrajectories: len(bestTrajs),
		MaxRevision:        maxRev,
		TotalBucketBytes:   totalBytes,
		DownloadedBytes:    totalBytes,
		PayloadFormats:     make(map[string]int),
		MonthlyCounts:      make(map[string]int),
		RecentDailyCounts:  make(map[string]int),
	}

	selected := make([]dbTrajRecord, 0, len(bestTrajs))
	for id, rec := range bestTrajs {
		if rec.revision > 1 || revSeen[id] > 1 {
			inv.MultiRevisionCount++
		}
		if cfg.since != "" && rec.createdDate < cfg.since {
			continue
		}
		if cfg.until != "" && rec.createdDate > cfg.until {
			continue
		}
		selected = append(selected, rec)
	}
	sort.Slice(selected, func(i, j int) bool {
		if selected[i].createdDate != selected[j].createdDate {
			return selected[i].createdDate > selected[j].createdDate
		}
		return selected[i].id < selected[j].id
	})
	if cfg.maxObjects > 0 && len(selected) > cfg.maxObjects {
		selected = selected[:cfg.maxObjects]
	}
	inv.SelectedForAudit = len(selected)

	selectedIDs := make(map[string]bool, len(selected))
	trajDateByID := make(map[string]string, len(selected))
	filtered := cfg.since != "" || cfg.until != "" || cfg.maxObjects > 0
	results := make([]fetchResult, 0, len(selected))

	for _, rec := range selected {
		selectedIDs[rec.id] = true
		trajDateByID[rec.id] = rec.createdDate
		if rec.createdDate != "" {
			if inv.KeyDateMin == "" || rec.createdDate < inv.KeyDateMin {
				inv.KeyDateMin = rec.createdDate
			}
			if inv.KeyDateMax == "" || rec.createdDate > inv.KeyDateMax {
				inv.KeyDateMax = rec.createdDate
			}
		}

		section.Pipeline.RowCount++
		section.Pipeline.StatusCounts[labelOrUnknown(rec.status)]++
		if rec.exportedRevision > 0 {
			section.Pipeline.ExportedRows++
		} else {
			section.Pipeline.UnexportedRows++
		}
		if rec.exportApproved {
			section.Pipeline.ApprovedRows++
			if rec.exportedRevision == 0 {
				section.Pipeline.ApprovedUnexported++
			}
		}
		if rec.consolidationStatus != "" {
			section.Pipeline.ConsolidationCounts[rec.consolidationStatus]++
		}

		if rec.traj == nil {
			section.Pipeline.ParseErrors++
			results = append(results, fetchResult{
				key:        parsedKey{Date: rec.createdDate, TrajectoryID: rec.id, Revision: rec.revision},
				format:     formatParseError,
				bytesRead:  0,
				errSummary: "invalid_json",
			})
			continue
		}

		for _, s := range rec.traj.Steps {
			if strings.TrimSpace(s.Action) == "recall_task_history" {
				recallTrajIDs[rec.id] = true
				break
			}
		}

		results = append(results, fetchResult{
			key:       parsedKey{Date: rec.createdDate, TrajectoryID: rec.id, Revision: rec.revision},
			format:    formatPlaintextJSON,
			bytesRead: 0,
			traj:      rec.traj,
		})
	}

	// Process events (filtered by selectedIDs when a date/cap filter is active).
	for _, ev := range allEvents {
		if filtered && !selectedIDs[ev.trajID] {
			continue
		}
		evType := labelOrUnknown(ev.eventType)
		section.Events.EventTypeCounts[evType]++

		switch evType {
		case trajectory.EventTypeLLMResponse:
			var pl trajectory.LLMResponsePayload
			if err := json.Unmarshal(ev.payload, &pl); err != nil {
				section.Events.LLMResponses.ParseErrors++
				continue
			}
			section.Events.LLMResponses.TotalCalls++
			section.Events.LLMResponses.ByTier[labelOrUnknown(pl.Tier)]++
			section.Events.LLMResponses.ByModel[labelOrUnknown(pl.Model)]++
			if strings.TrimSpace(pl.AdapterID) != "" {
				section.Events.LLMResponses.ByAdapterID[strings.TrimSpace(pl.AdapterID)]++
			}
			if pl.PromptTokens != nil || pl.CompletionTokens != nil || pl.TotalTokens != nil {
				section.Events.LLMResponses.WithUsage++
				if pl.PromptTokens != nil {
					promptToks = append(promptToks, *pl.PromptTokens)
				}
				if pl.CompletionTokens != nil {
					compToks = append(compToks, *pl.CompletionTokens)
				}
				if pl.TotalTokens != nil {
					totalToks = append(totalToks, *pl.TotalTokens)
				}
			}
			if strings.TrimSpace(pl.ReasoningContent) != "" {
				section.Events.LLMResponses.WithReasoning++
				reasonChars = append(reasonChars, len(pl.ReasoningContent))
			}
			if len(pl.ToolCalls) > 0 {
				section.Events.LLMResponses.WithToolCalls++
			}

		case trajectory.EventTypeCompaction:
			var pl trajectory.CompactionEventPayload
			if err := json.Unmarshal(ev.payload, &pl); err != nil {
				section.Events.Compactions.ParseErrors++
				continue
			}
			section.Events.Compactions.TotalProbes++
			if pl.ShouldCompact {
				section.Events.Compactions.ShouldCompactTrue++
				if ev.trajID != "" {
					compactedTrajIDs[ev.trajID] = true
				}
			} else {
				section.Events.Compactions.ShouldCompactFalse++
			}
			section.Events.Compactions.RubricVerdicts[labelOrUnknown(pl.RubricVerdict)]++
			section.Events.Compactions.DecisionSources[labelOrUnknown(pl.DecisionSource)]++
			if pl.InputBytes > 0 {
				compInBytes = append(compInBytes, pl.InputBytes)
			}
			if pl.OutputBytes > 0 {
				compOutBytes = append(compOutBytes, pl.OutputBytes)
			}
			if pl.InputBytes > 0 && pl.OutputBytes > 0 {
				compRatioSum += float64(pl.OutputBytes) / float64(pl.InputBytes)
				compRatioCnt++
			}
			if pl.SystemOneLatencyMs > 0 {
				compS1Lat = append(compS1Lat, int(pl.SystemOneLatencyMs))
			}
			if pl.SummarizerLatencyMs > 0 {
				compSumLat = append(compSumLat, int(pl.SummarizerLatencyMs))
			}
			if cfg.diagnose {
				diagComps = append(diagComps, diagCompactionEvent{
					trajID:        ev.trajID,
					date:          trajDateByID[ev.trajID],
					shouldCompact: pl.ShouldCompact,
					rubricVerdict: pl.RubricVerdict,
					compactedUpTo: pl.CompactedUpToIter,
					inputBytes:    pl.InputBytes,
				})
			}

		case trajectory.EventTypeSystemOneChoice:
			var pl trajectory.SystemOneDecisionPayload
			if err := json.Unmarshal(ev.payload, &pl); err != nil {
				section.Events.System1Errors++
				continue
			}
			task := labelOrUnknown(pl.Task)
			acc, ok := s1ByTask[task]
			if !ok {
				acc = newSystem1Accum(task)
				s1ByTask[task] = acc
			}
			acc.total++
			acc.choices[labelOrUnknown(pl.Choice)]++
			acc.appliedActions[labelOrUnknown(pl.AppliedAction)]++
			if strings.TrimSpace(pl.HeuristicAction) != "" {
				acc.heuristicActions[strings.TrimSpace(pl.HeuristicAction)]++
			}
			if pl.ShadowMode {
				acc.shadowMode++
			}
			if pl.FallbackUsed {
				acc.fallbackUsed++
			}
			if pl.Truncated {
				acc.truncated++
			}
			if pl.CacheHit {
				acc.cacheHit++
			}
			if pl.CalibrationApplied {
				acc.calibrationApplied++
			}
			acc.calibrationProfiles[labelOrUnknown(pl.CalibrationProfile)]++
			if strings.TrimSpace(pl.MismatchReason) != "" {
				acc.mismatchReasons[strings.TrimSpace(pl.MismatchReason)]++
			}
			if strings.TrimSpace(pl.DeferReason) != "" {
				acc.deferReasons[strings.TrimSpace(pl.DeferReason)]++
			}
			if strings.TrimSpace(pl.Error) != "" {
				acc.errorCount++
			}
			if pl.PrefixTokens > 0 {
				acc.prefixTokens = append(acc.prefixTokens, pl.PrefixTokens)
			}
			if pl.LatencyMs > 0 {
				acc.latencies = append(acc.latencies, int(pl.LatencyMs))
			}
			if cfg.diagnose {
				diagS1 = append(diagS1, diagSystem1Event{
					date:    trajDateByID[ev.trajID],
					payload: pl,
				})
			}

		case trajectory.EventTypeModelRoute:
			var pl trajectory.ModelRoutePayload
			if err := json.Unmarshal(ev.payload, &pl); err != nil {
				section.Events.ModelRoutes.ParseErrors++
				continue
			}
			section.Events.ModelRoutes.TotalEvents++
			section.Events.ModelRoutes.Phases[labelOrUnknown(pl.Phase)]++
			from := labelOrUnknown(pl.FromTier)
			sel := labelOrUnknown(pl.SelectedTier)
			section.Events.ModelRoutes.Transitions[from+" -> "+sel]++
			section.Events.ModelRoutes.Outcomes[labelOrUnknown(pl.Outcome)]++
			section.Events.ModelRoutes.Reasons[labelOrUnknown(pl.Reason)]++
			if strings.TrimSpace(pl.ErrorClass) != "" {
				section.Events.ModelRoutes.ErrorClasses[strings.TrimSpace(pl.ErrorClass)]++
			}
			if pl.LatencyMS > 0 {
				routeLats = append(routeLats, int(pl.LatencyMS))
			}
		}
	}

	section.Events.LLMResponses.PromptTokens = summarizeInt64Dist(promptToks)
	section.Events.LLMResponses.CompletionTokens = summarizeInt64Dist(compToks)
	section.Events.LLMResponses.TotalTokens = summarizeInt64Dist(totalToks)
	section.Events.LLMResponses.ReasoningChars = summarizeInt64Dist(reasonChars)
	if len(section.Events.LLMResponses.ByAdapterID) == 0 {
		section.Events.LLMResponses.ByAdapterID = nil
	}

	section.Events.Compactions.InputBytes = summarizeInt64Dist(compInBytes)
	section.Events.Compactions.OutputBytes = summarizeInt64Dist(compOutBytes)
	section.Events.Compactions.System1LatencyMs = summarizeInt64Dist(compS1Lat)
	section.Events.Compactions.SummarizerLatencyMs = summarizeInt64Dist(compSumLat)
	if compRatioCnt > 0 {
		section.Events.Compactions.AvgCompressionRatio = compRatioSum / float64(compRatioCnt)
	}
	section.Events.Compactions.CompactedTrajectories = len(compactedTrajIDs)
	for id := range compactedTrajIDs {
		if recallTrajIDs[id] {
			section.Events.Compactions.PostCompactionRecallCnt++
		}
	}

	section.Events.ModelRoutes.LatencyMs = summarizeInt64Dist(routeLats)
	if len(section.Events.ModelRoutes.ErrorClasses) == 0 {
		section.Events.ModelRoutes.ErrorClasses = nil
	}

	for _, acc := range s1ByTask {
		ts := system1TaskStats{
			Task:                acc.task,
			TotalProbes:         acc.total,
			Choices:             acc.choices,
			AppliedActions:      acc.appliedActions,
			HeuristicActions:    acc.heuristicActions,
			ShadowMode:          acc.shadowMode,
			FallbackUsed:        acc.fallbackUsed,
			Truncated:           acc.truncated,
			CacheHit:            acc.cacheHit,
			CalibrationApplied:  acc.calibrationApplied,
			CalibrationProfiles: acc.calibrationProfiles,
			ErrorCount:          acc.errorCount,
			PrefixTokens:        summarizeInt64Dist(acc.prefixTokens),
			LatencyMs:           summarizeInt64Dist(acc.latencies),
		}
		if len(acc.mismatchReasons) > 0 {
			ts.MismatchReasons = acc.mismatchReasons
		}
		if len(acc.deferReasons) > 0 {
			ts.DeferReasons = acc.deferReasons
		}
		section.Events.System1ByTask = append(section.Events.System1ByTask, ts)
	}
	sort.Slice(section.Events.System1ByTask, func(i, j int) bool {
		return section.Events.System1ByTask[i].Task < section.Events.System1ByTask[j].Task
	})

	section.FSM.Iterations = summarizeInts(fsmIters)
	if len(section.Pipeline.ConsolidationCounts) == 0 {
		section.Pipeline.ConsolidationCounts = nil
	}
	if len(section.KnowledgeItems) == 0 {
		section.KnowledgeItems = nil
	}
	if len(section.SleepRuns) == 0 {
		section.SleepRuns = nil
	}
	if len(section.SleepTriggers) == 0 {
		section.SleepTriggers = nil
	}

	prefix := "sqlite://"
	if meta != nil && meta.Prefix != "" {
		prefix = "backup://" + meta.Prefix
	}
	report := aggregateReport(cfg.label, prefix, nil, inv, results)
	report.SQLite = section
	if cfg.diagnose {
		report.Diagnostics = buildDiagnostics(selected, diagComps, diagS1, knowledgeDB)
	}
	return report, nil
}

func listSQLiteTables(ctx context.Context, db *sql.DB) (map[string]bool, error) {
	rows, err := db.QueryContext(ctx, "SELECT name FROM sqlite_master WHERE type='table'")
	if err != nil {
		return nil, err
	}
	tables := make(map[string]bool)
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			_ = rows.Close()
			return nil, err
		}
		tables[name] = true
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	return tables, nil
}

func tableHasColumn(ctx context.Context, db *sql.DB, tableName, colName string) (bool, error) {
	rows, err := db.QueryContext(ctx, "SELECT name FROM pragma_table_info(?)", tableName)
	if err != nil {
		return false, err
	}
	found := false
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			_ = rows.Close()
			return false, err
		}
		if name == colName {
			found = true
		}
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return false, err
	}
	if err := rows.Close(); err != nil {
		return false, err
	}
	return found, nil
}

func scanTrajectoriesTable(ctx context.Context, db *sql.DB, hasConsolidation bool) ([]dbTrajRecord, error) {
	const queryWithConsolidation = "SELECT id, payload, status, revision, exported_revision, export_approved, privacy_level, created_at, consolidation_status FROM agent_trajectories"
	const queryLegacy = "SELECT id, payload, status, revision, exported_revision, export_approved, privacy_level, created_at FROM agent_trajectories"

	query := queryLegacy
	if hasConsolidation {
		query = queryWithConsolidation
	}

	rows, err := db.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	var out []dbTrajRecord
	for rows.Next() {
		var (
			id                  string
			payload             []byte
			status              string
			revision            int
			exportedRevision    int
			exportApprovedInt   int
			privacyLevel        string
			createdAtRaw        sql.NullString
			consolidationStatus sql.NullString
		)
		if hasConsolidation {
			err = rows.Scan(&id, &payload, &status, &revision, &exportedRevision, &exportApprovedInt, &privacyLevel, &createdAtRaw, &consolidationStatus)
		} else {
			err = rows.Scan(&id, &payload, &status, &revision, &exportedRevision, &exportApprovedInt, &privacyLevel, &createdAtRaw)
		}
		if err != nil {
			_ = rows.Close()
			return nil, err
		}

		var traj *trajectory.Trajectory
		var parsed trajectory.Trajectory
		if unmarshalErr := json.Unmarshal(payload, &parsed); unmarshalErr == nil {
			if parsed.ID == "" {
				parsed.ID = id
			}
			traj = &parsed
		}

		var fallbackTime time.Time
		if traj != nil {
			fallbackTime = traj.CreatedAt
		}
		rec := dbTrajRecord{
			id:               id,
			revision:         revision,
			exportedRevision: exportedRevision,
			status:           status,
			exportApproved:   exportApprovedInt != 0,
			privacyLevel:     privacyLevel,
			createdDate:      parseSQLiteDate(createdAtRaw, fallbackTime),
			sizeBytes:        int64(len(payload)),
			traj:             traj,
		}
		if consolidationStatus.Valid {
			rec.consolidationStatus = strings.TrimSpace(consolidationStatus.String)
		}
		out = append(out, rec)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	return out, nil
}

type scannedEvent struct {
	dbIdx     int
	trajID    string
	eventType string
	phase     string
	payload   []byte
}

func scanEventsTable(ctx context.Context, db *sql.DB, dbIdx int) ([]scannedEvent, error) {
	rows, err := db.QueryContext(ctx, "SELECT trajectory_id, event_type, phase, payload FROM agent_trajectory_events")
	if err != nil {
		return nil, err
	}
	var out []scannedEvent
	for rows.Next() {
		var (
			trajID    string
			eventType string
			phase     string
			payload   []byte
		)
		if err := rows.Scan(&trajID, &eventType, &phase, &payload); err != nil {
			_ = rows.Close()
			return nil, err
		}
		out = append(out, scannedEvent{
			dbIdx:     dbIdx,
			trajID:    trajID,
			eventType: eventType,
			phase:     phase,
			payload:   payload,
		})
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	return out, nil
}

func scanFeedbackTable(ctx context.Context, db *sql.DB, stats *feedbackTableStats) error {
	rows, err := db.QueryContext(ctx, "SELECT rating, note FROM agent_trajectory_feedback")
	if err != nil {
		return err
	}
	for rows.Next() {
		var rating float64
		var note string
		if err := rows.Scan(&rating, &note); err != nil {
			_ = rows.Close()
			return err
		}
		stats.Total++
		switch {
		case rating > 0:
			stats.Positive++
		case rating < 0:
			stats.Negative++
		default:
			stats.Neutral++
		}
		if strings.TrimSpace(note) != "" {
			stats.WithNote++
		}
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}

func scanFSMRuns(ctx context.Context, db *sql.DB, stats *fsmStats) ([]int, error) {
	hasActiveTier, err := tableHasColumn(ctx, db, "fsm_runs", "active_tier")
	if err != nil {
		return nil, err
	}
	hasPrivacy, err := tableHasColumn(ctx, db, "fsm_runs", "privacy_sensitivity")
	if err != nil {
		return nil, err
	}

	const qFull = "SELECT status, fsm_type, active_tier, privacy_sensitivity, iteration FROM fsm_runs"
	const qBasic = "SELECT status, fsm_type, iteration FROM fsm_runs"

	useFull := hasActiveTier && hasPrivacy
	query := qBasic
	if useFull {
		query = qFull
	}

	rows, err := db.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	var iters []int
	for rows.Next() {
		var (
			status, fsmType     string
			activeTier, privacy sql.NullString
			iter                int
		)
		if useFull {
			err = rows.Scan(&status, &fsmType, &activeTier, &privacy, &iter)
		} else {
			err = rows.Scan(&status, &fsmType, &iter)
		}
		if err != nil {
			_ = rows.Close()
			return nil, err
		}
		stats.RunsTotal++
		stats.RunStatuses[labelOrUnknown(status)]++
		stats.RunTypes[labelOrUnknown(fsmType)]++
		if useFull {
			stats.ActiveTiers[labelOrUnknown(activeTier.String)]++
			stats.PrivacySensitivity[labelOrUnknown(privacy.String)]++
		}
		iters = append(iters, iter)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}
	return iters, nil
}

func scanFSMSteps(ctx context.Context, db *sql.DB, stats *fsmStats) error {
	rows, err := db.QueryContext(ctx, "SELECT tool_name, status FROM fsm_steps")
	if err != nil {
		return err
	}
	for rows.Next() {
		var toolName, status string
		if err := rows.Scan(&toolName, &status); err != nil {
			_ = rows.Close()
			return err
		}
		stats.StepsTotal++
		stats.StepTools[labelOrUnknown(toolName)]++
		stats.StepStatuses[labelOrUnknown(status)]++
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}

func scanFSMCompactions(ctx context.Context, db *sql.DB, stats *fsmStats) error {
	rows, err := db.QueryContext(ctx, "SELECT rubric_verdict FROM fsm_compactions")
	if err != nil {
		return err
	}
	for rows.Next() {
		var verdict string
		if err := rows.Scan(&verdict); err != nil {
			_ = rows.Close()
			return err
		}
		stats.CompactionsTotal++
		stats.CompactionVerdicts[labelOrUnknown(verdict)]++
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}

func scanKnowledgeItems(ctx context.Context, db *sql.DB, counts map[string]int) error {
	rows, err := db.QueryContext(ctx, "SELECT kind, status FROM knowledge_items")
	if err != nil {
		return err
	}
	for rows.Next() {
		var kind, status string
		if err := rows.Scan(&kind, &status); err != nil {
			_ = rows.Close()
			return err
		}
		counts[labelOrUnknown(kind)+":"+labelOrUnknown(status)]++
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}

func scanSleepRuns(ctx context.Context, db *sql.DB, statusCounts, triggerCounts map[string]int) error {
	hasTrigger, err := tableHasColumn(ctx, db, "sleep_runs", "trigger")
	if err != nil {
		return err
	}
	const qWithTrigger = "SELECT status, trigger FROM sleep_runs"
	const qNoTrigger = "SELECT status FROM sleep_runs"

	query := qNoTrigger
	if hasTrigger {
		query = qWithTrigger
	}
	rows, err := db.QueryContext(ctx, query)
	if err != nil {
		return err
	}
	for rows.Next() {
		var status string
		var trigger sql.NullString
		if hasTrigger {
			err = rows.Scan(&status, &trigger)
		} else {
			err = rows.Scan(&status)
		}
		if err != nil {
			_ = rows.Close()
			return err
		}
		statusCounts[labelOrUnknown(status)]++
		if hasTrigger {
			triggerCounts[labelOrUnknown(trigger.String)]++
		}
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}

func renderTokenDist(label string, d tokenDistSummary, unit string) string {
	if d.Count == 0 {
		return fmt.Sprintf("- **%s:** 0 samples\n", label)
	}
	return fmt.Sprintf("- **%s:** n=%d, sum=%d%s, p50=%.0f%s, p95=%.0f%s, max=%d%s\n",
		label, d.Count, d.Sum, unit, d.P50, unit, d.P95, unit, d.Max, unit)
}

func renderSQLiteMarkdown(sb *strings.Builder, s *sqliteAuditSection) {
	sb.WriteString("## SQLite & Backup Summary\n\n")
	if s.Backup != nil {
		fmt.Fprintf(sb, "- **Backup format:** `%s` (prefix `%s`, revision=%d, generation=`%s`, dbs=%d)\n",
			s.Backup.Format, s.Backup.Prefix, s.Backup.Revision, s.Backup.GenerationID, s.Backup.DatabaseCnt)
	}
	fmt.Fprintf(sb, "- **SQLite databases:** %d total (%s), skipped non-SQLite/symlink=%d\n",
		s.TotalDBs, formatBytes(s.TotalDBBytes), s.SkippedFiles)
	if len(s.Databases) > 0 {
		parts := make([]string, len(s.Databases))
		for i, db := range s.Databases {
			parts[i] = fmt.Sprintf("`%s`: %d (%s)", db.Class, db.Count, formatBytes(db.Bytes))
		}
		fmt.Fprintf(sb, "- **DB classes:** %s\n", strings.Join(parts, ", "))
	}
	fmt.Fprintf(sb, "- **Export pipeline:** rows=%d, exported=%d, unexported=%d, approved=%d (approved_unexported=%d), legacy_schema_dbs=%d, parse_errors=%d\n",
		s.Pipeline.RowCount, s.Pipeline.ExportedRows, s.Pipeline.UnexportedRows,
		s.Pipeline.ApprovedRows, s.Pipeline.ApprovedUnexported, s.Pipeline.LegacySchemaDBs, s.Pipeline.ParseErrors)
	writeCountMap(sb, "Trajectory row statuses", s.Pipeline.StatusCounts, false)
	writeCountMap(sb, "Consolidation statuses", s.Pipeline.ConsolidationCounts, false)
	fmt.Fprintf(sb, "- **Feedback table rows:** total=%d (pos=%d, neutral=%d, neg=%d, with_note=%d)\n",
		s.FeedbackTable.Total, s.FeedbackTable.Positive, s.FeedbackTable.Neutral, s.FeedbackTable.Negative, s.FeedbackTable.WithNote)
	sb.WriteByte('\n')

	sb.WriteString("## Event Outbox Telemetry\n\n")
	writeCountMap(sb, "Event types", s.Events.EventTypeCounts, false)

	llm := s.Events.LLMResponses
	fmt.Fprintf(sb, "\n### LLM Responses (`llm_response`)\n\n")
	fmt.Fprintf(sb, "- **Total calls:** %d (with usage=%d, with reasoning=%d, with tool_calls=%d, parse_errors=%d)\n",
		llm.TotalCalls, llm.WithUsage, llm.WithReasoning, llm.WithToolCalls, llm.ParseErrors)
	if llm.PromptTokens.Count > 0 {
		sb.WriteString(renderTokenDist("Prompt tokens", llm.PromptTokens, ""))
		sb.WriteString(renderTokenDist("Completion tokens", llm.CompletionTokens, ""))
		sb.WriteString(renderTokenDist("Total tokens", llm.TotalTokens, ""))
	}
	if llm.ReasoningChars.Count > 0 {
		sb.WriteString(renderTokenDist("Reasoning chars", llm.ReasoningChars, ""))
	}
	writeCountMap(sb, "By tier", llm.ByTier, false)
	writeCountMap(sb, "By model", llm.ByModel, false)
	writeCountMap(sb, "By adapter_id", llm.ByAdapterID, false)

	comp := s.Events.Compactions
	fmt.Fprintf(sb, "\n### Compaction (`compaction`)\n\n")
	fmt.Fprintf(sb, "- **Total probes:** %d (compact=%d, skip=%d, parse_errors=%d)\n",
		comp.TotalProbes, comp.ShouldCompactTrue, comp.ShouldCompactFalse, comp.ParseErrors)
	writeCountMap(sb, "Rubric verdicts", comp.RubricVerdicts, false)
	writeCountMap(sb, "Decision sources", comp.DecisionSources, false)
	if comp.InputBytes.Count > 0 {
		sb.WriteString(renderTokenDist("Input bytes", comp.InputBytes, " B"))
		sb.WriteString(renderTokenDist("Output bytes", comp.OutputBytes, " B"))
		fmt.Fprintf(sb, "- **Avg compression ratio (out/in):** %.3f\n", comp.AvgCompressionRatio)
	}
	if comp.System1LatencyMs.Count > 0 {
		sb.WriteString(renderTokenDist("System-1 latency", comp.System1LatencyMs, "ms"))
	}
	if comp.SummarizerLatencyMs.Count > 0 {
		sb.WriteString(renderTokenDist("Summarizer latency", comp.SummarizerLatencyMs, "ms"))
	}
	fmt.Fprintf(sb, "- **Post-compaction `recall_task_history`:** %d / %d compacted trajectories\n",
		comp.PostCompactionRecallCnt, comp.CompactedTrajectories)

	fmt.Fprintf(sb, "\n### System-1 Decisions (`system1_decision`)\n\n")
	if len(s.Events.System1ByTask) == 0 {
		fmt.Fprintf(sb, "- None recorded (parse_errors=%d)\n", s.Events.System1Errors)
	} else {
		fmt.Fprintf(sb, "- Parse errors: %d\n", s.Events.System1Errors)
		for _, ts := range s.Events.System1ByTask {
			fmt.Fprintf(sb, "\n**Task `%s`** (probes=%d, shadow=%d, fallback=%d, truncated=%d, cache_hit=%d, calibrated=%d, errors=%d)\n",
				ts.Task, ts.TotalProbes, ts.ShadowMode, ts.FallbackUsed, ts.Truncated, ts.CacheHit, ts.CalibrationApplied, ts.ErrorCount)
			writeCountMap(sb, "Choices", ts.Choices, false)
			writeCountMap(sb, "Applied actions", ts.AppliedActions, false)
			writeCountMap(sb, "Heuristic actions", ts.HeuristicActions, false)
			writeCountMap(sb, "Calibration profiles", ts.CalibrationProfiles, false)
			writeCountMap(sb, "Mismatch reasons", ts.MismatchReasons, false)
			writeCountMap(sb, "Defer reasons", ts.DeferReasons, false)
			if ts.PrefixTokens.Count > 0 {
				sb.WriteString(renderTokenDist("Prefix tokens", ts.PrefixTokens, ""))
			}
			if ts.LatencyMs.Count > 0 {
				sb.WriteString(renderTokenDist("Latency", ts.LatencyMs, "ms"))
			}
		}
	}

	mr := s.Events.ModelRoutes
	fmt.Fprintf(sb, "\n### Model Routes (`model_route`)\n\n")
	fmt.Fprintf(sb, "- **Total events:** %d (parse_errors=%d)\n", mr.TotalEvents, mr.ParseErrors)
	writeCountMap(sb, "Phases", mr.Phases, false)
	writeCountMap(sb, "Transitions", mr.Transitions, false)
	writeCountMap(sb, "Outcomes", mr.Outcomes, false)
	writeCountMap(sb, "Reasons", mr.Reasons, false)
	writeCountMap(sb, "Error classes", mr.ErrorClasses, false)
	if mr.LatencyMs.Count > 0 {
		sb.WriteString(renderTokenDist("Latency", mr.LatencyMs, "ms"))
	}

	sb.WriteString("\n## FSM, Knowledge & Sleep Overview\n\n")
	fmt.Fprintf(sb, "- **FSM runs:** %d (steps=%d, compactions=%d)\n",
		s.FSM.RunsTotal, s.FSM.StepsTotal, s.FSM.CompactionsTotal)
	writeCountMap(sb, "FSM run statuses", s.FSM.RunStatuses, false)
	writeCountMap(sb, "FSM run types", s.FSM.RunTypes, false)
	writeCountMap(sb, "FSM active tiers", s.FSM.ActiveTiers, false)
	writeCountMap(sb, "FSM privacy sensitivity", s.FSM.PrivacySensitivity, false)
	if s.FSM.Iterations.Count > 0 {
		fmt.Fprintf(sb, "- **FSM iterations:** min=%d, p50=%.1f, p90=%.1f, max=%d\n",
			s.FSM.Iterations.Min, s.FSM.Iterations.P50, s.FSM.Iterations.P90, s.FSM.Iterations.Max)
	}
	writeCountMap(sb, "FSM step tools", s.FSM.StepTools, false)
	writeCountMap(sb, "FSM step statuses", s.FSM.StepStatuses, false)
	writeCountMap(sb, "FSM compaction verdicts", s.FSM.CompactionVerdicts, false)
	writeCountMap(sb, "Knowledge items", s.KnowledgeItems, false)
	writeCountMap(sb, "Sleep runs", s.SleepRuns, false)
	writeCountMap(sb, "Sleep triggers", s.SleepTriggers, false)
	sb.WriteByte('\n')
}

type migrationConfigFlags struct {
	HasBackupEncryptionKey  bool `json:"has_backup_encryption_key"`
	HasBackupDecryptionKeys bool `json:"has_backup_decryption_keys"`
	HasSecret               bool `json:"has_secret"`
	BackupAllowLegacyV1     bool `json:"backup_allow_legacy_v1"`
	BackupRequireExisting   bool `json:"backup_require_existing"`
}

type dbMigrationResult struct {
	Label               string         `json:"label"`
	Class               string         `json:"class"`
	PreIntegrity        string         `json:"pre_integrity"`
	PostIntegrity       string         `json:"post_integrity"`
	StoreSchemaVersion  int            `json:"store_schema_version,omitempty"`
	FSMSchemaVersion    int            `json:"fsm_schema_version,omitempty"`
	HasConsolidationCol bool           `json:"has_consolidation_status"`
	PreRowCounts        map[string]int `json:"pre_row_counts,omitempty"`
	PostRowCounts       map[string]int `json:"post_row_counts,omitempty"`
	OK                  bool           `json:"ok"`
	Error               string         `json:"error,omitempty"`
}

type migrationReport struct {
	Label           string               `json:"label"`
	BackupPrefix    string               `json:"backup_prefix"`
	ConfigFlags     migrationConfigFlags `json:"config_flags"`
	ValidateOK      bool                 `json:"validate_backup_encryption_ok"`
	ValidateError   string               `json:"validate_backup_encryption_error,omitempty"`
	SimulatedLegacy bool                 `json:"simulated_legacy_v1"`
	Recovered       bool                 `json:"recovered"`
	RecoverError    string               `json:"recover_error,omitempty"`
	Databases       []dbMigrationResult  `json:"databases,omitempty"`
	OK              bool                 `json:"ok"`
}

func runMigrationVerification(ctx context.Context, cfg config) (*migrationReport, error) {
	var envMap map[string]string
	if cfg.envFile != "" {
		parsed, err := parseSecretFile(cfg.envFile)
		if err != nil {
			return nil, err
		}
		envMap = parsed
	} else {
		envMap = processEnvMap()
	}

	tmpDir, err := os.MkdirTemp("", "bob-migration-verify-*")
	if err != nil {
		return nil, fmt.Errorf("create temp dir: %w", err)
	}
	if chmodErr := os.Chmod(tmpDir, 0o700); chmodErr != nil {
		_ = os.RemoveAll(tmpDir)
		return nil, fmt.Errorf("chmod temp dir: %w", chmodErr)
	}
	defer func() {
		_ = os.RemoveAll(tmpDir)
	}()

	bobCfg, objClient, err := resolveBackupConfig(envMap, tmpDir)
	if err != nil {
		return nil, err
	}

	rep := &migrationReport{
		Label:        cfg.label,
		BackupPrefix: bobCfg.S3BackupPrefix,
		ConfigFlags: migrationConfigFlags{
			HasBackupEncryptionKey:  bobCfg.BackupEncryptionKey != "" || bobCfg.BackupEncryptionKeyFile != "",
			HasBackupDecryptionKeys: bobCfg.BackupDecryptionKeys != "" || bobCfg.BackupDecryptionKeysFile != "",
			HasSecret:               strings.TrimSpace(bobCfg.Secret) != "",
			BackupAllowLegacyV1:     bobCfg.BackupAllowLegacyV1,
			BackupRequireExisting:   bobCfg.BackupRequireExisting,
		},
	}

	valErr := bobCfg.ValidateBackupEncryption()
	if valErr == nil {
		rep.ValidateOK = true
	} else {
		rep.ValidateError = sanitizeBackupErr(valErr)
		if !cfg.simLegacyV1 {
			return rep, nil
		}
		if !strings.Contains(strings.ToLower(valErr.Error()), "backup_encryption_key") {
			return rep, nil
		}
		// Generate a throwaway in-memory key strictly to test read-only recovery + migrations.
		var rawKey [bobconfig.BackupKeyLen]byte
		if _, randErr := rand.Read(rawKey[:]); randErr != nil {
			return rep, fmt.Errorf("generate throwaway key: %w", randErr)
		}
		bobCfg.BackupEncryptionKey = base64.StdEncoding.EncodeToString(rawKey[:])
		bobCfg.BackupAllowLegacyV1 = true
		if simValErr := bobCfg.ValidateBackupEncryption(); simValErr != nil {
			rep.RecoverError = sanitizeBackupErr(simValErr)
			return rep, nil
		}
		rep.SimulatedLegacy = true
	}

	recovered, recErr := backup.RecoverDBsIfMissing(ctx, bobCfg, objClient, false)
	rep.Recovered = recovered
	if recErr != nil {
		rep.RecoverError = sanitizeBackupErr(recErr)
		return rep, nil
	}
	if !recovered {
		rep.RecoverError = "no databases recovered from object storage"
		return rep, nil
	}

	results, migErr := verifySQLiteDirMigrations(ctx, bobCfg, tmpDir)
	rep.Databases = results
	if migErr != nil {
		rep.RecoverError = sanitizeBackupErr(migErr)
		return rep, nil
	}

	allOK := len(results) > 0
	for _, r := range results {
		if !r.OK {
			allOK = false
			break
		}
	}
	rep.OK = allOK && (rep.ValidateOK || rep.SimulatedLegacy)
	return rep, nil
}

func checkSQLiteIntegrity(ctx context.Context, dbPath string) (string, error) {
	absPath, err := filepath.Abs(dbPath)
	if err != nil {
		return "", err
	}
	db, err := sql.Open("sqlite", fmt.Sprintf("file:%s?mode=ro", absPath))
	if err != nil {
		return "", err
	}
	defer func() { _ = db.Close() }()
	var result string
	if err := db.QueryRowContext(ctx, "PRAGMA integrity_check").Scan(&result); err != nil {
		return "", err
	}
	return result, nil
}

func countTableRows(ctx context.Context, db *sql.DB, table string) (int, error) {
	var query string
	switch table {
	case "agent_trajectories":
		query = "SELECT COUNT(*) FROM agent_trajectories"
	case "agent_trajectory_events":
		query = "SELECT COUNT(*) FROM agent_trajectory_events"
	case "fsm_runs":
		query = "SELECT COUNT(*) FROM fsm_runs"
	case "fsm_steps":
		query = "SELECT COUNT(*) FROM fsm_steps"
	default:
		return 0, fmt.Errorf("unsupported table %q", table)
	}
	var cnt int
	if err := db.QueryRowContext(ctx, query).Scan(&cnt); err != nil {
		return 0, err
	}
	return cnt, nil
}

func snapshotTableCounts(ctx context.Context, dbPath string) (map[string]int, error) {
	absPath, err := filepath.Abs(dbPath)
	if err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", fmt.Sprintf("file:%s?mode=ro", absPath))
	if err != nil {
		return nil, err
	}
	defer func() { _ = db.Close() }()

	tables, err := listSQLiteTables(ctx, db)
	if err != nil {
		return nil, err
	}
	out := make(map[string]int)
	for _, tbl := range []string{"agent_trajectories", "agent_trajectory_events", "fsm_runs", "fsm_steps"} {
		if !tables[tbl] {
			continue
		}
		cnt, err := countTableRows(ctx, db, tbl)
		if err != nil {
			return nil, err
		}
		out[tbl] = cnt
	}
	return out, nil
}

func verifySQLiteDirMigrations(ctx context.Context, cfg *bobconfig.Config, dir string) ([]dbMigrationResult, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".db") {
			continue
		}
		p := filepath.Join(dir, e.Name())
		linfo, lerr := os.Lstat(p)
		if lerr != nil || linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
			continue
		}
		if !backup.HasSQLiteMagic(p) {
			continue
		}
		names = append(names, e.Name())
	}
	sort.Strings(names)

	var results []dbMigrationResult
	dmIdx := 0
	otherIdx := 0
	for _, name := range names {
		fullPath := filepath.Join(dir, name)
		cls := classifyDBFile(name)
		label := name
		switch cls {
		case "dm_db":
			dmIdx++
			label = fmt.Sprintf("dm_db#%d", dmIdx)
		case "other_db":
			otherIdx++
			label = fmt.Sprintf("other_db#%d", otherIdx)
		}

		res := dbMigrationResult{Label: label, Class: cls}
		preInt, preErr := checkSQLiteIntegrity(ctx, fullPath)
		if preErr != nil {
			res.Error = sanitizeBackupErr(preErr)
			results = append(results, res)
			continue
		}
		res.PreIntegrity = preInt
		if preInt != "ok" {
			res.Error = "pre-migration integrity_check failed"
			results = append(results, res)
			continue
		}

		if cls == "bob.db" {
			st, openErr := store.OpenOrCreate(fullPath)
			if openErr != nil {
				res.Error = sanitizeBackupErr(openErr)
				results = append(results, res)
				continue
			}
			ver, verErr := st.GetSchemaVersion(ctx)
			closeErr := st.Close()
			if verErr != nil {
				res.Error = sanitizeBackupErr(verErr)
				results = append(results, res)
				continue
			}
			if closeErr != nil {
				res.Error = sanitizeBackupErr(closeErr)
				results = append(results, res)
				continue
			}
			res.StoreSchemaVersion = ver
			postInt, postErr := checkSQLiteIntegrity(ctx, fullPath)
			if postErr != nil {
				res.Error = sanitizeBackupErr(postErr)
				results = append(results, res)
				continue
			}
			res.PostIntegrity = postInt
			res.OK = postInt == "ok"
			results = append(results, res)
			continue
		}

		if cls != "townhall.db" && cls != "dm_db" {
			res.PostIntegrity = preInt
			res.OK = true
			results = append(results, res)
			continue
		}

		preCounts, err := snapshotTableCounts(ctx, fullPath)
		if err != nil {
			res.Error = sanitizeBackupErr(err)
			results = append(results, res)
			continue
		}
		res.PreRowCounts = preCounts

		chatID := "townhall"
		isDM := false
		if cls == "dm_db" {
			chatID = strings.TrimSuffix(strings.TrimPrefix(name, "dm_"), ".db")
			isDM = true
		}

		memCfg := *cfg
		memCfg.DataDir = dir
		memMgr := memory.NewManager(&memCfg, nil)
		_, memErr := memMgr.GetDB(ctx, chatID, isDM)
		memCloseErr := memMgr.Close()
		if memErr != nil {
			res.Error = sanitizeBackupErr(memErr)
			results = append(results, res)
			continue
		}
		if memCloseErr != nil {
			res.Error = sanitizeBackupErr(memCloseErr)
			results = append(results, res)
			continue
		}

		rwDB, openErr := sql.Open("sqlite", fullPath)
		if openErr != nil {
			res.Error = sanitizeBackupErr(openErr)
			results = append(results, res)
			continue
		}
		if err := fsm.EnsureDBSchema(ctx, rwDB); err != nil {
			_ = rwDB.Close()
			res.Error = sanitizeBackupErr(err)
			results = append(results, res)
			continue
		}
		if err := knowledge.EnsureKnowledgeSchema(ctx, rwDB); err != nil {
			_ = rwDB.Close()
			res.Error = sanitizeBackupErr(err)
			results = append(results, res)
			continue
		}
		if err := sleep.EnsureSleepSchema(ctx, rwDB); err != nil {
			_ = rwDB.Close()
			res.Error = sanitizeBackupErr(err)
			results = append(results, res)
			continue
		}
		fsmVer, verErr := fsm.GetSchemaVersion(ctx, rwDB)
		hasConsol, colErr := tableHasColumn(ctx, rwDB, "agent_trajectories", "consolidation_status")
		closeErr := rwDB.Close()
		if verErr != nil || colErr != nil || closeErr != nil {
			if verErr != nil {
				res.Error = sanitizeBackupErr(verErr)
			} else if colErr != nil {
				res.Error = sanitizeBackupErr(colErr)
			} else {
				res.Error = sanitizeBackupErr(closeErr)
			}
			results = append(results, res)
			continue
		}
		res.FSMSchemaVersion = fsmVer
		res.HasConsolidationCol = hasConsol

		postCounts, err := snapshotTableCounts(ctx, fullPath)
		if err != nil {
			res.Error = sanitizeBackupErr(err)
			results = append(results, res)
			continue
		}
		res.PostRowCounts = postCounts

		postInt, postErr := checkSQLiteIntegrity(ctx, fullPath)
		if postErr != nil {
			res.Error = sanitizeBackupErr(postErr)
			results = append(results, res)
			continue
		}
		res.PostIntegrity = postInt

		rowsMatch := true
		for tbl, preCnt := range preCounts {
			if postCounts[tbl] != preCnt {
				rowsMatch = false
				res.Error = fmt.Sprintf("row count mismatch on %s: pre=%d post=%d", tbl, preCnt, postCounts[tbl])
				break
			}
		}
		res.OK = postInt == "ok" && hasConsol && rowsMatch
		results = append(results, res)
	}
	return results, nil
}

func renderMigrationMarkdown(r *migrationReport) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "# Migration Verification: %s\n\n", r.Label)
	fmt.Fprintf(&sb, "- **Backup prefix:** `%s`\n", r.BackupPrefix)
	fmt.Fprintf(&sb, "- **Config flags:** has_backup_encryption_key=`%t`, has_backup_decryption_keys=`%t`, has_secret=`%t`, backup_allow_legacy_v1=`%t`, backup_require_existing=`%t`\n",
		r.ConfigFlags.HasBackupEncryptionKey, r.ConfigFlags.HasBackupDecryptionKeys, r.ConfigFlags.HasSecret,
		r.ConfigFlags.BackupAllowLegacyV1, r.ConfigFlags.BackupRequireExisting)
	fmt.Fprintf(&sb, "- **ValidateBackupEncryption:** `%t`", r.ValidateOK)
	if r.ValidateError != "" {
		fmt.Fprintf(&sb, " (%s)", r.ValidateError)
	}
	sb.WriteByte('\n')
	if r.SimulatedLegacy {
		sb.WriteString("- **Simulated legacy v1 mode:** `true` (throwaway in-memory key + `BACKUP_ALLOW_LEGACY_V1=true`)\n")
	}
	fmt.Fprintf(&sb, "- **Recovered:** `%t`", r.Recovered)
	if r.RecoverError != "" {
		fmt.Fprintf(&sb, " (%s)", r.RecoverError)
	}
	sb.WriteByte('\n')
	fmt.Fprintf(&sb, "- **Overall OK:** `%t`\n\n", r.OK)

	if len(r.Databases) > 0 {
		sb.WriteString("| DB | Class | Pre Integrity | Post Integrity | Store Ver | FSM Ver | consolidation_status | Row Counts Preserved | OK |\n")
		sb.WriteString("| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: |\n")
		for _, d := range r.Databases {
			preserved := "n/a"
			if len(d.PreRowCounts) > 0 {
				preserved = "yes"
				for tbl, pre := range d.PreRowCounts {
					if d.PostRowCounts[tbl] != pre {
						preserved = "NO"
						break
					}
				}
			}
			fmt.Fprintf(&sb, "| `%s` | `%s` | %s | %s | %d | %d | %t | %s | %t |\n",
				d.Label, d.Class, d.PreIntegrity, d.PostIntegrity, d.StoreSchemaVersion, d.FSMSchemaVersion,
				d.HasConsolidationCol, preserved, d.OK)
			if d.Error != "" {
				fmt.Fprintf(&sb, "\n  - Error on `%s`: %s\n", d.Label, d.Error)
			}
		}
		sb.WriteByte('\n')
	}
	return sb.String()
}
