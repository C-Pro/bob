package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"bob/internal/objectstore"
	"bob/internal/trajectory"

	"gopkg.in/yaml.v3"
)

const (
	defaultPrefix      = "trajectories/"
	defaultRegion      = "us-east-1"
	defaultConcurrency = 8
	minConcurrency     = 1
	maxConcurrency     = 32
	maxObjectBytes     = 16 << 20
	maxHighSignalItems = 10
	maxRecentDays      = 14
	maxTopSkills       = 15
	httpTimeout        = 60 * time.Second
)

var (
	dateRegex     = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)
	yearRegex     = regexp.MustCompile(`^\d{4}$`)
	twoDigitRegex = regexp.MustCompile(`^\d{2}$`)
	safeIDRegex   = regexp.MustCompile(`^[a-zA-Z0-9_\-]+$`)
	revFileRegex  = regexp.MustCompile(`^r([1-9][0-9]*)\.json$`)
)

var attentionTools = []string{
	"recall_task_history",
	"discover_skills",
	"load_skill",
	"discover_memories",
	"load_memory",
	"propose_skill",
	"propose_memory",
}

type config struct {
	envFile         string
	label           string
	prefix          string
	sqliteDir       string
	fromBackup      bool
	verifyMigration bool
	simLegacyV1     bool
	diagnose        bool
	listPrefixes    bool
	concurrency     int
	maxObjects      int
	since           string
	until           string
	jsonOutput      bool
}

type s3Settings struct {
	Endpoint  string
	Region    string
	Bucket    string
	AccessKey string
	SecretKey string
	PathStyle bool
	Prefix    string
}

type parsedKey struct {
	Key          string
	Date         string // YYYY-MM-DD
	TrajectoryID string
	Revision     int
	Size         int64
	LastModified time.Time
}

type prefixStat struct {
	Prefix string `json:"prefix"`
	Count  int    `json:"count"`
	Bytes  int64  `json:"bytes"`
}

type payloadFormat string

const (
	formatPlaintextJSON payloadFormat = "plaintext_json"
	formatEncryptedBOBB payloadFormat = "encrypted_bobb"
	formatCompressed    payloadFormat = "compressed"
	formatParseError    payloadFormat = "parse_error"
	formatDownloadError payloadFormat = "download_error"
)

type fetchResult struct {
	key        parsedKey
	format     payloadFormat
	bytesRead  int64
	errSummary string
	traj       *trajectory.Trajectory
}

type floatSummary struct {
	Count  int     `json:"count"`
	Min    float64 `json:"min"`
	P25    float64 `json:"p25"`
	Median float64 `json:"median"`
	Mean   float64 `json:"mean"`
	P75    float64 `json:"p75"`
	Max    float64 `json:"max"`
}

type intSummary struct {
	Count  int     `json:"count"`
	Min    int     `json:"min"`
	P50    float64 `json:"p50"`
	P90    float64 `json:"p90"`
	Max    int     `json:"max"`
	Zero   int     `json:"zero"`
	OneTo3 int     `json:"one_to_three"`
	Four9  int     `json:"four_to_nine"`
	TenPl  int     `json:"ten_plus"`
}

type toolStat struct {
	Name        string  `json:"name"`
	Calls       int     `json:"calls"`
	Failures    int     `json:"failures"`
	FailureRate float64 `json:"failure_rate"`
	P50Ms       float64 `json:"p50_ms"`
	P95Ms       float64 `json:"p95_ms"`
}

type feedbackSummary struct {
	Total    int `json:"total"`
	Positive int `json:"positive"`
	Neutral  int `json:"neutral"`
	Negative int `json:"negative"`
	WithNote int `json:"with_note"`
}

type routingSummary struct {
	InitialToFinalTier     map[string]int `json:"initial_to_final_tier"`
	FinalAdapterIDs        map[string]int `json:"final_adapter_ids"`
	TrajectoriesWithEsc    int            `json:"trajectories_with_escalation"`
	TotalEscalations       int            `json:"total_escalations"`
	EscalationBlockedCount int            `json:"escalation_blocked_count"`
	EscalationReasons      map[string]int `json:"escalation_reasons"`
	ErrorClasses           map[string]int `json:"error_classes"`
	RouteEventCount        int            `json:"route_event_count"`
	LatencySamples         int            `json:"latency_samples"`
	LatencyP50Ms           float64        `json:"latency_p50_ms"`
	LatencyP95Ms           float64        `json:"latency_p95_ms"`
}

type knowledgeSummary struct {
	WithActiveSkills    int            `json:"with_active_skills"`
	WithActiveMemories  int            `json:"with_active_memories"`
	WithProvenanceBlock int            `json:"with_provenance_manifest"`
	TopPublicSkillIDs   map[string]int `json:"top_public_skill_ids"`
}

type highSignalCandidate struct {
	ID                string   `json:"id"`
	Date              string   `json:"date"`
	ScopeClass        string   `json:"scope_class"`
	ConsolidationTier int      `json:"consolidation_tier"`
	Model             string   `json:"model"`
	Tier              string   `json:"tier"`
	Reward            float64  `json:"r_eval"`
	TerminationReason string   `json:"termination_reason"`
	StepsOK           int      `json:"steps_ok"`
	StepsFail         int      `json:"steps_fail"`
	Tools             []string `json:"tools"`
}

type inventoryReport struct {
	RawMatchedObjects  int            `json:"raw_matched_objects"`
	NonMatchingObjects int            `json:"non_matching_objects"`
	UniqueTrajectories int            `json:"unique_trajectories"`
	SelectedForAudit   int            `json:"selected_for_audit"`
	MultiRevisionCount int            `json:"multi_revision_count"`
	MaxRevision        int            `json:"max_revision"`
	TotalBucketBytes   int64          `json:"total_bucket_bytes"`
	DownloadedBytes    int64          `json:"downloaded_bytes"`
	PayloadFormats     map[string]int `json:"payload_formats"`
	DownloadErrors     map[string]int `json:"download_errors,omitempty"`
	KeyDateMin         string         `json:"key_date_min,omitempty"`
	KeyDateMax         string         `json:"key_date_max,omitempty"`
	CreatedAtMin       string         `json:"created_at_min,omitempty"`
	CreatedAtMax       string         `json:"created_at_max,omitempty"`
	MonthlyCounts      map[string]int `json:"monthly_counts"`
	RecentDailyCounts  map[string]int `json:"recent_daily_counts"`
}

type auditReport struct {
	Label              string                `json:"label"`
	Prefix             string                `json:"prefix"`
	BucketPrefixes     []prefixStat          `json:"bucket_prefixes,omitempty"`
	Inventory          inventoryReport       `json:"inventory"`
	FrontendCounts     map[string]int        `json:"frontend_counts"`
	ExecutionKinds     map[string]int        `json:"execution_kinds"`
	PrivacyLevels      map[string]int        `json:"privacy_levels"`
	ExportApproved     map[string]int        `json:"export_approved"`
	ScopeClasses       map[string]int        `json:"scope_classes"`
	ModelCounts        map[string]int        `json:"model_counts"`
	FinalModelCounts   map[string]int        `json:"final_model_counts"`
	Routing            routingSummary        `json:"routing"`
	TerminationReasons map[string]int        `json:"termination_reasons"`
	RewardStats        floatSummary          `json:"reward_stats"`
	RewardNegative     int                   `json:"reward_negative"`
	RewardZero         int                   `json:"reward_zero"`
	RewardPositive     int                   `json:"reward_positive"`
	Feedback           feedbackSummary       `json:"feedback"`
	ConsolidationTiers map[string]int        `json:"consolidation_tiers"`
	TotalSteps         int                   `json:"total_steps"`
	ThoughtSteps       int                   `json:"thought_steps"`
	ThoughtStepRate    float64               `json:"thought_step_rate"`
	RetrySteps         int                   `json:"retry_steps"`
	StepsPerTrajectory intSummary            `json:"steps_per_trajectory"`
	ToolStats          []toolStat            `json:"tool_stats"`
	AttentionTools     map[string]int        `json:"attention_tools"`
	Knowledge          knowledgeSummary      `json:"knowledge"`
	HighSignal         []highSignalCandidate `json:"high_signal_candidates"`
	SQLite             *sqliteAuditSection   `json:"sqlite,omitempty"`
	Diagnostics        *diagnosticsReport    `json:"diagnostics,omitempty"`
}

func main() {
	cfg, err := parseFlags(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(2)
	}

	ctx := context.Background()
	if cfg.verifyMigration {
		migReport, err := runMigrationVerification(ctx, cfg)
		if cfg.jsonOutput && migReport != nil {
			enc := json.NewEncoder(os.Stdout)
			enc.SetIndent("", "  ")
			if encErr := enc.Encode(migReport); encErr != nil {
				fmt.Fprintf(os.Stderr, "error: encode json: %v\n", encErr)
				os.Exit(1)
			}
		} else if migReport != nil {
			fmt.Print(renderMigrationMarkdown(migReport))
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		if migReport == nil || !migReport.OK {
			os.Exit(1)
		}
		return
	}

	report, err := runAudit(ctx, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	if cfg.jsonOutput {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			fmt.Fprintf(os.Stderr, "error: encode json: %v\n", err)
			os.Exit(1)
		}
		return
	}

	fmt.Print(renderMarkdown(report))
}

func parseFlags(args []string) (config, error) {
	fs := flag.NewFlagSet("trace-audit", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	var cfg config
	fs.StringVar(&cfg.envFile, "env-file", "", "path to secret/env file (skips process fallback when set)")
	fs.StringVar(&cfg.label, "label", "", "display label for the report")
	fs.StringVar(&cfg.prefix, "prefix", "", "override TRAJECTORY_S3_PREFIX")
	fs.StringVar(&cfg.sqliteDir, "sqlite-dir", "", "audit SQLite *.db files in a local directory (read-only)")
	fs.BoolVar(&cfg.fromBackup, "from-backup", false, "restore latest encrypted backup generation into an ephemeral temp dir and audit SQLite DBs")
	fs.BoolVar(&cfg.verifyMigration, "verify-migration", false, "verify backup recovery and current SQLite schema migrations in an ephemeral temp dir (read-only on R2)")
	fs.BoolVar(&cfg.simLegacyV1, "sim-legacy-v1", false, "with --verify-migration, simulate a throwaway in-memory backup key + BACKUP_ALLOW_LEGACY_V1=true when only BACKUP_ENCRYPTION_KEY is missing")
	fs.BoolVar(&cfg.diagnose, "diagnose", false, "include redacted canonical error, compaction, privacy, and knowledge diagnostics")
	fs.BoolVar(&cfg.listPrefixes, "list-prefixes", false, "summarize top-level bucket prefixes")
	fs.IntVar(&cfg.concurrency, "concurrency", defaultConcurrency, "concurrent object download workers (1..32)")
	fs.IntVar(&cfg.maxObjects, "max-objects", 0, "optional cap on unique trajectories downloaded (0 = all)")
	fs.StringVar(&cfg.since, "since", "", "include trajectories with key date >= YYYY-MM-DD")
	fs.StringVar(&cfg.until, "until", "", "include trajectories with key date <= YYYY-MM-DD")
	fs.BoolVar(&cfg.jsonOutput, "json", false, "emit JSON output instead of markdown")

	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	if cfg.simLegacyV1 && !cfg.verifyMigration {
		return cfg, errors.New("--sim-legacy-v1 requires --verify-migration")
	}
	if cfg.verifyMigration && (cfg.sqliteDir != "" || cfg.fromBackup || cfg.listPrefixes) {
		return cfg, errors.New("--verify-migration cannot be combined with --sqlite-dir, --from-backup, or --list-prefixes")
	}
	if cfg.sqliteDir != "" && cfg.fromBackup {
		return cfg, errors.New("--sqlite-dir and --from-backup are mutually exclusive")
	}
	if cfg.listPrefixes && (cfg.sqliteDir != "" || cfg.fromBackup) {
		return cfg, errors.New("--list-prefixes cannot be combined with --sqlite-dir or --from-backup")
	}
	if cfg.concurrency < minConcurrency {
		cfg.concurrency = minConcurrency
	}
	if cfg.concurrency > maxConcurrency {
		cfg.concurrency = maxConcurrency
	}
	if cfg.maxObjects < 0 {
		return cfg, errors.New("--max-objects must be >= 0")
	}
	if cfg.since != "" && !dateRegex.MatchString(cfg.since) {
		return cfg, fmt.Errorf("invalid --since date %q (expected YYYY-MM-DD)", cfg.since)
	}
	if cfg.until != "" && !dateRegex.MatchString(cfg.until) {
		return cfg, fmt.Errorf("invalid --until date %q (expected YYYY-MM-DD)", cfg.until)
	}
	if cfg.since != "" && cfg.until != "" && cfg.since > cfg.until {
		return cfg, errors.New("--since must be <= --until")
	}
	if cfg.label == "" {
		switch {
		case cfg.envFile == "-":
			cfg.label = "stdin"
		case cfg.envFile != "":
			cfg.label = filepath.Base(cfg.envFile)
		case cfg.sqliteDir != "":
			cfg.label = filepath.Base(cfg.sqliteDir)
		default:
			cfg.label = "env"
		}
	}
	return cfg, nil
}

func runAudit(ctx context.Context, cfg config) (*auditReport, error) {
	if cfg.sqliteDir != "" {
		return runSQLiteDirAudit(ctx, cfg, cfg.sqliteDir, nil)
	}
	if cfg.fromBackup {
		return runBackupSQLiteAudit(ctx, cfg)
	}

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

	s3Cfg, err := resolveS3Settings(envMap, cfg.prefix)
	if err != nil {
		return nil, err
	}

	client, err := objectstore.New(objectstore.Config{
		Endpoint:   s3Cfg.Endpoint,
		Region:     s3Cfg.Region,
		Bucket:     s3Cfg.Bucket,
		AccessKey:  s3Cfg.AccessKey,
		SecretKey:  s3Cfg.SecretKey,
		PathStyle:  s3Cfg.PathStyle,
		HTTPClient: &http.Client{Timeout: httpTimeout},
	})
	if err != nil {
		return nil, fmt.Errorf("init objectstore client: %w", err)
	}
	if client == nil {
		return nil, errors.New("objectstore client is nil")
	}

	var allObjs []objectstore.Object
	var bucketPrefixes []prefixStat
	if cfg.listPrefixes {
		listed, err := client.List(ctx, "")
		if err != nil {
			return nil, fmt.Errorf("list bucket objects: %w", err)
		}
		bucketPrefixes = summarizeTopPrefixes(listed)
		for _, obj := range listed {
			if strings.HasPrefix(obj.Key, s3Cfg.Prefix) {
				allObjs = append(allObjs, obj)
			}
		}
	} else {
		listed, err := client.List(ctx, s3Cfg.Prefix)
		if err != nil {
			return nil, fmt.Errorf("list prefix %q: %w", s3Cfg.Prefix, err)
		}
		allObjs = listed
	}

	selected, inv := selectTrajectoryKeys(allObjs, s3Cfg.Prefix, cfg.since, cfg.until, cfg.maxObjects)
	results := fetchAll(ctx, client, selected, cfg.concurrency)
	report := aggregateReport(cfg.label, s3Cfg.Prefix, bucketPrefixes, inv, results)
	return report, nil
}

func processEnvMap() map[string]string {
	out := make(map[string]string)
	for _, entry := range os.Environ() {
		k, v, ok := strings.Cut(entry, "=")
		if ok && k != "" {
			out[k] = v
		}
	}
	return out
}

func parseSecretFile(path string) (map[string]string, error) {
	if path == "-" {
		data, err := io.ReadAll(io.LimitReader(os.Stdin, 1<<20))
		if err != nil {
			return nil, fmt.Errorf("read env from stdin: %w", err)
		}
		return parseSecretBytes(data)
	}
	cleanPath := filepath.Clean(path)
	// #nosec G304 -- path is explicitly provided by the operator via --env-file
	data, err := os.ReadFile(cleanPath)
	if err != nil {
		return nil, fmt.Errorf("read env file: %w", err)
	}
	return parseSecretBytes(data)
}

func parseSecretBytes(data []byte) (map[string]string, error) {
	// First check for Kubernetes Secret YAML so base64 '=' padding is never parsed as dotenv.
	if kv, ok, err := parseK8sSecretYAML(data); err != nil {
		return nil, err
	} else if ok {
		return kv, nil
	}

	kv := parseDotEnv(string(data))
	if len(kv) > 0 {
		return kv, nil
	}

	if yamlKV, ok := parseFlatYAML(data); ok {
		return yamlKV, nil
	}

	return kv, nil
}

func parseK8sSecretYAML(data []byte) (map[string]string, bool, error) {
	var raw struct {
		Kind       string            `yaml:"kind"`
		Data       map[string]string `yaml:"data"`
		StringData map[string]string `yaml:"stringData"`
	}
	if err := yaml.Unmarshal(data, &raw); err != nil {
		return nil, false, nil
	}
	if !strings.EqualFold(strings.TrimSpace(raw.Kind), "Secret") {
		return nil, false, nil
	}
	if len(raw.Data) == 0 && len(raw.StringData) == 0 {
		return nil, true, nil
	}
	out := make(map[string]string, len(raw.Data)+len(raw.StringData))
	for k, encoded := range raw.Data {
		decoded, err := base64.StdEncoding.DecodeString(strings.TrimSpace(encoded))
		if err != nil {
			return nil, true, fmt.Errorf("decode base64 value for key %q: invalid base64", k)
		}
		out[strings.TrimSpace(k)] = string(decoded)
	}
	for k, v := range raw.StringData {
		out[strings.TrimSpace(k)] = v
	}
	return out, true, nil
}

func parseFlatYAML(data []byte) (map[string]string, bool) {
	var raw map[string]any
	if err := yaml.Unmarshal(data, &raw); err != nil || len(raw) == 0 {
		return nil, false
	}
	out := make(map[string]string, len(raw))
	for k, v := range raw {
		key := strings.TrimSpace(k)
		if key == "" || v == nil {
			continue
		}
		switch val := v.(type) {
		case string:
			out[key] = val
		case bool:
			out[key] = strconv.FormatBool(val)
		case int:
			out[key] = strconv.Itoa(val)
		case int64:
			out[key] = strconv.FormatInt(val, 10)
		case uint64:
			out[key] = strconv.FormatUint(val, 10)
		case float64:
			out[key] = strconv.FormatFloat(val, 'f', -1, 64)
		default:
			return nil, false
		}
	}
	return out, len(out) > 0
}

func parseDotEnv(content string) map[string]string {
	out := make(map[string]string)
	for _, line := range strings.Split(content, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") {
			line = strings.TrimSpace(strings.TrimPrefix(line, "export "))
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if k == "" || strings.ContainsAny(k, " \t:") {
			continue
		}
		if len(v) >= 2 && ((strings.HasPrefix(v, `"`) && strings.HasSuffix(v, `"`)) || (strings.HasPrefix(v, `'`) && strings.HasSuffix(v, `'`))) {
			v = v[1 : len(v)-1]
		}
		out[k] = v
	}
	return out
}

func firstNonEmpty(m map[string]string, keys ...string) string {
	for _, k := range keys {
		if v := strings.TrimSpace(m[k]); v != "" {
			return v
		}
	}
	return ""
}

func normalizePrefix(p string) string {
	p = strings.TrimPrefix(strings.TrimSpace(p), "/")
	if p != "" && !strings.HasSuffix(p, "/") {
		p += "/"
	}
	return p
}

func resolveS3Settings(env map[string]string, prefixOverride string) (s3Settings, error) {
	endpoint := firstNonEmpty(env, "S3_ENDPOINT", "R2_ENDPOINT", "AWS_ENDPOINT_URL")
	region := firstNonEmpty(env, "S3_REGION", "AWS_REGION", "AWS_DEFAULT_REGION")
	if region == "" {
		region = defaultRegion
	}
	bucket := firstNonEmpty(env, "TRAJECTORY_S3_BUCKET", "S3_BUCKET", "R2_BUCKET")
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
			return s3Settings{}, errors.New("invalid S3_PATH_STYLE value (expected true/false/1/0)")
		}
	}

	prefix := normalizePrefix(prefixOverride)
	if strings.TrimSpace(prefixOverride) == "" {
		if envPrefix := strings.TrimSpace(env["TRAJECTORY_S3_PREFIX"]); envPrefix != "" {
			prefix = normalizePrefix(envPrefix)
		} else {
			prefix = defaultPrefix
		}
	}

	var missing []string
	if endpoint == "" {
		missing = append(missing, "S3_ENDPOINT")
	}
	if bucket == "" {
		missing = append(missing, "TRAJECTORY_S3_BUCKET/S3_BUCKET")
	}
	if accessKey == "" {
		missing = append(missing, "S3_ACCESS_KEY")
	}
	if secretKey == "" {
		missing = append(missing, "S3_SECRET_KEY")
	}
	if len(missing) > 0 {
		return s3Settings{}, fmt.Errorf("missing required S3/R2 configuration variables: %s", strings.Join(missing, ", "))
	}

	return s3Settings{
		Endpoint:  endpoint,
		Region:    region,
		Bucket:    bucket,
		AccessKey: accessKey,
		SecretKey: secretKey,
		PathStyle: pathStyle,
		Prefix:    prefix,
	}, nil
}

func summarizeTopPrefixes(objs []objectstore.Object) []prefixStat {
	byPrefix := make(map[string]*prefixStat)
	for _, obj := range objs {
		seg := "(root)"
		if idx := strings.IndexByte(obj.Key, '/'); idx >= 0 {
			seg = obj.Key[:idx+1]
		}
		ps, ok := byPrefix[seg]
		if !ok {
			ps = &prefixStat{Prefix: seg}
			byPrefix[seg] = ps
		}
		ps.Count++
		ps.Bytes += obj.Size
	}
	out := make([]prefixStat, 0, len(byPrefix))
	for _, ps := range byPrefix {
		out = append(out, *ps)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Prefix < out[j].Prefix
	})
	return out
}

func parseTrajectoryKey(key, prefix string) (parsedKey, bool) {
	if !strings.HasPrefix(key, prefix) {
		return parsedKey{}, false
	}
	rel := strings.TrimPrefix(key, prefix)
	parts := strings.Split(rel, "/")
	if len(parts) != 5 {
		return parsedKey{}, false
	}
	year, month, day, trajID, revFile := parts[0], parts[1], parts[2], parts[3], parts[4]
	if !yearRegex.MatchString(year) || !twoDigitRegex.MatchString(month) || !twoDigitRegex.MatchString(day) {
		return parsedKey{}, false
	}
	if !safeIDRegex.MatchString(trajID) {
		return parsedKey{}, false
	}
	m := revFileRegex.FindStringSubmatch(revFile)
	if len(m) != 2 {
		return parsedKey{}, false
	}
	rev, err := strconv.Atoi(m[1])
	if err != nil || rev <= 0 {
		return parsedKey{}, false
	}
	return parsedKey{
		Key:          key,
		Date:         fmt.Sprintf("%s-%s-%s", year, month, day),
		TrajectoryID: trajID,
		Revision:     rev,
	}, true
}

func selectTrajectoryKeys(objs []objectstore.Object, prefix, since, until string, maxObjects int) ([]parsedKey, inventoryReport) {
	inv := inventoryReport{
		PayloadFormats:    make(map[string]int),
		DownloadErrors:    make(map[string]int),
		MonthlyCounts:     make(map[string]int),
		RecentDailyCounts: make(map[string]int),
	}

	bestByID := make(map[string]parsedKey)
	revCountByID := make(map[string]int)

	for _, obj := range objs {
		pk, ok := parseTrajectoryKey(obj.Key, prefix)
		if !ok {
			inv.NonMatchingObjects++
			continue
		}
		pk.Size = obj.Size
		pk.LastModified = obj.LastModified
		inv.RawMatchedObjects++
		inv.TotalBucketBytes += obj.Size

		if pk.Revision > inv.MaxRevision {
			inv.MaxRevision = pk.Revision
		}
		revCountByID[pk.TrajectoryID]++

		prev, exists := bestByID[pk.TrajectoryID]
		if !exists || pk.Revision > prev.Revision || (pk.Revision == prev.Revision && pk.Date > prev.Date) {
			bestByID[pk.TrajectoryID] = pk
		}
	}

	inv.UniqueTrajectories = len(bestByID)
	for id, pk := range bestByID {
		if pk.Revision > 1 || revCountByID[id] > 1 {
			inv.MultiRevisionCount++
		}
	}

	selected := make([]parsedKey, 0, len(bestByID))
	for _, pk := range bestByID {
		if since != "" && pk.Date < since {
			continue
		}
		if until != "" && pk.Date > until {
			continue
		}
		selected = append(selected, pk)
	}

	sort.Slice(selected, func(i, j int) bool {
		if selected[i].Date != selected[j].Date {
			return selected[i].Date > selected[j].Date
		}
		return selected[i].TrajectoryID < selected[j].TrajectoryID
	})

	if maxObjects > 0 && len(selected) > maxObjects {
		selected = selected[:maxObjects]
	}
	inv.SelectedForAudit = len(selected)

	for _, pk := range selected {
		if inv.KeyDateMin == "" || pk.Date < inv.KeyDateMin {
			inv.KeyDateMin = pk.Date
		}
		if inv.KeyDateMax == "" || pk.Date > inv.KeyDateMax {
			inv.KeyDateMax = pk.Date
		}
	}

	return selected, inv
}

func classifyAndDecodePayload(data []byte) (payloadFormat, *trajectory.Trajectory, string) {
	if bytes.HasPrefix(data, []byte("BOBB")) {
		return formatEncryptedBOBB, nil, ""
	}
	if bytes.HasPrefix(data, []byte{0x1f, 0x8b}) || bytes.HasPrefix(data, []byte{0x28, 0xb5, 0x2f, 0xfd}) {
		return formatCompressed, nil, ""
	}
	var traj trajectory.Trajectory
	if err := json.Unmarshal(data, &traj); err != nil {
		return formatParseError, nil, "invalid_json"
	}
	return formatPlaintextJSON, &traj, ""
}

func classifyFetchError(err error) string {
	if err == nil {
		return ""
	}
	var apiErr *objectstore.APIError
	if errors.As(err, &apiErr) {
		if apiErr.Code != "" {
			return fmt.Sprintf("http_%d_%s", apiErr.StatusCode, apiErr.Code)
		}
		return fmt.Sprintf("http_%d", apiErr.StatusCode)
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "timeout"
	}
	return "network_error"
}

func fetchAll(ctx context.Context, client *objectstore.Client, keys []parsedKey, concurrency int) []fetchResult {
	if len(keys) == 0 {
		return nil
	}
	if concurrency < 1 {
		concurrency = 1
	}
	if concurrency > len(keys) {
		concurrency = len(keys)
	}

	results := make([]fetchResult, len(keys))
	jobs := make(chan int, len(keys))
	for i := range keys {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	wg.Add(concurrency)
	for w := 0; w < concurrency; w++ {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				pk := keys[idx]
				res := fetchResult{key: pk}
				rc, err := client.Get(ctx, pk.Key)
				if err != nil {
					res.format = formatDownloadError
					res.errSummary = classifyFetchError(err)
					results[idx] = res
					continue
				}
				data, readErr := io.ReadAll(io.LimitReader(rc, maxObjectBytes+1))
				closeErr := rc.Close()
				if readErr != nil {
					res.format = formatDownloadError
					res.errSummary = "read_error"
					results[idx] = res
					continue
				}
				if closeErr != nil {
					res.format = formatDownloadError
					res.errSummary = "close_error"
					results[idx] = res
					continue
				}
				res.bytesRead = int64(len(data))
				if len(data) > maxObjectBytes {
					res.format = formatParseError
					res.errSummary = "oversized_object"
					results[idx] = res
					continue
				}
				format, traj, errSummary := classifyAndDecodePayload(data)
				res.format = format
				res.traj = traj
				res.errSummary = errSummary
				results[idx] = res
			}
		}()
	}
	wg.Wait()
	return results
}

func scopeClassOf(scopeID string) string {
	s := strings.ToLower(strings.TrimSpace(scopeID))
	switch {
	case s == "townhall":
		return "townhall"
	case s == "dm" || strings.HasPrefix(s, "dm_") || strings.HasPrefix(s, "dm:"):
		return "dm"
	default:
		return "other"
	}
}

func redactTrajectoryID(id, scopeClass string) string {
	if scopeClass == "dm" || strings.Contains(strings.ToLower(id), "dm_") {
		sum := sha256.Sum256([]byte(id))
		return "dm_" + hex.EncodeToString(sum[:])[:12]
	}
	return id
}

func labelOrUnknown(s string) string {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return "(empty)"
	}
	return trimmed
}

func percentileSortedFloat(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	pos := p * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo] + frac*(sorted[hi]-sorted[lo])
}

func summarizeFloats(vals []float64) floatSummary {
	if len(vals) == 0 {
		return floatSummary{}
	}
	sorted := make([]float64, len(vals))
	copy(sorted, vals)
	sort.Float64s(sorted)
	var sum float64
	for _, v := range sorted {
		sum += v
	}
	return floatSummary{
		Count:  len(sorted),
		Min:    sorted[0],
		P25:    percentileSortedFloat(sorted, 0.25),
		Median: percentileSortedFloat(sorted, 0.50),
		Mean:   sum / float64(len(sorted)),
		P75:    percentileSortedFloat(sorted, 0.75),
		Max:    sorted[len(sorted)-1],
	}
}

func summarizeInts(vals []int) intSummary {
	if len(vals) == 0 {
		return intSummary{}
	}
	fvals := make([]float64, len(vals))
	out := intSummary{Count: len(vals)}
	for i, v := range vals {
		fvals[i] = float64(v)
		switch {
		case v == 0:
			out.Zero++
		case v <= 3:
			out.OneTo3++
		case v <= 9:
			out.Four9++
		default:
			out.TenPl++
		}
	}
	sort.Float64s(fvals)
	out.Min = int(fvals[0])
	out.Max = int(fvals[len(fvals)-1])
	out.P50 = percentileSortedFloat(fvals, 0.50)
	out.P90 = percentileSortedFloat(fvals, 0.90)
	return out
}

type toolAccum struct {
	calls     int
	failures  int
	durations []float64
}

func aggregateReport(label, prefix string, bucketPrefixes []prefixStat, inv inventoryReport, results []fetchResult) *auditReport {
	report := &auditReport{
		Label:              label,
		Prefix:             prefix,
		BucketPrefixes:     bucketPrefixes,
		Inventory:          inv,
		FrontendCounts:     make(map[string]int),
		ExecutionKinds:     make(map[string]int),
		PrivacyLevels:      make(map[string]int),
		ExportApproved:     make(map[string]int),
		ScopeClasses:       make(map[string]int),
		ModelCounts:        make(map[string]int),
		FinalModelCounts:   make(map[string]int),
		TerminationReasons: make(map[string]int),
		ConsolidationTiers: make(map[string]int),
		AttentionTools:     make(map[string]int),
		Routing: routingSummary{
			InitialToFinalTier: make(map[string]int),
			FinalAdapterIDs:    make(map[string]int),
			EscalationReasons:  make(map[string]int),
			ErrorClasses:       make(map[string]int),
		},
		Knowledge: knowledgeSummary{
			TopPublicSkillIDs: make(map[string]int),
		},
	}

	for _, name := range attentionTools {
		report.AttentionTools[name] = 0
	}

	var rewards []float64
	var stepCounts []int
	var routeLatencies []float64
	dailyCounts := make(map[string]int)
	toolsByName := make(map[string]*toolAccum)
	attentionSet := make(map[string]bool, len(attentionTools))
	for _, name := range attentionTools {
		attentionSet[name] = true
	}

	type scoredCandidate struct {
		cand       highSignalCandidate
		totalTools int
	}
	var candidates []scoredCandidate

	for _, res := range results {
		report.Inventory.PayloadFormats[string(res.format)]++
		report.Inventory.DownloadedBytes += res.bytesRead
		if res.errSummary != "" {
			report.Inventory.DownloadErrors[res.errSummary]++
		}
		if res.format != formatPlaintextJSON || res.traj == nil {
			continue
		}

		t := res.traj

		// Date buckets from CreatedAt when present, otherwise key date.
		dayStr := res.key.Date
		if !t.CreatedAt.IsZero() {
			ts := t.CreatedAt.UTC()
			dayStr = ts.Format("2006-01-02")
			if report.Inventory.CreatedAtMin == "" || dayStr < report.Inventory.CreatedAtMin {
				report.Inventory.CreatedAtMin = dayStr
			}
			if report.Inventory.CreatedAtMax == "" || dayStr > report.Inventory.CreatedAtMax {
				report.Inventory.CreatedAtMax = dayStr
			}
		}
		if len(dayStr) >= 7 {
			report.Inventory.MonthlyCounts[dayStr[:7]]++
		}
		dailyCounts[dayStr]++

		// Scope & Privacy
		report.FrontendCounts[labelOrUnknown(t.FrontendID)]++
		report.ExecutionKinds[labelOrUnknown(t.ExecutionKind)]++
		privLevel := labelOrUnknown(t.PrivacyLevel)
		report.PrivacyLevels[privLevel]++
		report.ExportApproved[strconv.FormatBool(t.ExportApproved)]++
		scopeClass := scopeClassOf(t.ScopeID)
		report.ScopeClasses[scopeClass]++

		// Models & Routing
		report.ModelCounts[labelOrUnknown(t.Model)]++
		report.FinalModelCounts[labelOrUnknown(t.FinalModel)]++
		initTier := labelOrUnknown(t.InitialTier)
		finalTier := labelOrUnknown(t.FinalTier)
		report.Routing.InitialToFinalTier[initTier+" -> "+finalTier]++
		if strings.TrimSpace(t.FinalAdapterID) != "" {
			report.Routing.FinalAdapterIDs[strings.TrimSpace(t.FinalAdapterID)]++
		}
		if t.EscalationCount > 0 {
			report.Routing.TrajectoriesWithEsc++
			report.Routing.TotalEscalations += t.EscalationCount
		}
		if t.EscalationBlocked {
			report.Routing.EscalationBlockedCount++
		}
		if strings.TrimSpace(t.EscalationReason) != "" {
			report.Routing.EscalationReasons[strings.TrimSpace(t.EscalationReason)]++
		}
		for _, rh := range t.RoutingHistory {
			report.Routing.RouteEventCount++
			if rh.LatencyMS > 0 {
				routeLatencies = append(routeLatencies, float64(rh.LatencyMS))
			}
			if strings.TrimSpace(rh.ErrorClass) != "" {
				report.Routing.ErrorClasses[strings.TrimSpace(rh.ErrorClass)]++
			}
		}

		// Outcomes, Rewards & Feedback
		termReason := labelOrUnknown(t.Breakdown.TerminationReason)
		report.TerminationReasons[termReason]++
		rewards = append(rewards, t.Reward)
		switch {
		case t.Reward < 0:
			report.RewardNegative++
		case t.Reward > 0:
			report.RewardPositive++
		default:
			report.RewardZero++
		}
		if t.Breakdown.HasUserFeedback {
			report.Feedback.Total++
			switch {
			case t.Breakdown.UserFeedback > 0:
				report.Feedback.Positive++
			case t.Breakdown.UserFeedback < 0:
				report.Feedback.Negative++
			default:
				report.Feedback.Neutral++
			}
			if strings.TrimSpace(t.Breakdown.FeedbackNote) != "" {
				report.Feedback.WithNote++
			}
		}

		cTier := trajectory.ConsolidationTier(t)
		report.ConsolidationTiers[fmt.Sprintf("tier_%d", cTier)]++

		// Steps & Tools
		stepCounts = append(stepCounts, len(t.Steps))
		var stepsOK, stepsFail int
		toolSet := make(map[string]struct{})
		for _, s := range t.Steps {
			report.TotalSteps++
			if strings.TrimSpace(s.Thought) != "" {
				report.ThoughtSteps++
			}
			if s.Attempt > 1 {
				report.RetrySteps++
			}
			name := labelOrUnknown(s.Action)
			toolSet[name] = struct{}{}
			acc, ok := toolsByName[name]
			if !ok {
				acc = &toolAccum{}
				toolsByName[name] = acc
			}
			acc.calls++
			if s.ExitCode != nil && *s.ExitCode != 0 {
				acc.failures++
				stepsFail++
			} else {
				stepsOK++
			}
			if s.DurationMs > 0 {
				acc.durations = append(acc.durations, float64(s.DurationMs))
			}
			if attentionSet[name] {
				report.AttentionTools[name]++
			}
		}

		// Knowledge & Provenance
		_, manifestJSON, parsedMems, parsedSkills := trajectory.ParseTaskStateProvenance(t.TaskState)
		if len(manifestJSON) > 0 || len(parsedMems) > 0 || len(parsedSkills) > 0 {
			report.Knowledge.WithProvenanceBlock++
		}
		mergedSkills := trajectory.MergeVersionIDs(t.ActiveSkills, parsedSkills)
		mergedMems := trajectory.MergeVersionIDs(t.ActiveMemories, parsedMems)
		if len(mergedSkills) > 0 {
			report.Knowledge.WithActiveSkills++
			if privLevel == "public" {
				for _, sk := range mergedSkills {
					report.Knowledge.TopPublicSkillIDs[sk]++
				}
			}
		}
		if len(mergedMems) > 0 {
			report.Knowledge.WithActiveMemories++
		}

		// High-signal candidate (metadata only)
		toolsList := make([]string, 0, len(toolSet))
		for name := range toolSet {
			toolsList = append(toolsList, name)
		}
		sort.Strings(toolsList)
		modelLabel := labelOrUnknown(t.FinalModel)
		if modelLabel == "(empty)" {
			modelLabel = labelOrUnknown(t.Model)
		}
		tierLabel := labelOrUnknown(t.FinalTier)
		if tierLabel == "(empty)" {
			tierLabel = labelOrUnknown(t.InitialTier)
		}
		candidates = append(candidates, scoredCandidate{
			cand: highSignalCandidate{
				ID:                redactTrajectoryID(t.ID, scopeClass),
				Date:              dayStr,
				ScopeClass:        scopeClass,
				ConsolidationTier: cTier,
				Model:             modelLabel,
				Tier:              tierLabel,
				Reward:            t.Reward,
				TerminationReason: termReason,
				StepsOK:           stepsOK,
				StepsFail:         stepsFail,
				Tools:             toolsList,
			},
			totalTools: len(t.Steps),
		})
	}

	if len(report.Inventory.DownloadErrors) == 0 {
		report.Inventory.DownloadErrors = nil
	}

	// Keep most recent N days
	days := make([]string, 0, len(dailyCounts))
	for d := range dailyCounts {
		days = append(days, d)
	}
	sort.Strings(days)
	if len(days) > maxRecentDays {
		days = days[len(days)-maxRecentDays:]
	}
	for _, d := range days {
		report.Inventory.RecentDailyCounts[d] = dailyCounts[d]
	}

	report.RewardStats = summarizeFloats(rewards)
	report.StepsPerTrajectory = summarizeInts(stepCounts)
	if report.TotalSteps > 0 {
		report.ThoughtStepRate = float64(report.ThoughtSteps) / float64(report.TotalSteps)
	}

	if len(routeLatencies) > 0 {
		sort.Float64s(routeLatencies)
		report.Routing.LatencySamples = len(routeLatencies)
		report.Routing.LatencyP50Ms = percentileSortedFloat(routeLatencies, 0.50)
		report.Routing.LatencyP95Ms = percentileSortedFloat(routeLatencies, 0.95)
	}

	toolStats := make([]toolStat, 0, len(toolsByName))
	for name, acc := range toolsByName {
		sort.Float64s(acc.durations)
		var rate float64
		if acc.calls > 0 {
			rate = float64(acc.failures) / float64(acc.calls)
		}
		toolStats = append(toolStats, toolStat{
			Name:        name,
			Calls:       acc.calls,
			Failures:    acc.failures,
			FailureRate: rate,
			P50Ms:       percentileSortedFloat(acc.durations, 0.50),
			P95Ms:       percentileSortedFloat(acc.durations, 0.95),
		})
	}
	sort.Slice(toolStats, func(i, j int) bool {
		if toolStats[i].Calls != toolStats[j].Calls {
			return toolStats[i].Calls > toolStats[j].Calls
		}
		return toolStats[i].Name < toolStats[j].Name
	})
	report.ToolStats = toolStats

	// Trim TopPublicSkillIDs to top N
	if len(report.Knowledge.TopPublicSkillIDs) > maxTopSkills {
		top := sortedCounts(report.Knowledge.TopPublicSkillIDs)
		trimmed := make(map[string]int, maxTopSkills)
		for _, kv := range top[:maxTopSkills] {
			trimmed[kv.k] = kv.v
		}
		report.Knowledge.TopPublicSkillIDs = trimmed
	}

	// Sort high-signal candidates
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].cand.ConsolidationTier != candidates[j].cand.ConsolidationTier {
			return candidates[i].cand.ConsolidationTier < candidates[j].cand.ConsolidationTier
		}
		if candidates[i].cand.Reward != candidates[j].cand.Reward {
			return candidates[i].cand.Reward < candidates[j].cand.Reward
		}
		if candidates[i].totalTools != candidates[j].totalTools {
			return candidates[i].totalTools > candidates[j].totalTools
		}
		return candidates[i].cand.ID < candidates[j].cand.ID
	})
	limit := maxHighSignalItems
	if len(candidates) < limit {
		limit = len(candidates)
	}
	report.HighSignal = make([]highSignalCandidate, limit)
	for i := 0; i < limit; i++ {
		report.HighSignal[i] = candidates[i].cand
	}

	return report
}

type kvCount struct {
	k string
	v int
}

func sortedCounts(m map[string]int) []kvCount {
	out := make([]kvCount, 0, len(m))
	for k, v := range m {
		out = append(out, kvCount{k: k, v: v})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].v != out[j].v {
			return out[i].v > out[j].v
		}
		return out[i].k < out[j].k
	})
	return out
}

func sortedAlphaCounts(m map[string]int) []kvCount {
	out := make([]kvCount, 0, len(m))
	for k, v := range m {
		out = append(out, kvCount{k: k, v: v})
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].k < out[j].k
	})
	return out
}

func formatBytes(b int64) string {
	switch {
	case b >= 1<<30:
		return fmt.Sprintf("%.2f GiB", float64(b)/float64(1<<30))
	case b >= 1<<20:
		return fmt.Sprintf("%.2f MiB", float64(b)/float64(1<<20))
	case b >= 1<<10:
		return fmt.Sprintf("%.2f KiB", float64(b)/float64(1<<10))
	default:
		return fmt.Sprintf("%d B", b)
	}
}

func writeCountMap(sb *strings.Builder, title string, m map[string]int, alpha bool) {
	if len(m) == 0 {
		return
	}
	fmt.Fprintf(sb, "- **%s:** ", title)
	items := sortedCounts(m)
	if alpha {
		items = sortedAlphaCounts(m)
	}
	parts := make([]string, len(items))
	for i, it := range items {
		parts[i] = fmt.Sprintf("`%s`: %d", it.k, it.v)
	}
	sb.WriteString(strings.Join(parts, ", "))
	sb.WriteByte('\n')
}

func renderMarkdown(r *auditReport) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "# Trace Audit: %s\n\n", r.Label)
	fmt.Fprintf(&sb, "- **Prefix:** `%s`\n\n", r.Prefix)

	if len(r.BucketPrefixes) > 0 {
		sb.WriteString("## Bucket Top-Level Prefixes\n\n")
		sb.WriteString("| Prefix | Objects | Total Size |\n")
		sb.WriteString("| :--- | ---: | ---: |\n")
		for _, ps := range r.BucketPrefixes {
			fmt.Fprintf(&sb, "| `%s` | %d | %s |\n", ps.Prefix, ps.Count, formatBytes(ps.Bytes))
		}
		sb.WriteByte('\n')
	}

	sb.WriteString("## Inventory\n\n")
	fmt.Fprintf(&sb, "- **Matched objects:** %d (non-matching under prefix: %d)\n", r.Inventory.RawMatchedObjects, r.Inventory.NonMatchingObjects)
	fmt.Fprintf(&sb, "- **Unique trajectories:** %d (selected for audit: %d)\n", r.Inventory.UniqueTrajectories, r.Inventory.SelectedForAudit)
	fmt.Fprintf(&sb, "- **Multi-revision trajectories:** %d (max revision: %d)\n", r.Inventory.MultiRevisionCount, r.Inventory.MaxRevision)
	fmt.Fprintf(&sb, "- **Size:** %s total in bucket, %s downloaded\n", formatBytes(r.Inventory.TotalBucketBytes), formatBytes(r.Inventory.DownloadedBytes))
	if r.Inventory.KeyDateMin != "" {
		fmt.Fprintf(&sb, "- **Key date range:** %s .. %s\n", r.Inventory.KeyDateMin, r.Inventory.KeyDateMax)
	}
	if r.Inventory.CreatedAtMin != "" {
		fmt.Fprintf(&sb, "- **Created-at range:** %s .. %s\n", r.Inventory.CreatedAtMin, r.Inventory.CreatedAtMax)
	}
	writeCountMap(&sb, "Payload formats", r.Inventory.PayloadFormats, false)
	writeCountMap(&sb, "Download/decode errors", r.Inventory.DownloadErrors, false)
	writeCountMap(&sb, "Monthly volume", r.Inventory.MonthlyCounts, true)
	writeCountMap(&sb, "Recent daily volume", r.Inventory.RecentDailyCounts, true)
	sb.WriteByte('\n')

	sb.WriteString("## Scope & Privacy\n\n")
	writeCountMap(&sb, "Frontend", r.FrontendCounts, false)
	writeCountMap(&sb, "Execution kind", r.ExecutionKinds, false)
	writeCountMap(&sb, "Privacy level", r.PrivacyLevels, false)
	writeCountMap(&sb, "Export approved", r.ExportApproved, false)
	writeCountMap(&sb, "Scope class", r.ScopeClasses, false)
	sb.WriteByte('\n')

	sb.WriteString("## Models & Routing\n\n")
	writeCountMap(&sb, "Start model", r.ModelCounts, false)
	writeCountMap(&sb, "Final model", r.FinalModelCounts, false)
	writeCountMap(&sb, "Initial -> Final tier", r.Routing.InitialToFinalTier, false)
	writeCountMap(&sb, "Final adapter ID", r.Routing.FinalAdapterIDs, false)
	fmt.Fprintf(&sb, "- **Escalations:** %d trajectories (%d total escalations, %d blocked)\n",
		r.Routing.TrajectoriesWithEsc, r.Routing.TotalEscalations, r.Routing.EscalationBlockedCount)
	writeCountMap(&sb, "Escalation reasons", r.Routing.EscalationReasons, false)
	writeCountMap(&sb, "Route error classes", r.Routing.ErrorClasses, false)
	if r.Routing.LatencySamples > 0 {
		fmt.Fprintf(&sb, "- **Route latency:** %d events (%d samples), p50=%.0fms, p95=%.0fms\n",
			r.Routing.RouteEventCount, r.Routing.LatencySamples, r.Routing.LatencyP50Ms, r.Routing.LatencyP95Ms)
	} else {
		fmt.Fprintf(&sb, "- **Route events:** %d (no positive latency samples)\n", r.Routing.RouteEventCount)
	}
	sb.WriteByte('\n')

	sb.WriteString("## Outcomes, Rewards & Feedback\n\n")
	writeCountMap(&sb, "Termination reasons", r.TerminationReasons, false)
	if r.RewardStats.Count > 0 {
		fmt.Fprintf(&sb, "- **r_eval:** n=%d, min=%.3f, p25=%.3f, median=%.3f, mean=%.3f, p75=%.3f, max=%.3f (neg=%d, zero=%d, pos=%d)\n",
			r.RewardStats.Count, r.RewardStats.Min, r.RewardStats.P25, r.RewardStats.Median, r.RewardStats.Mean, r.RewardStats.P75, r.RewardStats.Max,
			r.RewardNegative, r.RewardZero, r.RewardPositive)
	}
	fmt.Fprintf(&sb, "- **User feedback:** total=%d (pos=%d, neutral=%d, neg=%d, with_note=%d)\n",
		r.Feedback.Total, r.Feedback.Positive, r.Feedback.Neutral, r.Feedback.Negative, r.Feedback.WithNote)
	writeCountMap(&sb, "Consolidation tiers", r.ConsolidationTiers, true)
	sb.WriteByte('\n')

	sb.WriteString("## Steps & Tools\n\n")
	fmt.Fprintf(&sb, "- **Total steps:** %d (thought present: %d / %.1f%%, retry attempt>1: %d)\n",
		r.TotalSteps, r.ThoughtSteps, r.ThoughtStepRate*100, r.RetrySteps)
	if r.StepsPerTrajectory.Count > 0 {
		fmt.Fprintf(&sb, "- **Steps per trajectory:** min=%d, p50=%.1f, p90=%.1f, max=%d (0:%d, 1-3:%d, 4-9:%d, 10+:%d)\n",
			r.StepsPerTrajectory.Min, r.StepsPerTrajectory.P50, r.StepsPerTrajectory.P90, r.StepsPerTrajectory.Max,
			r.StepsPerTrajectory.Zero, r.StepsPerTrajectory.OneTo3, r.StepsPerTrajectory.Four9, r.StepsPerTrajectory.TenPl)
	}
	writeCountMap(&sb, "Attention tools", r.AttentionTools, true)
	if len(r.ToolStats) > 0 {
		sb.WriteString("\n| Tool | Calls | Failures | Fail Rate | p50 (ms) | p95 (ms) |\n")
		sb.WriteString("| :--- | ---: | ---: | ---: | ---: | ---: |\n")
		for _, ts := range r.ToolStats {
			fmt.Fprintf(&sb, "| `%s` | %d | %d | %.1f%% | %.0f | %.0f |\n",
				ts.Name, ts.Calls, ts.Failures, ts.FailureRate*100, ts.P50Ms, ts.P95Ms)
		}
	}
	sb.WriteByte('\n')

	sb.WriteString("## Knowledge & Provenance\n\n")
	fmt.Fprintf(&sb, "- **Active skills:** %d trajectories\n", r.Knowledge.WithActiveSkills)
	fmt.Fprintf(&sb, "- **Active memories:** %d trajectories\n", r.Knowledge.WithActiveMemories)
	fmt.Fprintf(&sb, "- **Provenance manifest block:** %d trajectories\n", r.Knowledge.WithProvenanceBlock)
	writeCountMap(&sb, "Top public skill IDs", r.Knowledge.TopPublicSkillIDs, false)
	sb.WriteByte('\n')

	if len(r.HighSignal) > 0 {
		sb.WriteString("## Top High-Signal Candidates (metadata only)\n\n")
		sb.WriteString("| ID | Date | Scope | C-Tier | Model | Route Tier | r_eval | Termination | Steps (ok/fail) | Tools |\n")
		sb.WriteString("| :--- | :--- | :--- | :---: | :--- | :--- | ---: | :--- | :---: | :--- |\n")
		for _, c := range r.HighSignal {
			fmt.Fprintf(&sb, "| `%s` | %s | %s | %d | `%s` | `%s` | %.2f | `%s` | %d/%d | %s |\n",
				c.ID, c.Date, c.ScopeClass, c.ConsolidationTier, c.Model, c.Tier, c.Reward, c.TerminationReason,
				c.StepsOK, c.StepsFail, strings.Join(c.Tools, ", "))
		}
		sb.WriteByte('\n')
	}

	if r.SQLite != nil {
		renderSQLiteMarkdown(&sb, r.SQLite)
	}

	if r.Diagnostics != nil {
		renderDiagnosticsMarkdown(&sb, r.Diagnostics)
	}

	return sb.String()
}
