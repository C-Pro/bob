package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"bob/internal/trajectory"
)

const (
	maxFailedVerbs   = 12
	maxS1DetailItems = 10
)

var (
	httpStatusRegex = regexp.MustCompile(`(?:returned|status(?:\s+code)?|http(?:/[0-9.]+)?)\s*[:=]?\s*([45]\d{2})\b`)
	safeVerbRegex   = regexp.MustCompile(`^[a-zA-Z][a-zA-Z0-9._+-]{0,20}$`)
	privacyKeywords = []string{"api_key", "password", "secret", "token", "credential", "private"}
	searchProviders = []string{"exa", "tavily", "parallel", "searxng", "wikipedia"}
)

type sandboxRequestDiag struct {
	Total           int            `json:"total"`
	Failed          int            `json:"failed"`
	ExitCodeNonZero int            `json:"exit_code_nonzero"`
	ObsErrorOnly    int            `json:"obs_error_only"`
	ErrorBuckets    map[string]int `json:"error_buckets,omitempty"`
	Drivers         map[string]int `json:"drivers,omitempty"`
	Networks        map[string]int `json:"networks,omitempty"`
	HasDomains      int            `json:"has_domains"`
	DomainsBuckets  map[string]int `json:"domains_count_buckets,omitempty"`
	HasMounts       int            `json:"has_mounts"`
	HasImage        int            `json:"has_image"`
	HasLifetime     int            `json:"has_lifetime"`
	FailedByModel   map[string]int `json:"failed_by_model,omitempty"`
	FailedByMonth   map[string]int `json:"failed_by_month,omitempty"`
}

type sandboxExecSlowDiag struct {
	Count         int            `json:"count"`
	ExitCodes     map[string]int `json:"exit_codes,omitempty"`
	ErrorBuckets  map[string]int `json:"error_buckets,omitempty"`
	HasTimeoutArg int            `json:"has_timeout_arg"`
	ByModel       map[string]int `json:"by_model,omitempty"`
}

type sandboxExecDiag struct {
	Total           int                 `json:"total"`
	Failed          int                 `json:"failed"`
	ExitCodes       map[string]int      `json:"exit_codes,omitempty"`
	ErrorBuckets    map[string]int      `json:"error_buckets,omitempty"`
	TopFailedVerbs  map[string]int      `json:"top_failed_verbs,omitempty"`
	DurationBuckets map[string]int      `json:"duration_buckets,omitempty"`
	SlowCallsGe30s  sandboxExecSlowDiag `json:"slow_calls_ge_30s"`
}

type webFetchDiag struct {
	Total               int            `json:"total"`
	Failed              int            `json:"failed"`
	ErrorBuckets        map[string]int `json:"error_buckets,omitempty"`
	FailedByMonth       map[string]int `json:"failed_by_month,omitempty"`
	FailedByModel       map[string]int `json:"failed_by_model,omitempty"`
	TrajectoriesWithErr int            `json:"trajectories_with_error"`
	MaxErrsInOneTraj    int            `json:"max_errors_in_one_trajectory"`
	Top3TrajShare       float64        `json:"top3_trajectory_share"`
}

type webSearchDiag struct {
	Total         int            `json:"total"`
	Failed        int            `json:"failed"`
	ErrorBuckets  map[string]int `json:"error_buckets,omitempty"`
	ProvidersSeen map[string]int `json:"providers_seen_in_failures,omitempty"`
	FailedByMonth map[string]int `json:"failed_by_month,omitempty"`
	FailedByModel map[string]int `json:"failed_by_model,omitempty"`
}

type compactionMonthDiag struct {
	Month        string         `json:"month"`
	Total        int            `json:"total"`
	Verdicts     map[string]int `json:"verdicts,omitempty"`
	InputBytesP5 float64        `json:"input_bytes_p50"`
}

type system1DetailItem struct {
	Date                     string   `json:"date"`
	Task                     string   `json:"task"`
	ProbeTrigger             string   `json:"probe_trigger,omitempty"`
	PrefixTokens             int      `json:"prefix_tokens"`
	SuffixTokens             int      `json:"suffix_tokens"`
	Truncated                bool     `json:"truncated"`
	RetainedSteps            int      `json:"retained_steps"`
	OmittedSteps             int      `json:"omitted_steps"`
	OmittedSections          []string `json:"omitted_sections,omitempty"`
	EssentialEvidencePresent bool     `json:"essential_evidence_present"`
	CalibrationProfile       string   `json:"calibration_profile,omitempty"`
	Choice                   string   `json:"choice,omitempty"`
	AppliedAction            string   `json:"applied_action,omitempty"`
}

type compactionRecallDiag struct {
	CompactionsByMonth      []compactionMonthDiag `json:"compactions_by_month,omitempty"`
	RecallTotalCalls        int                   `json:"recall_total_calls"`
	RecallUniqueTrajs       int                   `json:"recall_unique_trajectories"`
	RecallMaxCallsInOneTraj int                   `json:"recall_max_calls_in_one_trajectory"`
	RecallTrajBuckets       map[string]int        `json:"recall_traj_call_buckets,omitempty"`
	RecallArgShapes         map[string]int        `json:"recall_arg_shapes,omitempty"`
	RecallFields            map[string]int        `json:"recall_fields,omitempty"`
	RecallTiming            map[string]int        `json:"recall_timing,omitempty"`
	RecalledCompactedIter   int                   `json:"recalled_compacted_iter"`
	RecalledUncompactedIter int                   `json:"recalled_uncompacted_iter"`
	RecalledStepActions     map[string]int        `json:"recalled_step_actions,omitempty"`
	System1Details          []system1DetailItem   `json:"system1_details,omitempty"`
}

type townhallPrivacyDiag struct {
	Total               int            `json:"total"`
	PrivateCount        int            `json:"private_count"`
	PublicCount         int            `json:"public_count"`
	MatchedInUserInput  map[string]int `json:"matched_in_user_input,omitempty"`
	MatchedInBasePrompt map[string]int `json:"matched_in_base_prompt,omitempty"`
	MatchedInProvenance map[string]int `json:"matched_in_provenance,omitempty"`
	PrivateNoKeyword    int            `json:"private_no_keyword_match"`
	ByMonth             map[string]int `json:"by_month,omitempty"`
}

type knowledgeDiag struct {
	ItemScopes              map[string]int `json:"item_scopes,omitempty"`
	ItemsWithActiveVersion  int            `json:"items_with_active_version"`
	SkillVersionStatuses    map[string]int `json:"skill_version_statuses,omitempty"`
	MemoryVersionStatuses   map[string]int `json:"memory_version_statuses,omitempty"`
	ManifestPresent         int            `json:"manifest_present"`
	ManifestParseErrors     int            `json:"manifest_parse_errors,omitempty"`
	ManifestSectionPresence map[string]int `json:"manifest_section_presence,omitempty"`
	ManifestSectionNonEmpty map[string]int `json:"manifest_section_non_empty,omitempty"`
}

type diagnosticsReport struct {
	SandboxRequest      sandboxRequestDiag   `json:"sandbox_request"`
	SandboxExec         sandboxExecDiag      `json:"sandbox_exec"`
	WebFetch            webFetchDiag         `json:"web_fetch"`
	WebSearch           webSearchDiag        `json:"web_search"`
	CompactionAndRecall compactionRecallDiag `json:"compaction_and_recall"`
	TownhallPrivacy     townhallPrivacyDiag  `json:"townhall_privacy"`
	Knowledge           knowledgeDiag        `json:"knowledge"`
}

type diagCompactionEvent struct {
	trajID        string
	date          string
	shouldCompact bool
	rubricVerdict string
	compactedUpTo int
	inputBytes    int
}

type diagSystem1Event struct {
	date    string
	payload trajectory.SystemOneDecisionPayload
}

func scanKnowledgeDiag(ctx context.Context, db *sql.DB, tables map[string]bool, out *knowledgeDiag) error {
	if tables["knowledge_items"] {
		hasChatID, err := tableHasColumn(ctx, db, "knowledge_items", "chat_id")
		if err != nil {
			return err
		}
		hasActiveVer, err := tableHasColumn(ctx, db, "knowledge_items", "active_version_id")
		if err != nil {
			return err
		}
		if hasChatID && hasActiveVer {
			rows, err := db.QueryContext(ctx, "SELECT kind, status, chat_id, active_version_id FROM knowledge_items")
			if err != nil {
				return err
			}
			for rows.Next() {
				var kind, status, chatID string
				var activeVer sql.NullString
				if err := rows.Scan(&kind, &status, &chatID, &activeVer); err != nil {
					_ = rows.Close()
					return err
				}
				key := labelOrUnknown(kind) + ":" + labelOrUnknown(status) + ":" + scopeClassOf(chatID)
				out.ItemScopes[key]++
				if activeVer.Valid && strings.TrimSpace(activeVer.String) != "" {
					out.ItemsWithActiveVersion++
				}
			}
			if err := rows.Err(); err != nil {
				_ = rows.Close()
				return err
			}
			if err := rows.Close(); err != nil {
				return err
			}
		}
	}

	if tables["skill_versions"] {
		if err := scanVersionStatuses(ctx, db, "SELECT status, index_status FROM skill_versions", out.SkillVersionStatuses); err != nil {
			return err
		}
	}
	if tables["memory_versions"] {
		if err := scanVersionStatuses(ctx, db, "SELECT status, index_status FROM memory_versions", out.MemoryVersionStatuses); err != nil {
			return err
		}
	}
	return nil
}

func scanVersionStatuses(ctx context.Context, db *sql.DB, query string, dst map[string]int) error {
	rows, err := db.QueryContext(ctx, query)
	if err != nil {
		return err
	}
	for rows.Next() {
		var status, indexStatus string
		if err := rows.Scan(&status, &indexStatus); err != nil {
			_ = rows.Close()
			return err
		}
		dst[labelOrUnknown(status)+":"+labelOrUnknown(indexStatus)]++
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return err
	}
	return rows.Close()
}

func isObsError(obs string) bool {
	trimmed := strings.ToLower(strings.TrimSpace(obs))
	if trimmed == "" {
		return false
	}
	return strings.HasPrefix(trimmed, "error:") ||
		strings.HasPrefix(trimmed, "error ") ||
		strings.HasPrefix(trimmed, "failed to ") ||
		strings.Contains(trimmed, "sandbox request rejected") ||
		strings.Contains(trimmed, "failed to parse sandbox_request")
}

func classifySandboxRequestError(obs string) string {
	lower := strings.ToLower(obs)
	switch {
	case strings.Contains(lower, "already has an active sandbox"):
		return "already_active_sandbox"
	case strings.Contains(lower, "already have a pending sandbox request") || strings.Contains(lower, "pending sandbox awaiting approval"):
		return "already_pending_approval"
	case strings.Contains(lower, "currently being created"):
		return "creating_in_progress"
	case strings.Contains(lower, "network mode") && strings.Contains(lower, "not permitted"):
		return "network_mode_not_permitted"
	case strings.Contains(lower, "invalid network configuration") || strings.Contains(lower, "allowed_domains") || strings.Contains(lower, "domain"):
		switch {
		case strings.Contains(lower, "wildcard"):
			return "invalid_network_config:wildcard"
		case strings.Contains(lower, "scheme"):
			return "invalid_network_config:scheme"
		case strings.Contains(lower, "restricted"):
			return "invalid_network_config:restricted"
		case strings.Contains(lower, "none"):
			return "invalid_network_config:none"
		case strings.Contains(lower, "domain"):
			return "invalid_network_config:domain"
		default:
			return "invalid_network_config"
		}
	case strings.Contains(lower, "driver") && (strings.Contains(lower, "not available") || strings.Contains(lower, "not found")):
		return "driver_not_available"
	case strings.Contains(lower, "invalid mount") || strings.Contains(lower, "invalid sandbox mount path") || strings.Contains(lower, "invalid user workspace"):
		return "invalid_mount"
	case strings.Contains(lower, "failed to parse sandbox_request"):
		return "invalid_args_json"
	case strings.Contains(lower, "sandbox execution is disabled") || strings.Contains(lower, "not configured on this server"):
		return "sandbox_disabled"
	case strings.Contains(lower, "strictly available in 1-on-1 direct messages"):
		return "not_dm"
	case strings.Contains(lower, "failed to send approval card"):
		return "approval_card_send_failed"
	default:
		return "other_error"
	}
}

func classifySandboxExecError(exitCode *int, obs string) string {
	lower := strings.ToLower(obs)
	switch {
	case strings.Contains(lower, "no active sandbox"):
		return "no_active_sandbox"
	case strings.Contains(lower, "sandbox lifetime has expired"):
		return "sandbox_expired"
	case strings.Contains(lower, "container is no longer running") || strings.Contains(lower, "is not running"):
		return "container_not_running"
	case (exitCode != nil && (*exitCode == 124 || *exitCode == 137)) ||
		strings.Contains(lower, "timed out") ||
		strings.Contains(lower, "deadline exceeded") ||
		strings.Contains(lower, "timeout"):
		return "timeout_or_killed"
	case (exitCode != nil && *exitCode == 127) || strings.Contains(lower, "command not found"):
		return "command_not_found"
	case (exitCode != nil && *exitCode == 126) ||
		strings.Contains(lower, "read-only file system") ||
		strings.Contains(lower, "permission denied"):
		return "permission_or_readonly_fs"
	case strings.Contains(lower, "tunnel connection failed: 403") ||
		(strings.Contains(lower, "403 forbidden") && strings.Contains(lower, "proxy")) ||
		strings.Contains(lower, "could not resolve host") ||
		strings.Contains(lower, "name or service not known") ||
		strings.Contains(lower, "temporary failure in name resolution") ||
		strings.Contains(lower, "network is unreachable") ||
		strings.Contains(lower, "connection refused"):
		return "proxy_403_or_network_blocked"
	case strings.Contains(lower, "modulenotfounderror") || strings.Contains(lower, "importerror"):
		return "python_import_or_module_error"
	case strings.Contains(lower, "traceback (most recent call last)"):
		return "python_traceback_other"
	case strings.Contains(lower, "no such file or directory"):
		return "file_or_dir_not_found"
	case strings.Contains(lower, "syntaxerror") || strings.Contains(lower, "syntax error"):
		return "syntax_error"
	default:
		return "nonzero_other"
	}
}

func extractCommandVerb(cmd string) string {
	fields := strings.Fields(cmd)
	for _, tok := range fields {
		if strings.Contains(tok, "=") && !strings.HasPrefix(tok, "-") {
			k, _, ok := strings.Cut(tok, "=")
			if ok && k != "" && safeVerbRegex.MatchString(k) {
				continue
			}
		}
		tok = strings.Trim(tok, `"'();&|`)
		base := filepath.Base(tok)
		if safeVerbRegex.MatchString(base) {
			return base
		}
		return "(other)"
	}
	return "(empty)"
}

func durationBucket(ms int64) string {
	switch {
	case ms < 1000:
		return "<1s"
	case ms < 10000:
		return "1-10s"
	case ms < 30000:
		return "10-30s"
	case ms < 60000:
		return "30-60s"
	case ms < 300000:
		return "60-300s"
	default:
		return ">=300s"
	}
}

func classifyWebFetchError(obs string) string {
	lower := strings.ToLower(obs)
	if m := httpStatusRegex.FindStringSubmatch(lower); len(m) == 2 {
		code := m[1]
		switch code {
		case "400", "401", "403", "404", "410", "429", "500", "502", "503", "504":
			return "http_" + code
		default:
			if strings.HasPrefix(code, "4") {
				return "http_other_4xx"
			}
			return "http_other_5xx"
		}
	}
	switch {
	case strings.Contains(lower, "timed out") || strings.Contains(lower, "deadline exceeded") || strings.Contains(lower, "timeout"):
		return "timeout"
	case strings.Contains(lower, "x509") || strings.Contains(lower, "certificate") || strings.Contains(lower, "tls"):
		return "tls_or_cert"
	case strings.Contains(lower, "no such host") || strings.Contains(lower, "connection refused") || strings.Contains(lower, "connection reset") || strings.Contains(lower, "eof") || strings.Contains(lower, "dial tcp"):
		return "dns_or_connect"
	case strings.Contains(lower, "ssrf") || strings.Contains(lower, "private ip") || strings.Contains(lower, "blocked ip") || strings.Contains(lower, "loopback") || strings.Contains(lower, "restricted ip"):
		return "ssrf_or_blocked_ip"
	case strings.Contains(lower, "readability") || strings.Contains(lower, "empty html") || strings.Contains(lower, "empty content") || strings.Contains(lower, "no readable content"):
		return "readability_or_empty"
	case strings.Contains(lower, "budget") || strings.Contains(lower, "limit exceeded") || strings.Contains(lower, "too large"):
		return "budget_or_limit"
	case strings.Contains(lower, "invalid url") || strings.Contains(lower, "unsupported protocol") || strings.Contains(lower, "parse \""):
		return "invalid_url"
	default:
		return "other_error"
	}
}

func classifyWebSearchError(obs string) string {
	lower := strings.ToLower(obs)
	switch {
	case strings.Contains(lower, "quota") ||
		strings.Contains(lower, "credit") ||
		strings.Contains(lower, "insufficient") ||
		strings.Contains(lower, "billing") ||
		strings.Contains(lower, "payment required") ||
		strings.Contains(lower, "plan limit") ||
		strings.Contains(lower, "usage limit") ||
		strings.Contains(lower, "paygo") ||
		strings.Contains(lower, "402") ||
		strings.Contains(lower, "432") ||
		strings.Contains(lower, "433"):
		return "quota_or_credits"
	case strings.Contains(lower, "rate limit") || strings.Contains(lower, "too many requests") || strings.Contains(lower, "429"):
		return "rate_limit_429"
	case strings.Contains(lower, "unauthorized") || strings.Contains(lower, "forbidden") || strings.Contains(lower, "invalid api key") || strings.Contains(lower, "401") || strings.Contains(lower, "403"):
		return "auth_401_403"
	case strings.Contains(lower, "timed out") || strings.Contains(lower, "deadline exceeded") || strings.Contains(lower, "timeout"):
		return "timeout"
	case (strings.Contains(lower, "after 3 retries") || strings.Contains(lower, "api request failed")) &&
		(strings.Contains(lower, "eof") || strings.Contains(lower, "connection")):
		return "network_or_retry_exhausted"
	case strings.Contains(lower, "500") || strings.Contains(lower, "502") || strings.Contains(lower, "503") || strings.Contains(lower, "504") || strings.Contains(lower, "server error"):
		return "http_5xx"
	case strings.Contains(lower, "budget"):
		return "budget_exhausted"
	case strings.Contains(lower, "cooldown"):
		return "cooldown"
	case strings.Contains(lower, "all providers failed") || strings.Contains(lower, "all search providers"):
		return "all_providers_failed"
	case strings.Contains(lower, "no results"):
		return "no_results"
	default:
		return "other_error"
	}
}

func isJSONValueNonEmpty(raw json.RawMessage) bool {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" || trimmed == `""` || trimmed == "[]" || trimmed == "{}" || trimmed == "0" || trimmed == "false" {
		return false
	}
	return true
}

func trimTopCounts(m map[string]int, maxItems int) map[string]int {
	if len(m) <= maxItems {
		return m
	}
	items := sortedCounts(m)
	out := make(map[string]int, maxItems)
	for _, it := range items[:maxItems] {
		out[it.k] = it.v
	}
	return out
}

func buildDiagnostics(
	selected []dbTrajRecord,
	compEvents []diagCompactionEvent,
	s1Events []diagSystem1Event,
	knowledgeDB knowledgeDiag,
) *diagnosticsReport {
	diag := &diagnosticsReport{
		SandboxRequest: sandboxRequestDiag{
			ErrorBuckets:   make(map[string]int),
			Drivers:        make(map[string]int),
			Networks:       make(map[string]int),
			DomainsBuckets: make(map[string]int),
			FailedByModel:  make(map[string]int),
			FailedByMonth:  make(map[string]int),
		},
		SandboxExec: sandboxExecDiag{
			ExitCodes:       make(map[string]int),
			ErrorBuckets:    make(map[string]int),
			TopFailedVerbs:  make(map[string]int),
			DurationBuckets: make(map[string]int),
			SlowCallsGe30s: sandboxExecSlowDiag{
				ExitCodes:    make(map[string]int),
				ErrorBuckets: make(map[string]int),
				ByModel:      make(map[string]int),
			},
		},
		WebFetch: webFetchDiag{
			ErrorBuckets:  make(map[string]int),
			FailedByMonth: make(map[string]int),
			FailedByModel: make(map[string]int),
		},
		WebSearch: webSearchDiag{
			ErrorBuckets:  make(map[string]int),
			ProvidersSeen: make(map[string]int),
			FailedByMonth: make(map[string]int),
			FailedByModel: make(map[string]int),
		},
		CompactionAndRecall: compactionRecallDiag{
			RecallTrajBuckets:   make(map[string]int),
			RecallArgShapes:     make(map[string]int),
			RecallFields:        make(map[string]int),
			RecallTiming:        make(map[string]int),
			RecalledStepActions: make(map[string]int),
		},
		TownhallPrivacy: townhallPrivacyDiag{
			MatchedInUserInput:  make(map[string]int),
			MatchedInBasePrompt: make(map[string]int),
			MatchedInProvenance: make(map[string]int),
			ByMonth:             make(map[string]int),
		},
		Knowledge: knowledgeDB,
	}
	if diag.Knowledge.ItemScopes == nil {
		diag.Knowledge.ItemScopes = make(map[string]int)
	}
	if diag.Knowledge.SkillVersionStatuses == nil {
		diag.Knowledge.SkillVersionStatuses = make(map[string]int)
	}
	if diag.Knowledge.MemoryVersionStatuses == nil {
		diag.Knowledge.MemoryVersionStatuses = make(map[string]int)
	}
	diag.Knowledge.ManifestSectionPresence = make(map[string]int)
	diag.Knowledge.ManifestSectionNonEmpty = make(map[string]int)

	// Index compaction events per month and per trajectory.
	type monthCompAccum struct {
		total      int
		verdicts   map[string]int
		inputBytes []int
	}
	compByMonth := make(map[string]*monthCompAccum)
	maxCompactedIterByTraj := make(map[string]int)
	hasCompactionByTraj := make(map[string]bool)

	for _, ce := range compEvents {
		month := "(unknown)"
		if len(ce.date) >= 7 {
			month = ce.date[:7]
		}
		mc, ok := compByMonth[month]
		if !ok {
			mc = &monthCompAccum{verdicts: make(map[string]int)}
			compByMonth[month] = mc
		}
		mc.total++
		mc.verdicts[labelOrUnknown(ce.rubricVerdict)]++
		if ce.inputBytes > 0 {
			mc.inputBytes = append(mc.inputBytes, ce.inputBytes)
		}
		if ce.shouldCompact && ce.trajID != "" {
			hasCompactionByTraj[ce.trajID] = true
			if ce.compactedUpTo > maxCompactedIterByTraj[ce.trajID] {
				maxCompactedIterByTraj[ce.trajID] = ce.compactedUpTo
			}
		}
	}

	months := make([]string, 0, len(compByMonth))
	for m := range compByMonth {
		months = append(months, m)
	}
	sort.Strings(months)
	for _, m := range months {
		mc := compByMonth[m]
		dist := summarizeInt64Dist(mc.inputBytes)
		diag.CompactionAndRecall.CompactionsByMonth = append(diag.CompactionAndRecall.CompactionsByMonth, compactionMonthDiag{
			Month:        m,
			Total:        mc.total,
			Verdicts:     mc.verdicts,
			InputBytesP5: dist.P50,
		})
	}

	// System-1 detailed items (up to 10, newest first).
	s1Copy := make([]diagSystem1Event, len(s1Events))
	copy(s1Copy, s1Events)
	sort.SliceStable(s1Copy, func(i, j int) bool {
		return s1Copy[i].date > s1Copy[j].date
	})
	limitS1 := len(s1Copy)
	if limitS1 > maxS1DetailItems {
		limitS1 = maxS1DetailItems
	}
	for i := 0; i < limitS1; i++ {
		ev := s1Copy[i]
		pl := ev.payload
		diag.CompactionAndRecall.System1Details = append(diag.CompactionAndRecall.System1Details, system1DetailItem{
			Date:                     ev.date,
			Task:                     labelOrUnknown(pl.Task),
			ProbeTrigger:             pl.ProbeTrigger,
			PrefixTokens:             pl.PrefixTokens,
			SuffixTokens:             pl.SuffixTokens,
			Truncated:                pl.Truncated,
			RetainedSteps:            pl.RetainedSteps,
			OmittedSteps:             pl.OmittedSteps,
			OmittedSections:          pl.OmittedSections,
			EssentialEvidencePresent: pl.EssentialEvidencePresent,
			CalibrationProfile:       pl.CalibrationProfile,
			Choice:                   pl.Choice,
			AppliedAction:            pl.AppliedAction,
		})
	}

	wfErrsPerTraj := make([]int, 0)
	recallCallsPerTraj := make(map[string]int)

	for _, rec := range selected {
		if rec.traj == nil {
			continue
		}
		t := rec.traj
		month := "(unknown)"
		if len(rec.createdDate) >= 7 {
			month = rec.createdDate[:7]
		}
		model := labelOrUnknown(t.FinalModel)
		if model == "(empty)" {
			model = labelOrUnknown(t.Model)
		}
		scopeClass := scopeClassOf(t.ScopeID)

		// Knowledge manifest & Townhall privacy diagnostics
		basePrompt, manifestJSON, _, _ := trajectory.ParseTaskStateProvenance(t.TaskState)
		if len(manifestJSON) > 0 {
			diag.Knowledge.ManifestPresent++
			var fields map[string]json.RawMessage
			if err := json.Unmarshal(manifestJSON, &fields); err != nil {
				diag.Knowledge.ManifestParseErrors++
			} else {
				for k, v := range fields {
					lk := strings.ToLower(k)
					if strings.Contains(lk, "skill") || strings.Contains(lk, "memor") || strings.Contains(lk, "section") || strings.Contains(lk, "episode") || strings.Contains(lk, "source") {
						diag.Knowledge.ManifestSectionPresence[k]++
						if isJSONValueNonEmpty(v) {
							diag.Knowledge.ManifestSectionNonEmpty[k]++
						}
					}
				}
			}
		}

		if scopeClass == "townhall" {
			diag.TownhallPrivacy.Total++
			privLevel := labelOrUnknown(t.PrivacyLevel)
			isPrivate := privLevel == "private"
			if isPrivate {
				diag.TownhallPrivacy.PrivateCount++
				diag.TownhallPrivacy.ByMonth[month+":private"]++
			} else {
				diag.TownhallPrivacy.PublicCount++
				diag.TownhallPrivacy.ByMonth[month+":public"]++
			}

			provSuffix := ""
			if len(t.TaskState) > len(basePrompt) {
				provSuffix = t.TaskState[len(basePrompt):]
			}
			inLower := strings.ToLower(t.UserInput)
			baseLower := strings.ToLower(basePrompt)
			provLower := strings.ToLower(provSuffix)
			matchedAny := false
			for _, kw := range privacyKeywords {
				if strings.Contains(inLower, kw) {
					diag.TownhallPrivacy.MatchedInUserInput[kw]++
					matchedAny = true
				}
				if strings.Contains(baseLower, kw) {
					diag.TownhallPrivacy.MatchedInBasePrompt[kw]++
					matchedAny = true
				}
				if strings.Contains(provLower, kw) {
					diag.TownhallPrivacy.MatchedInProvenance[kw]++
					matchedAny = true
				}
			}
			if isPrivate && !matchedAny {
				diag.TownhallPrivacy.PrivateNoKeyword++
			}
		}

		// Index steps in this trajectory by iteration for recall_task_history cross-ref.
		actionsByIter := make(map[int][]string)
		for _, s := range t.Steps {
			if s.Action != "recall_task_history" {
				actionsByIter[s.Iteration] = append(actionsByIter[s.Iteration], labelOrUnknown(s.Action))
			}
		}

		wfErrsInThisTraj := 0
		compactedUpTo := maxCompactedIterByTraj[rec.id]
		hasComp := hasCompactionByTraj[rec.id]

		for _, s := range t.Steps {
			action := strings.TrimSpace(s.Action)
			exitNonZero := s.ExitCode != nil && *s.ExitCode != 0
			obsErr := isObsError(s.Observation)
			failed := exitNonZero || obsErr

			switch action {
			case "sandbox_request":
				diag.SandboxRequest.Total++
				var args struct {
					Driver          string            `json:"driver"`
					Network         string            `json:"network"`
					Domains         []string          `json:"domains"`
					Mounts          []json.RawMessage `json:"mounts"`
					Image           string            `json:"image"`
					LifetimeMinutes int               `json:"lifetime_minutes"`
				}
				if err := json.Unmarshal(s.ActionArgs, &args); err == nil {
					diag.SandboxRequest.Drivers[labelOrUnknown(strings.ToLower(args.Driver))]++
					net := strings.ToLower(strings.TrimSpace(args.Network))
					if net == "" {
						net = "none(default)"
					}
					diag.SandboxRequest.Networks[net]++
					switch len(args.Domains) {
					case 0:
						diag.SandboxRequest.DomainsBuckets["0"]++
					case 1:
						diag.SandboxRequest.HasDomains++
						diag.SandboxRequest.DomainsBuckets["1"]++
					default:
						diag.SandboxRequest.HasDomains++
						diag.SandboxRequest.DomainsBuckets["2+"]++
					}
					if len(args.Mounts) > 0 {
						diag.SandboxRequest.HasMounts++
					}
					if strings.TrimSpace(args.Image) != "" {
						diag.SandboxRequest.HasImage++
					}
					if args.LifetimeMinutes > 0 {
						diag.SandboxRequest.HasLifetime++
					}
				}
				if failed {
					diag.SandboxRequest.Failed++
					if exitNonZero {
						diag.SandboxRequest.ExitCodeNonZero++
					} else {
						diag.SandboxRequest.ObsErrorOnly++
					}
					diag.SandboxRequest.ErrorBuckets[classifySandboxRequestError(s.Observation)]++
					diag.SandboxRequest.FailedByModel[model]++
					diag.SandboxRequest.FailedByMonth[month]++
				}

			case "sandbox_exec":
				diag.SandboxExec.Total++
				diag.SandboxExec.DurationBuckets[durationBucket(s.DurationMs)]++
				exitKey := "nil"
				if s.ExitCode != nil {
					exitKey = strconv.Itoa(*s.ExitCode)
				} else if obsErr {
					exitKey = "nil_obs_error"
				}
				diag.SandboxExec.ExitCodes[exitKey]++

				var execArgs struct {
					Command        string `json:"command"`
					TimeoutSeconds int    `json:"timeout_seconds"`
				}
				_ = json.Unmarshal(s.ActionArgs, &execArgs)

				var bucket string
				if failed {
					diag.SandboxExec.Failed++
					bucket = classifySandboxExecError(s.ExitCode, s.Observation)
					diag.SandboxExec.ErrorBuckets[bucket]++
					diag.SandboxExec.TopFailedVerbs[extractCommandVerb(execArgs.Command)]++
				}
				if s.DurationMs >= 30000 {
					diag.SandboxExec.SlowCallsGe30s.Count++
					diag.SandboxExec.SlowCallsGe30s.ExitCodes[exitKey]++
					diag.SandboxExec.SlowCallsGe30s.ByModel[model]++
					if execArgs.TimeoutSeconds > 0 {
						diag.SandboxExec.SlowCallsGe30s.HasTimeoutArg++
					}
					if failed {
						diag.SandboxExec.SlowCallsGe30s.ErrorBuckets[bucket]++
					}
				}

			case "web_fetch":
				diag.WebFetch.Total++
				if failed {
					diag.WebFetch.Failed++
					wfErrsInThisTraj++
					diag.WebFetch.ErrorBuckets[classifyWebFetchError(s.Observation)]++
					diag.WebFetch.FailedByMonth[month]++
					diag.WebFetch.FailedByModel[model]++
				}

			case "web_search":
				diag.WebSearch.Total++
				if failed {
					diag.WebSearch.Failed++
					diag.WebSearch.ErrorBuckets[classifyWebSearchError(s.Observation)]++
					diag.WebSearch.FailedByMonth[month]++
					diag.WebSearch.FailedByModel[model]++
					lowerObs := strings.ToLower(s.Observation)
					for _, prov := range searchProviders {
						if strings.Contains(lowerObs, prov) {
							diag.WebSearch.ProvidersSeen[prov]++
						}
					}
				}

			case "recall_task_history":
				diag.CompactionAndRecall.RecallTotalCalls++
				recallCallsPerTraj[rec.id]++
				var rArgs struct {
					Iteration   *int   `json:"iteration"`
					StepID      string `json:"step_id"`
					ToolCallID  string `json:"tool_call_id"`
					Query       string `json:"query"`
					Field       string `json:"field"`
					OffsetBytes int    `json:"offset_bytes"`
					StepOffset  int    `json:"step_offset"`
				}
				_ = json.Unmarshal(s.ActionArgs, &rArgs)
				field := strings.ToLower(strings.TrimSpace(rArgs.Field))
				if field == "" {
					field = "default"
				}
				diag.CompactionAndRecall.RecallFields[field]++

				shapeParts := make([]string, 0, 5)
				if rArgs.OffsetBytes > 0 {
					shapeParts = append(shapeParts, "offset_gt_0")
				}
				if rArgs.StepOffset > 0 {
					shapeParts = append(shapeParts, "step_offset_gt_0")
				}
				if strings.TrimSpace(rArgs.StepID) != "" {
					shapeParts = append(shapeParts, "step_id")
				}
				if strings.TrimSpace(rArgs.ToolCallID) != "" {
					shapeParts = append(shapeParts, "tool_call_id")
				}
				if rArgs.Iteration != nil {
					shapeParts = append(shapeParts, "iteration")
				}
				if strings.TrimSpace(rArgs.Query) != "" {
					shapeParts = append(shapeParts, "query")
				}
				if len(shapeParts) == 0 {
					diag.CompactionAndRecall.RecallArgShapes["empty_args"]++
				} else {
					diag.CompactionAndRecall.RecallArgShapes[strings.Join(shapeParts, "+")]++
				}

				switch {
				case !hasComp:
					diag.CompactionAndRecall.RecallTiming["no_compaction_in_traj"]++
				case s.Iteration <= compactedUpTo:
					diag.CompactionAndRecall.RecallTiming["before_or_at_compaction"]++
				default:
					diag.CompactionAndRecall.RecallTiming["after_compaction"]++
				}

				if rArgs.Iteration != nil {
					if hasComp && *rArgs.Iteration <= compactedUpTo {
						diag.CompactionAndRecall.RecalledCompactedIter++
					} else {
						diag.CompactionAndRecall.RecalledUncompactedIter++
					}
					for _, act := range actionsByIter[*rArgs.Iteration] {
						diag.CompactionAndRecall.RecalledStepActions[act]++
					}
				}
			}
		}

		if wfErrsInThisTraj > 0 {
			wfErrsPerTraj = append(wfErrsPerTraj, wfErrsInThisTraj)
		}
	}

	// WebFetch trajectory concentration
	if len(wfErrsPerTraj) > 0 {
		sort.Sort(sort.Reverse(sort.IntSlice(wfErrsPerTraj)))
		diag.WebFetch.TrajectoriesWithErr = len(wfErrsPerTraj)
		diag.WebFetch.MaxErrsInOneTraj = wfErrsPerTraj[0]
		top3 := 0
		for i := 0; i < len(wfErrsPerTraj) && i < 3; i++ {
			top3 += wfErrsPerTraj[i]
		}
		if diag.WebFetch.Failed > 0 {
			diag.WebFetch.Top3TrajShare = float64(top3) / float64(diag.WebFetch.Failed)
		}
	}

	// Recall concentration buckets
	diag.CompactionAndRecall.RecallUniqueTrajs = len(recallCallsPerTraj)
	for _, cnt := range recallCallsPerTraj {
		if cnt > diag.CompactionAndRecall.RecallMaxCallsInOneTraj {
			diag.CompactionAndRecall.RecallMaxCallsInOneTraj = cnt
		}
		switch {
		case cnt == 1:
			diag.CompactionAndRecall.RecallTrajBuckets["1"]++
		case cnt <= 5:
			diag.CompactionAndRecall.RecallTrajBuckets["2-5"]++
		default:
			diag.CompactionAndRecall.RecallTrajBuckets["6+"]++
		}
	}

	diag.SandboxExec.TopFailedVerbs = trimTopCounts(diag.SandboxExec.TopFailedVerbs, maxFailedVerbs)
	return diag
}

func renderDiagnosticsMarkdown(sb *strings.Builder, d *diagnosticsReport) {
	sb.WriteString("## Diagnostics (Redacted — Canonical Buckets Only)\n\n")

	// A. sandbox_request
	sr := d.SandboxRequest
	sb.WriteString("### A. `sandbox_request`\n\n")
	fmt.Fprintf(sb, "- **Calls:** %d total, %d failed (exit_nonzero=%d, obs_error_only=%d)\n",
		sr.Total, sr.Failed, sr.ExitCodeNonZero, sr.ObsErrorOnly)
	writeCountMap(sb, "Error buckets", sr.ErrorBuckets, false)
	writeCountMap(sb, "Drivers", sr.Drivers, false)
	writeCountMap(sb, "Networks", sr.Networks, false)
	writeCountMap(sb, "Domains count", sr.DomainsBuckets, true)
	fmt.Fprintf(sb, "- **Arg flags:** has_domains=%d, has_mounts=%d, has_image=%d, has_lifetime=%d\n",
		sr.HasDomains, sr.HasMounts, sr.HasImage, sr.HasLifetime)
	writeCountMap(sb, "Failed by model", sr.FailedByModel, false)
	writeCountMap(sb, "Failed by month", sr.FailedByMonth, true)
	sb.WriteByte('\n')

	// B. sandbox_exec
	se := d.SandboxExec
	sb.WriteString("### B. `sandbox_exec`\n\n")
	fmt.Fprintf(sb, "- **Calls:** %d total, %d failed\n", se.Total, se.Failed)
	writeCountMap(sb, "Exit codes", se.ExitCodes, false)
	writeCountMap(sb, "Error buckets", se.ErrorBuckets, false)
	writeCountMap(sb, "Top failed command verbs", se.TopFailedVerbs, false)
	writeCountMap(sb, "Duration buckets", se.DurationBuckets, true)
	fmt.Fprintf(sb, "- **Slow calls (>=30s):** %d (has_timeout_arg=%d)\n",
		se.SlowCallsGe30s.Count, se.SlowCallsGe30s.HasTimeoutArg)
	writeCountMap(sb, "Slow exit codes", se.SlowCallsGe30s.ExitCodes, false)
	writeCountMap(sb, "Slow error buckets", se.SlowCallsGe30s.ErrorBuckets, false)
	writeCountMap(sb, "Slow by model", se.SlowCallsGe30s.ByModel, false)
	sb.WriteByte('\n')

	// C. web_fetch
	wf := d.WebFetch
	sb.WriteString("### C. `web_fetch`\n\n")
	fmt.Fprintf(sb, "- **Calls:** %d total, %d failed (trajs_with_err=%d, max_in_one_traj=%d, top3_share=%.1f%%)\n",
		wf.Total, wf.Failed, wf.TrajectoriesWithErr, wf.MaxErrsInOneTraj, wf.Top3TrajShare*100)
	writeCountMap(sb, "Error buckets", wf.ErrorBuckets, false)
	writeCountMap(sb, "Failed by month", wf.FailedByMonth, true)
	writeCountMap(sb, "Failed by model", wf.FailedByModel, false)
	sb.WriteByte('\n')

	// D. web_search
	ws := d.WebSearch
	sb.WriteString("### D. `web_search`\n\n")
	fmt.Fprintf(sb, "- **Calls:** %d total, %d failed\n", ws.Total, ws.Failed)
	writeCountMap(sb, "Error buckets", ws.ErrorBuckets, false)
	writeCountMap(sb, "Provider mentions in failures", ws.ProvidersSeen, false)
	writeCountMap(sb, "Failed by month", ws.FailedByMonth, true)
	writeCountMap(sb, "Failed by model", ws.FailedByModel, false)
	sb.WriteByte('\n')

	// E. Compaction & recall_task_history
	cr := d.CompactionAndRecall
	sb.WriteString("### E. Compaction & `recall_task_history`\n\n")
	if len(cr.CompactionsByMonth) > 0 {
		sb.WriteString("| Month | Probes | Input p50 (B) | Verdicts |\n")
		sb.WriteString("| :--- | ---: | ---: | :--- |\n")
		for _, m := range cr.CompactionsByMonth {
			items := sortedCounts(m.Verdicts)
			parts := make([]string, len(items))
			for i, it := range items {
				parts[i] = fmt.Sprintf("%s:%d", it.k, it.v)
			}
			fmt.Fprintf(sb, "| %s | %d | %.0f | %s |\n", m.Month, m.Total, m.InputBytesP5, strings.Join(parts, ", "))
		}
		sb.WriteByte('\n')
	}
	fmt.Fprintf(sb, "- **`recall_task_history` calls:** %d across %d trajectories (max_in_one_traj=%d)\n",
		cr.RecallTotalCalls, cr.RecallUniqueTrajs, cr.RecallMaxCallsInOneTraj)
	writeCountMap(sb, "Calls per trajectory buckets", cr.RecallTrajBuckets, true)
	writeCountMap(sb, "Arg shapes", cr.RecallArgShapes, false)
	writeCountMap(sb, "Fields", cr.RecallFields, false)
	writeCountMap(sb, "Timing vs compaction", cr.RecallTiming, false)
	fmt.Fprintf(sb, "- **Iteration target vs compaction:** compacted_iter=%d, uncompacted_iter=%d\n",
		cr.RecalledCompactedIter, cr.RecalledUncompactedIter)
	writeCountMap(sb, "Recalled step actions (by iteration)", cr.RecalledStepActions, false)
	if len(cr.System1Details) > 0 {
		sb.WriteString("\n| Date | Task | Trigger | Prefix Tok | Suffix Tok | Trunc | Retained | Omitted | Omitted Sections | Essential | Profile | Choice | Action |\n")
		sb.WriteString("| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | :--- | :---: | :--- | :--- | :--- |\n")
		for _, item := range cr.System1Details {
			fmt.Fprintf(sb, "| %s | `%s` | `%s` | %d | %d | %t | %d | %d | %s | %t | `%s` | `%s` | `%s` |\n",
				item.Date, item.Task, item.ProbeTrigger, item.PrefixTokens, item.SuffixTokens, item.Truncated,
				item.RetainedSteps, item.OmittedSteps, strings.Join(item.OmittedSections, ","),
				item.EssentialEvidencePresent, item.CalibrationProfile, item.Choice, item.AppliedAction)
		}
	}
	sb.WriteByte('\n')

	// F. Townhall privacy
	tp := d.TownhallPrivacy
	sb.WriteString("### F. Townhall Privacy Classification\n\n")
	fmt.Fprintf(sb, "- **Townhall trajectories:** %d total (private=%d, public=%d, private_no_keyword_match=%d)\n",
		tp.Total, tp.PrivateCount, tp.PublicCount, tp.PrivateNoKeyword)
	writeCountMap(sb, "Keywords in user_input", tp.MatchedInUserInput, false)
	writeCountMap(sb, "Keywords in base_prompt", tp.MatchedInBasePrompt, false)
	writeCountMap(sb, "Keywords in provenance", tp.MatchedInProvenance, false)
	writeCountMap(sb, "By month", tp.ByMonth, true)
	sb.WriteByte('\n')

	// G. Knowledge & manifest
	kd := d.Knowledge
	sb.WriteString("### G. Knowledge & Context Manifest\n\n")
	fmt.Fprintf(sb, "- **Items with active_version_id:** %d\n", kd.ItemsWithActiveVersion)
	writeCountMap(sb, "Knowledge items (kind:status:scope)", kd.ItemScopes, false)
	writeCountMap(sb, "Skill versions (status:index_status)", kd.SkillVersionStatuses, false)
	writeCountMap(sb, "Memory versions (status:index_status)", kd.MemoryVersionStatuses, false)
	fmt.Fprintf(sb, "- **Trajectories with context_manifest:** %d (parse_errors=%d)\n", kd.ManifestPresent, kd.ManifestParseErrors)
	writeCountMap(sb, "Manifest section presence", kd.ManifestSectionPresence, false)
	writeCountMap(sb, "Manifest section non-empty", kd.ManifestSectionNonEmpty, false)
	sb.WriteByte('\n')
}
