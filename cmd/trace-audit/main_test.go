package main

import (
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"encoding/xml"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	bobconfig "bob/internal/config"
	"bob/internal/objectstore"
	"bob/internal/store"
	"bob/internal/trajectory"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func TestParseSecretFile_Formats(t *testing.T) {
	dir := t.TempDir()

	t.Run("dotenv", func(t *testing.T) {
		p := filepath.Join(dir, "dotenv.env")
		content := `
# comment line
S3_ENDPOINT="https://example.r2.cloudflarestorage.com"
export S3_BUCKET='bob-test'
S3_ACCESS_KEY=ak_dummy
S3_SECRET_KEY=sk_dummy=with=eq
S3_PATH_STYLE=false
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0o600))
		kv, err := parseSecretFile(p)
		require.NoError(t, err)
		assert.Equal(t, "https://example.r2.cloudflarestorage.com", kv["S3_ENDPOINT"])
		assert.Equal(t, "bob-test", kv["S3_BUCKET"])
		assert.Equal(t, "ak_dummy", kv["S3_ACCESS_KEY"])
		assert.Equal(t, "sk_dummy=with=eq", kv["S3_SECRET_KEY"])
		assert.Equal(t, "false", kv["S3_PATH_STYLE"])
	})

	t.Run("flat_yaml", func(t *testing.T) {
		p := filepath.Join(dir, "flat.yaml")
		content := `
S3_ENDPOINT: https://flat.example
S3_BUCKET: flat-bucket
S3_ACCESS_KEY: flat_ak
S3_SECRET_KEY: flat_sk
S3_PATH_STYLE: true
`
		require.NoError(t, os.WriteFile(p, []byte(content), 0o600))
		kv, err := parseSecretFile(p)
		require.NoError(t, err)
		assert.Equal(t, "https://flat.example", kv["S3_ENDPOINT"])
		assert.Equal(t, "flat-bucket", kv["S3_BUCKET"])
		assert.Equal(t, "true", kv["S3_PATH_STYLE"])
	})

	t.Run("k8s_secret_yaml", func(t *testing.T) {
		p := filepath.Join(dir, "k8s.yaml")
		encBucket := base64.StdEncoding.EncodeToString([]byte("k8s-bucket"))
		encAK := base64.StdEncoding.EncodeToString([]byte("k8s_ak=="))
		content := "apiVersion: v1\n" +
			"kind: Secret\n" +
			"data:\n" +
			"  S3_BUCKET: " + encBucket + "\n" +
			"  S3_ACCESS_KEY: " + encAK + "\n" +
			"stringData:\n" +
			"  S3_ENDPOINT: https://k8s.example\n" +
			"  S3_SECRET_KEY: k8s_sk\n"
		require.NoError(t, os.WriteFile(p, []byte(content), 0o600))
		kv, err := parseSecretFile(p)
		require.NoError(t, err)
		assert.Equal(t, "k8s-bucket", kv["S3_BUCKET"])
		assert.Equal(t, "k8s_ak==", kv["S3_ACCESS_KEY"])
		assert.Equal(t, "https://k8s.example", kv["S3_ENDPOINT"])
		assert.Equal(t, "k8s_sk", kv["S3_SECRET_KEY"])
	})

	t.Run("parse_secret_bytes_dotenv", func(t *testing.T) {
		kv, err := parseSecretBytes([]byte("S3_BUCKET=stdin-bucket\nBACKUP_ENCRYPTION_KEY=abc==\n"))
		require.NoError(t, err)
		assert.Equal(t, "stdin-bucket", kv["S3_BUCKET"])
		assert.Equal(t, "abc==", kv["BACKUP_ENCRYPTION_KEY"])
	})

	t.Run("stdin_flag_default_label", func(t *testing.T) {
		cfg, err := parseFlags([]string{"--env-file", "-"})
		require.NoError(t, err)
		assert.Equal(t, "stdin", cfg.label)
	})

	t.Run("missing_vars_error_does_not_leak_secrets", func(t *testing.T) {
		_, err := resolveS3Settings(map[string]string{
			"S3_ACCESS_KEY": "TOP_SECRET_VALUE_SHOULD_NOT_APPEAR",
		}, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "S3_ENDPOINT")
		assert.Contains(t, err.Error(), "TRAJECTORY_S3_BUCKET/S3_BUCKET")
		assert.Contains(t, err.Error(), "S3_SECRET_KEY")
		assert.NotContains(t, err.Error(), "TOP_SECRET_VALUE_SHOULD_NOT_APPEAR")
	})

	t.Run("r2_and_aws_fallbacks", func(t *testing.T) {
		s, err := resolveS3Settings(map[string]string{
			"R2_ENDPOINT":          "https://r2.example",
			"R2_BUCKET":            "r2-bucket",
			"R2_ACCESS_KEY_ID":     "ak",
			"R2_SECRET_ACCESS_KEY": "sk",
			"AWS_REGION":           "auto",
			"TRAJECTORY_S3_PREFIX": "/custom-prefix",
		}, "")
		require.NoError(t, err)
		assert.Equal(t, "https://r2.example", s.Endpoint)
		assert.Equal(t, "r2-bucket", s.Bucket)
		assert.Equal(t, "auto", s.Region)
		assert.Equal(t, "custom-prefix/", s.Prefix)
		assert.True(t, s.PathStyle)
	})
}

func TestSelectTrajectoryKeys_DedupAndFilter(t *testing.T) {
	objs := []objectstore.Object{
		{Key: "trajectories/2026/12/01/traj-a/r1.json", Size: 100},
		{Key: "trajectories/2026/12/01/traj-a/r2.json", Size: 120},
		{Key: "trajectories/2026/12/05/traj-b/r1.json", Size: 200},
		{Key: "trajectories/2026/12/10/traj-c/r1.json", Size: 300},
		{Key: "trajectories/not-a-trajectory.txt", Size: 50},
		{Key: "trajectories/2026/12/10/bad/../id/r1.json", Size: 10},
	}

	selected, inv := selectTrajectoryKeys(objs, "trajectories/", "2026-12-01", "2026-12-09", 0)
	assert.Equal(t, 4, inv.RawMatchedObjects)
	assert.Equal(t, 2, inv.NonMatchingObjects)
	assert.Equal(t, 3, inv.UniqueTrajectories)
	assert.Equal(t, 1, inv.MultiRevisionCount)
	assert.Equal(t, 2, inv.MaxRevision)
	assert.Equal(t, int64(720), inv.TotalBucketBytes)
	assert.Equal(t, 2, inv.SelectedForAudit)
	require.Len(t, selected, 2)
	assert.Equal(t, "traj-b", selected[0].TrajectoryID)
	assert.Equal(t, "traj-a", selected[1].TrajectoryID)
	assert.Equal(t, 2, selected[1].Revision)

	// Cap test
	capped, _ := selectTrajectoryKeys(objs, "trajectories/", "", "", 1)
	require.Len(t, capped, 1)
	assert.Equal(t, "traj-c", capped[0].TrajectoryID)
}

func TestClassifyAndDecodePayload(t *testing.T) {
	fmtBobb, tr, errSum := classifyAndDecodePayload([]byte("BOBB\x02\x00rest"))
	assert.Equal(t, formatEncryptedBOBB, fmtBobb)
	assert.Nil(t, tr)
	assert.Empty(t, errSum)

	fmtGzip, _, _ := classifyAndDecodePayload([]byte{0x1f, 0x8b, 0x08, 0x00})
	assert.Equal(t, formatCompressed, fmtGzip)

	fmtZstd, _, _ := classifyAndDecodePayload([]byte{0x28, 0xb5, 0x2f, 0xfd, 0x00})
	assert.Equal(t, formatCompressed, fmtZstd)

	fmtErr, _, errSum := classifyAndDecodePayload([]byte("{not json"))
	assert.Equal(t, formatParseError, fmtErr)
	assert.Equal(t, "invalid_json", errSum)

	raw, err := json.Marshal(trajectory.Trajectory{ID: "t1", Model: "m1"})
	require.NoError(t, err)
	fmtOK, tr, errSum := classifyAndDecodePayload(raw)
	assert.Equal(t, formatPlaintextJSON, fmtOK)
	require.NotNil(t, tr)
	assert.Equal(t, "t1", tr.ID)
	assert.Empty(t, errSum)
}

func TestAggregateAndRender_PrivacyAndMetrics(t *testing.T) {
	exitFail := 2
	exitOK := 0
	privateSecretText := "ULTRA_SENSITIVE_USER_PROMPT_123"
	privateOutputText := "PRIVATE_ASSISTANT_REPLY_456"
	privateObsText := "PRIVATE_TOOL_OBSERVATION_789"
	privateNoteText := "PRIVATE_FEEDBACK_NOTE_000"

	t1 := &trajectory.Trajectory{
		ID:                "traj-pub",
		FrontendID:        "besedka",
		ScopeID:           "townhall",
		ExecutionKind:     "interactive",
		PrivacyLevel:      "public",
		ExportApproved:    true,
		Model:             "qwen4",
		FinalModel:        "gemini-flash",
		InitialTier:       "tier1",
		FinalTier:         "tier2",
		FinalAdapterID:    "adapter-v1",
		EscalationCount:   1,
		EscalationReason:  "stall",
		EscalationBlocked: true,
		RoutingHistory: []trajectory.ModelRoutePayload{
			{LatencyMS: 100},
			{LatencyMS: 300, ErrorClass: "timeout"},
		},
		CreatedAt:   time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC),
		UserInput:   privateSecretText,
		FinalOutput: privateOutputText,
		TaskState:   "base prompt\n\n[Provenance Manifest]\nactive_skills: skill_foo@1\nactive_memories: mem_bar@2\n[/Provenance Manifest]",
		Reward:      -0.5,
		Breakdown: trajectory.EvalBreakdown{
			TotalToolCalls:    2,
			FailedToolCalls:   1,
			TerminationReason: "fsm_failed",
			HasUserFeedback:   true,
			UserFeedback:      -1.0,
			FeedbackNote:      privateNoteText,
		},
		Steps: []trajectory.Step{
			{Action: "execute", Attempt: 1, Thought: "thinking", Observation: privateObsText, ExitCode: &exitFail, DurationMs: 50},
			{Action: "load_skill", Attempt: 2, Observation: privateObsText, ExitCode: &exitOK, DurationMs: 150},
		},
	}

	t2 := &trajectory.Trajectory{
		ID:             "run_dm_111_222_999",
		FrontendID:     "besedka",
		ScopeID:        "dm_12345_67890",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "private",
		ExportApproved: true,
		Model:          "qwen4",
		CreatedAt:      time.Date(2026, 12, 21, 10, 0, 0, 0, time.UTC),
		UserInput:      privateSecretText,
		FinalOutput:    privateOutputText,
		ActiveSkills:   []string{"skill_private_only@1"},
		Reward:         1.0,
		Breakdown: trajectory.EvalBreakdown{
			TerminationReason: "completed",
		},
	}

	results := []fetchResult{
		{key: parsedKey{Date: "2026-12-20", TrajectoryID: "traj-pub", Revision: 2}, format: formatPlaintextJSON, bytesRead: 500, traj: t1},
		{key: parsedKey{Date: "2026-12-21", TrajectoryID: "traj-dm", Revision: 1}, format: formatPlaintextJSON, bytesRead: 300, traj: t2},
	}
	inv := inventoryReport{
		RawMatchedObjects:  3,
		UniqueTrajectories: 2,
		SelectedForAudit:   2,
		MultiRevisionCount: 1,
		MaxRevision:        2,
		TotalBucketBytes:   1000,
		PayloadFormats:     make(map[string]int),
		MonthlyCounts:      make(map[string]int),
		RecentDailyCounts:  make(map[string]int),
		KeyDateMin:         "2026-12-20",
		KeyDateMax:         "2026-12-21",
	}

	r := aggregateReport("unit", "trajectories/", nil, inv, results)
	assert.Equal(t, 1, r.ScopeClasses["townhall"])
	assert.Equal(t, 1, r.ScopeClasses["dm"])
	assert.Equal(t, 1, r.Routing.TrajectoriesWithEsc)
	assert.Equal(t, 1, r.Routing.EscalationBlockedCount)
	assert.Equal(t, 1, r.Routing.ErrorClasses["timeout"])
	assert.Equal(t, 200.0, r.Routing.LatencyP50Ms)
	assert.Equal(t, 1, r.Feedback.Negative)
	assert.Equal(t, 1, r.Feedback.WithNote)
	assert.Equal(t, 1, r.ConsolidationTiers["tier_1"])
	assert.Equal(t, 1, r.ConsolidationTiers["tier_5"])
	assert.Equal(t, 2, r.TotalSteps)
	assert.Equal(t, 1, r.ThoughtSteps)
	assert.Equal(t, 1, r.RetrySteps)
	assert.Equal(t, 1, r.AttentionTools["load_skill"])
	assert.Equal(t, 1, r.Knowledge.WithProvenanceBlock)
	assert.Equal(t, 1, r.Knowledge.TopPublicSkillIDs["skill_foo@1"])
	assert.Zero(t, r.Knowledge.TopPublicSkillIDs["skill_private_only@1"])

	md := renderMarkdown(r)
	jsonBytes, err := json.Marshal(r)
	require.NoError(t, err)
	for _, out := range []string{md, string(jsonBytes)} {
		assert.NotContains(t, out, privateSecretText)
		assert.NotContains(t, out, privateOutputText)
		assert.NotContains(t, out, privateObsText)
		assert.NotContains(t, out, privateNoteText)
		assert.NotContains(t, out, "dm_12345_67890")
		assert.NotContains(t, out, "111_222")
		assert.NotContains(t, out, "skill_private_only@1")
	}
	assert.True(t, strings.HasPrefix(redactTrajectoryID("run_dm_111_222_999", "dm"), "dm_"))
	assert.Len(t, redactTrajectoryID("run_dm_111_222_999", "dm"), 15)
	assert.Equal(t, "townhall-1", redactTrajectoryID("townhall-1", "townhall"))
}

func TestRunAudit_EndToEndMockS3(t *testing.T) {
	exitOK := 0
	traj := trajectory.Trajectory{
		ID:             "e2e-1",
		FrontendID:     "besedka",
		ScopeID:        "townhall",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Model:          "qwen4",
		CreatedAt:      time.Date(2026, 12, 25, 12, 0, 0, 0, time.UTC),
		UserInput:      "MUST_NOT_APPEAR_IN_AUDIT",
		Reward:         1.0,
		Breakdown:      trajectory.EvalBreakdown{TerminationReason: "completed"},
		Steps:          []trajectory.Step{{Action: "execute", ExitCode: &exitOK, DurationMs: 42}},
	}
	trajBytes, err := json.Marshal(traj)
	require.NoError(t, err)

	type listContent struct {
		Key          string `xml:"Key"`
		Size         int64  `xml:"Size"`
		LastModified string `xml:"LastModified"`
		ETag         string `xml:"ETag"`
	}
	type listResp struct {
		XMLName     xml.Name      `xml:"ListBucketResult"`
		IsTruncated bool          `xml:"IsTruncated"`
		Contents    []listContent `xml:"Contents"`
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Query().Get("list-type") == "2" {
			resp := listResp{
				Contents: []listContent{
					{Key: "trajectories/2026/12/25/e2e-1/r1.json", Size: int64(len(trajBytes)), LastModified: "2026-12-25T12:00:00Z", ETag: `"1"`},
					{Key: "trajectories/2026/12/25/e2e-1/r2.json", Size: int64(len(trajBytes)), LastModified: "2026-12-25T12:05:00Z", ETag: `"2"`},
					{Key: "bob_agent/opaque/object", Size: 2048, LastModified: "2026-12-25T12:00:00Z", ETag: `"3"`},
				},
			}
			w.Header().Set("Content-Type", "application/xml")
			require.NoError(t, xml.NewEncoder(w).Encode(resp))
			return
		}
		if r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/trajectories/2026/12/25/e2e-1/r2.json") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(trajBytes)
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	envPath := filepath.Join(t.TempDir(), "test.env")
	envContent := "S3_ENDPOINT=" + srv.URL + "\n" +
		"S3_BUCKET=mock-bucket\n" +
		"S3_ACCESS_KEY=mock_ak\n" +
		"S3_SECRET_KEY=mock_sk\n" +
		"S3_PATH_STYLE=true\n"
	require.NoError(t, os.WriteFile(envPath, []byte(envContent), 0o600))

	cfg, err := parseFlags([]string{"--env-file", envPath, "--label", "mock", "--list-prefixes"})
	require.NoError(t, err)

	report, err := runAudit(context.Background(), cfg)
	require.NoError(t, err)
	assert.Equal(t, 2, report.Inventory.RawMatchedObjects)
	assert.Equal(t, 1, report.Inventory.UniqueTrajectories)
	assert.Equal(t, 1, report.Inventory.MultiRevisionCount)
	assert.Equal(t, 1, report.Inventory.PayloadFormats[string(formatPlaintextJSON)])
	assert.Equal(t, 1, report.TotalSteps)
	assert.Len(t, report.BucketPrefixes, 2)
	assert.NotContains(t, renderMarkdown(report), "MUST_NOT_APPEAR_IN_AUDIT")
}

func TestParseFlags_SQLiteConflicts(t *testing.T) {
	_, err := parseFlags([]string{"--sqlite-dir", "/tmp/x", "--from-backup"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "mutually exclusive")

	_, err = parseFlags([]string{"--sqlite-dir", "/tmp/x", "--list-prefixes"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "--list-prefixes")

	_, err = parseFlags([]string{"--from-backup", "--list-prefixes"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "--list-prefixes")
}

func TestResolveBackupConfig_NoSecretLeak(t *testing.T) {
	_, _, err := resolveBackupConfig(map[string]string{
		"S3_ACCESS_KEY":         "SUPER_SECRET_AK",
		"BACKUP_ENCRYPTION_KEY": "SUPER_SECRET_KEY",
		"SECRET":                "SUPER_SECRET_V1",
	}, t.TempDir())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "S3_ENDPOINT")
	assert.Contains(t, err.Error(), "S3_BUCKET")
	assert.Contains(t, err.Error(), "S3_SECRET_KEY")
	assert.NotContains(t, err.Error(), "SUPER_SECRET_AK")
	assert.NotContains(t, err.Error(), "SUPER_SECRET_KEY")
	assert.NotContains(t, err.Error(), "SUPER_SECRET_V1")

	cfg, client, err := resolveBackupConfig(map[string]string{
		"R2_ENDPOINT":           "https://r2.example",
		"R2_BUCKET":             "my-bucket",
		"R2_ACCESS_KEY_ID":      "ak",
		"R2_SECRET_ACCESS_KEY":  "sk",
		"S3_BACKUP_PREFIX":      "/custom_backup",
		"BACKUP_ENCRYPTION_KEY": "dummymaterial",
		"SECRET":                "legacy-secret",
	}, t.TempDir())
	require.NoError(t, err)
	require.NotNil(t, client)
	assert.Equal(t, "custom_backup/", cfg.S3BackupPrefix)
	assert.Equal(t, "dummymaterial", cfg.BackupEncryptionKey)
	assert.Equal(t, "legacy-secret", cfg.Secret)
}

func TestAuditSQLiteDir_FullAndLegacyAndPrivacy(t *testing.T) {
	dir := t.TempDir()
	// Non-SQLite file with .db suffix must be skipped cleanly.
	require.NoError(t, os.WriteFile(filepath.Join(dir, "bogus.db"), []byte("not sqlite"), 0o600))

	privatePrompt := "SECRET_SQLITE_USER_PROMPT"
	privateReply := "SECRET_SQLITE_ASSISTANT_REPLY"
	privateObs := "SECRET_SQLITE_OBS"
	privateNote := "SECRET_SQLITE_FEEDBACK_NOTE"
	privateS1Err := "SECRET_S1_ECHO_PROMPT"

	// 1. townhall.db (modern schema with consolidation_status + events + feedback + fsm + knowledge + sleep)
	thPath := filepath.Join(dir, "townhall.db")
	thDB, err := sql.Open("sqlite", thPath)
	require.NoError(t, err)
	require.NoError(t, trajectory.EnsureSchema(context.Background(), thDB))
	_, err = thDB.Exec(`
		CREATE TABLE fsm_runs (id TEXT PRIMARY KEY, status TEXT, fsm_type TEXT, active_tier TEXT, privacy_sensitivity TEXT, iteration INTEGER);
		CREATE TABLE fsm_steps (id TEXT PRIMARY KEY, tool_name TEXT, status TEXT);
		CREATE TABLE fsm_compactions (id TEXT PRIMARY KEY, rubric_verdict TEXT);
		CREATE TABLE knowledge_items (id TEXT PRIMARY KEY, kind TEXT, status TEXT);
		CREATE TABLE sleep_runs (id TEXT PRIMARY KEY, status TEXT, trigger TEXT);
	`)
	require.NoError(t, err)

	exitOK := 0
	exitFail := 1
	thTraj := trajectory.Trajectory{
		ID:             "th-1",
		FrontendID:     "besedka",
		ScopeID:        "townhall",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "public",
		ExportApproved: true,
		Model:          "qwen4",
		CreatedAt:      time.Date(2026, 12, 28, 8, 0, 0, 0, time.UTC),
		UserInput:      privatePrompt,
		FinalOutput:    privateReply,
		Reward:         0.2,
		Breakdown: trajectory.EvalBreakdown{
			TotalToolCalls:    2,
			FailedToolCalls:   1,
			TerminationReason: "completed",
			HasUserFeedback:   true,
			UserFeedback:      -1.0,
			FeedbackNote:      privateNote,
		},
		Steps: []trajectory.Step{
			{Action: "execute", ExitCode: &exitFail, DurationMs: 20, Observation: privateObs},
			{Action: "recall_task_history", ExitCode: &exitOK, DurationMs: 10, Observation: privateObs},
		},
	}
	thPayload, err := json.Marshal(thTraj)
	require.NoError(t, err)
	_, err = thDB.Exec(
		`INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, execution_kind, privacy_level, export_approved, generation, payload, r_eval, status, revision, exported_revision, created_at, completed_at, eligible_at, consolidation_status) VALUES (?, ?, 'besedka', 'townhall', 'townhall', 'u1', 'interactive', 'public', 1, 1, ?, 0.2, 'staged', 1, 0, '2026-12-28T08:00:00Z', '2026-12-28T08:01:00Z', '2026-12-28T08:15:00Z', 'pending')`,
		"th-1", "run-1", thPayload,
	)
	require.NoError(t, err)

	pt, ct, tt := 1000, 200, 1200
	llmPL, err := json.Marshal(trajectory.LLMResponsePayload{
		Content:          privateReply,
		ReasoningContent: "some reasoning trace",
		Tier:             "tier1",
		Model:            "qwen4",
		AdapterID:        "adapt-1",
		PromptTokens:     &pt,
		CompletionTokens: &ct,
		TotalTokens:      &tt,
	})
	require.NoError(t, err)
	compPL, err := json.Marshal(trajectory.CompactionEventPayload{
		ShouldCompact:       true,
		RubricVerdict:       "probed_compact",
		DecisionSource:      "system1",
		InputBytes:          10000,
		OutputBytes:         2500,
		SystemOneLatencyMs:  35,
		SummarizerLatencyMs: 900,
	})
	require.NoError(t, err)
	s1PL, err := json.Marshal(trajectory.SystemOneDecisionPayload{
		Task:               "loop_guard",
		Choice:             "continue",
		AppliedAction:      "allow",
		HeuristicAction:    "allow",
		CalibrationProfile: "cal_v3",
		CalibrationApplied: true,
		PrefixTokens:       4096,
		Truncated:          true,
		ShadowMode:         true,
		LatencyMs:          45,
		Error:              privateS1Err,
	})
	require.NoError(t, err)
	routePL, err := json.Marshal(trajectory.ModelRoutePayload{
		DispatchSeq:  1,
		Phase:        "loop",
		FromTier:     "tier1",
		SelectedTier: "tier2",
		Outcome:      "ok",
		Reason:       "stall",
		LatencyMS:    120,
	})
	require.NoError(t, err)

	for i, ev := range []struct {
		evType  string
		payload []byte
	}{
		{trajectory.EventTypeLLMResponse, llmPL},
		{trajectory.EventTypeCompaction, compPL},
		{trajectory.EventTypeSystemOneChoice, s1PL},
		{trajectory.EventTypeModelRoute, routePL},
	} {
		_, err = thDB.Exec(
			`INSERT INTO agent_trajectory_events (id, trajectory_id, run_id, generation, iteration, phase, step_id, attempt, event_type, payload, created_at) VALUES (?, 'th-1', 'run-1', 1, ?, 'loop', ?, 1, ?, ?, '2026-12-28T08:00:10Z')`,
			"ev-"+string(rune('a'+i)), i+1, "step-"+string(rune('a'+i)), ev.evType, ev.payload,
		)
		require.NoError(t, err)
	}
	_, err = thDB.Exec(
		`INSERT INTO agent_trajectory_feedback (id, message_id, trajectory_id, frontend_id, session_id, scope_id, actor_id, rating, note, created_at) VALUES ('fb-1', 'msg-1', 'th-1', 'besedka', 'townhall', 'townhall', 'u1', -1.0, ?, '2026-12-28T08:02:00Z')`,
		privateNote,
	)
	require.NoError(t, err)
	_, err = thDB.Exec(`INSERT INTO fsm_runs VALUES ('r1', 'COMPLETED', 'tool_loop', 'tier1', 'public', 4)`)
	require.NoError(t, err)
	_, err = thDB.Exec(`INSERT INTO fsm_steps VALUES ('s1', 'execute', 'FAILED')`)
	require.NoError(t, err)
	_, err = thDB.Exec(`INSERT INTO fsm_compactions VALUES ('c1', 'probed_compact')`)
	require.NoError(t, err)
	_, err = thDB.Exec(`INSERT INTO knowledge_items VALUES ('k1', 'skill', 'active'), ('k2', 'skill', 'proposed')`)
	require.NoError(t, err)
	_, err = thDB.Exec(`INSERT INTO sleep_runs VALUES ('sl1', 'completed', 'cron')`)
	require.NoError(t, err)
	require.NoError(t, thDB.Close())

	// 2. dm_111_222.db (legacy schema without consolidation_status)
	dmPath := filepath.Join(dir, "dm_111_222.db")
	dmDB, err := sql.Open("sqlite", dmPath)
	require.NoError(t, err)
	_, err = dmDB.Exec(`
		CREATE TABLE agent_trajectories (
			id TEXT PRIMARY KEY, run_id TEXT, frontend_id TEXT, session_id TEXT, scope_id TEXT,
			actor_id TEXT, execution_kind TEXT, privacy_level TEXT, export_approved INTEGER,
			generation INTEGER, payload BLOB, r_eval REAL, status TEXT, revision INTEGER,
			exported_revision INTEGER, created_at DATETIME, completed_at DATETIME, eligible_at DATETIME
		);
	`)
	require.NoError(t, err)
	dmTraj := trajectory.Trajectory{
		ID:             "dm-1",
		FrontendID:     "besedka",
		ScopeID:        "dm_111_222",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "private",
		ExportApproved: false,
		Model:          "qwen4",
		CreatedAt:      time.Date(2026, 12, 29, 9, 0, 0, 0, time.UTC),
		UserInput:      privatePrompt,
		Reward:         1.0,
		Breakdown:      trajectory.EvalBreakdown{TerminationReason: "completed"},
	}
	dmPayload, err := json.Marshal(dmTraj)
	require.NoError(t, err)
	_, err = dmDB.Exec(
		`INSERT INTO agent_trajectories VALUES ('dm-1', 'run-2', 'besedka', 'dm_111_222', 'dm_111_222', 'u2', 'interactive', 'private', 0, 1, ?, 1.0, 'exported', 2, 2, '2026-12-29T09:00:00Z', '2026-12-29T09:01:00Z', '2026-12-29T09:15:00Z')`,
		dmPayload,
	)
	require.NoError(t, err)
	require.NoError(t, dmDB.Close())

	// 3. bob.db (empty DB to verify class breakdown)
	bobPath := filepath.Join(dir, "bob.db")
	bobDB, err := sql.Open("sqlite", bobPath)
	require.NoError(t, err)
	_, err = bobDB.Exec(`CREATE TABLE dummy (id INTEGER PRIMARY KEY)`)
	require.NoError(t, err)
	require.NoError(t, bobDB.Close())

	cfg, err := parseFlags([]string{"--sqlite-dir", dir, "--label", "sqlite-test"})
	require.NoError(t, err)

	report, err := auditSQLiteDir(context.Background(), cfg, dir, &backupMeta{
		Format:       "bobb_v2",
		Prefix:       "bob_agent/",
		GenerationID: "gen-1",
		Revision:     3,
		DatabaseCnt:  3,
	})
	require.NoError(t, err)
	require.NotNil(t, report.SQLite)
	assert.Equal(t, 3, report.SQLite.TotalDBs)
	assert.Equal(t, 1, report.SQLite.SkippedFiles)
	assert.Equal(t, 2, report.SQLite.Pipeline.RowCount)
	assert.Equal(t, 1, report.SQLite.Pipeline.ExportedRows)
	assert.Equal(t, 1, report.SQLite.Pipeline.UnexportedRows)
	assert.Equal(t, 1, report.SQLite.Pipeline.ApprovedUnexported)
	assert.Equal(t, 1, report.SQLite.Pipeline.LegacySchemaDBs)
	assert.Equal(t, 1, report.SQLite.Pipeline.ConsolidationCounts["pending"])
	assert.Equal(t, 1, report.SQLite.FeedbackTable.Negative)
	assert.Equal(t, 1, report.SQLite.FeedbackTable.WithNote)

	assert.Equal(t, 1, report.SQLite.Events.LLMResponses.TotalCalls)
	assert.Equal(t, int64(1000), report.SQLite.Events.LLMResponses.PromptTokens.Sum)
	assert.Equal(t, int64(200), report.SQLite.Events.LLMResponses.CompletionTokens.Sum)
	assert.Equal(t, 1, report.SQLite.Events.LLMResponses.WithReasoning)
	assert.Equal(t, 1, report.SQLite.Events.LLMResponses.ByAdapterID["adapt-1"])

	assert.Equal(t, 1, report.SQLite.Events.Compactions.ShouldCompactTrue)
	assert.InDelta(t, 0.25, report.SQLite.Events.Compactions.AvgCompressionRatio, 0.001)
	assert.Equal(t, 1, report.SQLite.Events.Compactions.CompactedTrajectories)
	assert.Equal(t, 1, report.SQLite.Events.Compactions.PostCompactionRecallCnt)

	require.Len(t, report.SQLite.Events.System1ByTask, 1)
	assert.Equal(t, "loop_guard", report.SQLite.Events.System1ByTask[0].Task)
	assert.Equal(t, 1, report.SQLite.Events.System1ByTask[0].Truncated)
	assert.Equal(t, 1, report.SQLite.Events.System1ByTask[0].ErrorCount)
	assert.Equal(t, 1, report.SQLite.Events.System1ByTask[0].ShadowMode)

	assert.Equal(t, 1, report.SQLite.Events.ModelRoutes.TotalEvents)
	assert.Equal(t, 1, report.SQLite.FSM.RunsTotal)
	assert.Equal(t, 1, report.SQLite.FSM.StepsTotal)
	assert.Equal(t, 1, report.SQLite.FSM.CompactionsTotal)
	assert.Equal(t, 1, report.SQLite.KnowledgeItems["skill:active"])
	assert.Equal(t, 1, report.SQLite.KnowledgeItems["skill:proposed"])
	assert.Equal(t, 1, report.SQLite.SleepRuns["completed"])
	assert.Equal(t, 1, report.SQLite.SleepTriggers["cron"])

	md := renderMarkdown(report)
	jsonBytes, err := json.Marshal(report)
	require.NoError(t, err)
	for _, out := range []string{md, string(jsonBytes)} {
		assert.NotContains(t, out, "dm_111_222")
		assert.NotContains(t, out, privatePrompt)
		assert.NotContains(t, out, privateReply)
		assert.NotContains(t, out, privateObs)
		assert.NotContains(t, out, privateNote)
		assert.NotContains(t, out, privateS1Err)
	}
}

func TestDiagnoseClassifiers(t *testing.T) {
	assert.Equal(t, "already_active_sandbox", classifySandboxRequestError("sandbox request rejected: user already has an active sandbox"))
	assert.Equal(t, "already_pending_approval", classifySandboxRequestError("sandbox request rejected: you already have a pending sandbox request awaiting approval"))
	assert.Equal(t, "invalid_network_config:domain", classifySandboxRequestError("sandbox request rejected: invalid network configuration: domain not valid"))
	assert.Equal(t, "invalid_network_config:wildcard", classifySandboxRequestError("invalid network configuration: wildcard domain disallowed"))
	assert.Equal(t, "driver_not_available", classifySandboxRequestError("requested driver \"docker\" is not available"))

	exit127 := 127
	exit137 := 137
	exit1 := 1
	assert.Equal(t, "command_not_found", classifySandboxExecError(&exit127, "sh: foo: command not found"))
	assert.Equal(t, "timeout_or_killed", classifySandboxExecError(&exit137, ""))
	assert.Equal(t, "proxy_403_or_network_blocked", classifySandboxExecError(&exit1, "Tunnel connection failed: 403 Forbidden"))
	assert.Equal(t, "python_import_or_module_error", classifySandboxExecError(&exit1, "ModuleNotFoundError: No module named 'foo'"))
	assert.Equal(t, "permission_or_readonly_fs", classifySandboxExecError(&exit1, "Read-only file system"))

	assert.Equal(t, "python3", extractCommandVerb("FOO=bar /usr/bin/python3 -c 'print(1)'"))
	assert.Equal(t, "(other)", extractCommandVerb("echo/../../weird$var"))
	assert.Equal(t, "1-10s", durationBucket(3500))
	assert.Equal(t, ">=300s", durationBucket(300000))

	assert.Equal(t, "http_403", classifyWebFetchError("upstream returned 403 Forbidden"))
	assert.Equal(t, "http_429", classifyWebFetchError("HTTP/1.1 429 Too Many Requests"))
	assert.Equal(t, "http_other_5xx", classifyWebFetchError("status 522"))
	assert.Equal(t, "tls_or_cert", classifyWebFetchError("x509: certificate signed by unknown authority"))
	assert.Equal(t, "readability_or_empty", classifyWebFetchError("readability extraction failed: empty content"))

	assert.Equal(t, "quota_or_credits", classifyWebSearchError("tavily quota exceeded"))
	assert.Equal(t, "quota_or_credits", classifyWebSearchError("tavily API returned status 432: plan limit exceeded"))
	assert.Equal(t, "quota_or_credits", classifyWebSearchError("tavily API returned status 433: paygo limit"))
	assert.Equal(t, "network_or_retry_exhausted", classifyWebSearchError("tavily API request failed after 3 retries; last error: unexpected EOF"))
	assert.Equal(t, "rate_limit_429", classifyWebSearchError("exa returned 429 too many requests"))
	assert.Equal(t, "all_providers_failed", classifyWebSearchError("all providers failed"))
}

func TestVerifySQLiteDirMigrations_LegacyToCurrent(t *testing.T) {
	dir := t.TempDir()

	// 1. Valid bob.db initialized with current store schema
	bobStore, err := store.OpenOrCreate(filepath.Join(dir, "bob.db"))
	require.NoError(t, err)
	require.NoError(t, bobStore.Close())

	// 2. Legacy townhall.db & dm_test_user.db without consolidation_status
	for _, name := range []string{"townhall.db", "dm_test_user.db"} {
		db, openErr := sql.Open("sqlite", filepath.Join(dir, name))
		require.NoError(t, openErr)
		_, execErr := db.Exec(`
			CREATE TABLE agent_trajectories (
				id TEXT PRIMARY KEY, run_id TEXT, frontend_id TEXT, session_id TEXT, scope_id TEXT,
				actor_id TEXT, execution_kind TEXT, privacy_level TEXT, export_approved INTEGER,
				generation INTEGER, payload BLOB, r_eval REAL, status TEXT, revision INTEGER,
				exported_revision INTEGER, created_at DATETIME, completed_at DATETIME, eligible_at DATETIME
			);
			INSERT INTO agent_trajectories VALUES ('t1', 'r1', 'besedka', 's', 's', 'u', 'interactive', 'private', 0, 1, '{}', 0.2, 'staged', 1, 0, '2026-11-10T00:00:00Z', '2026-11-10T00:01:00Z', '2026-11-10T00:15:00Z');
		`)
		require.NoError(t, execErr)
		require.NoError(t, db.Close())
	}

	cfg := bobconfig.Defaults()
	cfg.DataDir = dir
	results, err := verifySQLiteDirMigrations(context.Background(), cfg, dir)
	require.NoError(t, err)
	require.Len(t, results, 3)

	md := renderMigrationMarkdown(&migrationReport{Label: "test", BackupPrefix: "bob_agent/", ValidateOK: true, Recovered: true, Databases: results, OK: true})
	assert.NotContains(t, md, "dm_test_user")
	assert.Contains(t, md, "dm_db#1")
	for _, r := range results {
		assert.True(t, r.OK, "db %s failed: %s", r.Label, r.Error)
		assert.Equal(t, "ok", r.PostIntegrity)
		if r.Class == "townhall.db" || r.Class == "dm_db" {
			assert.True(t, r.HasConsolidationCol)
			assert.Equal(t, 1, r.PreRowCounts["agent_trajectories"])
			assert.Equal(t, 1, r.PostRowCounts["agent_trajectories"])
		}
	}
}

func TestAuditSQLiteDir_DiagnoseAndPrivacy(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "townhall.db")
	db, err := sql.Open("sqlite", dbPath)
	require.NoError(t, err)
	require.NoError(t, trajectory.EnsureSchema(context.Background(), db))
	_, err = db.Exec(`
		CREATE TABLE knowledge_items (id TEXT PRIMARY KEY, kind TEXT, status TEXT, chat_id TEXT, active_version_id TEXT);
		CREATE TABLE skill_versions (id TEXT PRIMARY KEY, status TEXT, index_status TEXT);
		CREATE TABLE memory_versions (id TEXT PRIMARY KEY, status TEXT, index_status TEXT);
		INSERT INTO knowledge_items VALUES ('k1', 'skill', 'active', 'townhall', 'sv1');
		INSERT INTO skill_versions VALUES ('sv1', 'approved', 'indexed');
		INSERT INTO memory_versions VALUES ('mv1', 'proposed', 'pending');
	`)
	require.NoError(t, err)

	secretURL := "https://secret-internal.example/private-path?token=xyz"
	secretQuery := "SECRET_SEARCH_QUERY_ABC"
	secretCmdArg := "SECRET_CMD_ARG_DEF"
	secretPath := "/home/alice/secret_file_ghi.txt"

	exitFail := 1
	exitOK := 0
	tr := trajectory.Trajectory{
		ID:             "th-diag-1",
		FrontendID:     "besedka",
		ScopeID:        "townhall",
		ExecutionKind:  "interactive",
		PrivacyLevel:   "private",
		ExportApproved: false,
		Model:          "qwen4",
		CreatedAt:      time.Date(2026, 12, 24, 12, 0, 0, 0, time.UTC),
		UserInput:      "help with my doc",
		TaskState:      "base prompt mentioning token budget\n\n[Provenance Manifest]\ncontext_manifest: {\"skills\":[],\"memories\":[\"m1\"]}\n[/Provenance Manifest]",
		Reward:         -0.2,
		Breakdown:      trajectory.EvalBreakdown{TerminationReason: "completed"},
		Steps: []trajectory.Step{
			{
				Iteration:   1,
				Action:      "sandbox_request",
				ActionArgs:  json.RawMessage(`{"driver":"docker","network":"restricted","domains":["a.example"],"mounts":[{"path":"` + secretPath + `"}]}`),
				Observation: "Error: sandbox request rejected: user already has an active sandbox",
			},
			{
				Iteration:   2,
				Action:      "sandbox_exec",
				ActionArgs:  json.RawMessage(`{"command":"python3 ` + secretCmdArg + `","timeout_seconds":60}`),
				Observation: "ModuleNotFoundError: No module named 'secretmod'",
				ExitCode:    &exitFail,
				DurationMs:  45000,
			},
			{
				Iteration:   3,
				Action:      "web_fetch",
				ActionArgs:  json.RawMessage(`{"url":"` + secretURL + `"}`),
				Observation: "upstream returned 403 Forbidden for " + secretURL,
				ExitCode:    &exitFail,
				DurationMs:  300,
			},
			{
				Iteration:   4,
				Action:      "web_search",
				ActionArgs:  json.RawMessage(`{"query":"` + secretQuery + `"}`),
				Observation: "tavily error: quota exceeded for " + secretQuery,
				ExitCode:    &exitFail,
				DurationMs:  1000,
			},
			{
				Iteration:   12,
				Action:      "recall_task_history",
				ActionArgs:  json.RawMessage(`{"iteration":3,"offset_bytes":16384,"field":"output","query":"` + secretQuery + `"}`),
				Observation: "ok",
				ExitCode:    &exitOK,
				DurationMs:  5,
			},
		},
	}
	payload, err := json.Marshal(tr)
	require.NoError(t, err)
	_, err = db.Exec(
		`INSERT INTO agent_trajectories (id, run_id, frontend_id, session_id, scope_id, actor_id, execution_kind, privacy_level, export_approved, generation, payload, r_eval, status, revision, exported_revision, created_at, completed_at, eligible_at, consolidation_status) VALUES ('th-diag-1', 'run-d1', 'besedka', 'townhall', 'townhall', 'u1', 'interactive', 'private', 0, 1, ?, -0.2, 'staged', 1, 0, '2026-12-24T12:00:00Z', '2026-12-24T12:05:00Z', '2026-12-24T12:20:00Z', 'pending')`,
		payload,
	)
	require.NoError(t, err)

	compPL, err := json.Marshal(trajectory.CompactionEventPayload{
		ShouldCompact:     true,
		RubricVerdict:     "probed_compact",
		CompactedUpToIter: 10,
		InputBytes:        50000,
		OutputBytes:       5000,
	})
	require.NoError(t, err)
	_, err = db.Exec(
		`INSERT INTO agent_trajectory_events (id, trajectory_id, run_id, generation, iteration, phase, step_id, attempt, event_type, payload, created_at) VALUES ('ev-c1', 'th-diag-1', 'run-d1', 1, 10, 'compaction', 'c1', 1, 'compaction', ?, '2026-12-24T12:03:00Z')`,
		compPL,
	)
	require.NoError(t, err)

	s1PL, err := json.Marshal(trajectory.SystemOneDecisionPayload{
		Task:               "compaction",
		ProbeTrigger:       "pressure",
		PrefixTokens:       6200,
		SuffixTokens:       120,
		Truncated:          true,
		RetainedSteps:      4,
		OmittedSteps:       6,
		OmittedSections:    []string{"old_tool_outputs"},
		CalibrationProfile: "jev:test",
		Choice:             "skip",
		AppliedAction:      "skip",
	})
	require.NoError(t, err)
	_, err = db.Exec(
		`INSERT INTO agent_trajectory_events (id, trajectory_id, run_id, generation, iteration, phase, step_id, attempt, event_type, payload, created_at) VALUES ('ev-s1', 'th-diag-1', 'run-d1', 1, 10, 'compaction', 's1', 1, 'system1_decision', ?, '2026-12-24T12:03:00Z')`,
		s1PL,
	)
	require.NoError(t, err)
	require.NoError(t, db.Close())

	cfg, err := parseFlags([]string{"--sqlite-dir", dir, "--diagnose", "--label", "diag-test"})
	require.NoError(t, err)
	report, err := auditSQLiteDir(context.Background(), cfg, dir, nil)
	require.NoError(t, err)
	require.NotNil(t, report.Diagnostics)

	d := report.Diagnostics
	assert.Equal(t, 1, d.SandboxRequest.Failed)
	assert.Equal(t, 1, d.SandboxRequest.ObsErrorOnly)
	assert.Equal(t, 1, d.SandboxRequest.ErrorBuckets["already_active_sandbox"])
	assert.Equal(t, 1, d.SandboxRequest.HasDomains)
	assert.Equal(t, 1, d.SandboxRequest.HasMounts)

	assert.Equal(t, 1, d.SandboxExec.Failed)
	assert.Equal(t, 1, d.SandboxExec.ErrorBuckets["python_import_or_module_error"])
	assert.Equal(t, 1, d.SandboxExec.TopFailedVerbs["python3"])
	assert.Equal(t, 1, d.SandboxExec.SlowCallsGe30s.Count)
	assert.Equal(t, 1, d.SandboxExec.SlowCallsGe30s.HasTimeoutArg)

	assert.Equal(t, 1, d.WebFetch.ErrorBuckets["http_403"])
	assert.Equal(t, 1, d.WebSearch.ErrorBuckets["quota_or_credits"])
	assert.Equal(t, 1, d.WebSearch.ProvidersSeen["tavily"])

	assert.Equal(t, 1, d.CompactionAndRecall.RecallTotalCalls)
	assert.Equal(t, 1, d.CompactionAndRecall.RecallTiming["after_compaction"])
	assert.Equal(t, 1, d.CompactionAndRecall.RecalledCompactedIter)
	assert.Equal(t, 1, d.CompactionAndRecall.RecalledStepActions["web_fetch"])
	assert.Equal(t, 1, d.CompactionAndRecall.RecallArgShapes["offset_gt_0+iteration+query"])
	require.Len(t, d.CompactionAndRecall.System1Details, 1)
	assert.True(t, d.CompactionAndRecall.System1Details[0].Truncated)

	assert.Equal(t, 1, d.TownhallPrivacy.PrivateCount)
	assert.Equal(t, 1, d.TownhallPrivacy.MatchedInBasePrompt["token"])
	assert.Equal(t, 0, d.TownhallPrivacy.PrivateNoKeyword)

	assert.Equal(t, 1, d.Knowledge.ItemsWithActiveVersion)
	assert.Equal(t, 1, d.Knowledge.ItemScopes["skill:active:townhall"])
	assert.Equal(t, 1, d.Knowledge.SkillVersionStatuses["approved:indexed"])
	assert.Equal(t, 1, d.Knowledge.MemoryVersionStatuses["proposed:pending"])
	assert.Equal(t, 1, d.Knowledge.ManifestPresent)
	assert.Equal(t, 1, d.Knowledge.ManifestSectionNonEmpty["memories"])
	assert.Equal(t, 0, d.Knowledge.ManifestSectionNonEmpty["skills"])

	md := renderMarkdown(report)
	jsonBytes, err := json.Marshal(report)
	require.NoError(t, err)
	for _, out := range []string{md, string(jsonBytes)} {
		assert.NotContains(t, out, secretURL)
		assert.NotContains(t, out, secretQuery)
		assert.NotContains(t, out, secretCmdArg)
		assert.NotContains(t, out, secretPath)
		assert.NotContains(t, out, "secretmod")
	}
}
