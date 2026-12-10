package sleep

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestLLMProposer_OriginCredentialIsolationAndPrivacy(t *testing.T) {
	t.Run("distinct origin never inherits OpenAIAPIKey", func(t *testing.T) {
		cfg := config.Defaults()
		cfg.OpenAIBaseURL = "https://primary.example.com/v1/"
		cfg.OpenAIAPIKey = "primary-secret-should-not-leak"
		cfg.SleepProposerBaseURL = "http://127.0.0.1:8099/v1"
		cfg.SleepProposerModel = "local-proposer"

		// Missing both SleepProposerAPIKey and AllowUnauthenticated -> rejected.
		_, err := NewLLMProposer(cfg, nil)
		require.Error(t, err)

		// With AllowUnauthenticated=true, Authorization header MUST NOT carry primary-secret-should-not-leak.
		cfg.SleepProposerAllowUnauthenticated = true
		var capturedAuth string
		var capturedBody string
		hc := &http.Client{
			Transport: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				capturedAuth = req.Header.Get("Authorization")
				raw, _ := io.ReadAll(req.Body)
				capturedBody = string(raw)
				respJSON := `{"id":"cmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"{\"action\":\"none\",\"rationale\":\"all good\"}"}}]}`
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(respJSON)),
				}, nil
			}),
		}

		proposer, err := NewLLMProposer(cfg, hc)
		require.NoError(t, err)

		ctx := context.Background()

		// Private trajectory denied by default on distinct origin.
		_, err = proposer.Propose(ctx, ProposerInput{
			Trajectories: []*trajectory.Trajectory{
				{ID: "t-priv", PrivacyLevel: "private", UserInput: "hi"},
			},
		})
		require.ErrorIs(t, err, ErrCrossOriginPrivacyDenied)

		// Internal trajectory also denied by default on distinct origin.
		_, err = proposer.Propose(ctx, ProposerInput{
			Trajectories: []*trajectory.Trajectory{
				{ID: "t-int", PrivacyLevel: "internal", UserInput: "hi"},
			},
		})
		require.ErrorIs(t, err, ErrCrossOriginPrivacyDenied)

		// Public trajectory with loaded skill context (DM knowledge) also denied by default on distinct origin.
		_, err = proposer.Propose(ctx, ProposerInput{
			Trajectories: []*trajectory.Trajectory{
				{ID: "t-pub", PrivacyLevel: "public", UserInput: "hi"},
			},
			HistoricalSkill: &knowledge.SkillVersion{
				ItemID:               "skill_1",
				ID:                   "skill_1@1",
				Name:                 "secret_dm_skill",
				InstructionsMarkdown: "instructions",
			},
		})
		require.ErrorIs(t, err, ErrCrossOriginPrivacyDenied)

		// Pure public trajectory succeeds without leaking primary API key.
		out, err := proposer.Propose(ctx, ProposerInput{
			Trajectories: []*trajectory.Trajectory{
				{
					ID:           "t-pub",
					PrivacyLevel: "public",
					UserInput:    "hello",
					Steps: []trajectory.Step{
						{
							Index:       0,
							Thought:     "Authorization: Bearer supersecrettoken999",
							Action:      "bash",
							ActionArgs:  json.RawMessage(`{"token":"jsonsecret123"}`),
							Observation: strings.Repeat("x", 30000) + " tvly-secretprefix99999",
						},
					},
				},
			},
		})
		require.NoError(t, err)
		assert.Equal(t, ActionNone, out.Action)
		assert.NotContains(t, capturedAuth, "primary-secret-should-not-leak")
		assert.NotContains(t, capturedBody, "supersecrettoken999")
		assert.NotContains(t, capturedBody, "jsonsecret123")
		assert.NotContains(t, capturedBody, "tvly-secretprefix99999")
	})

	t.Run("distinct origin allowed for private data when explicitly opted in", func(t *testing.T) {
		cfg := config.Defaults()
		cfg.OpenAIBaseURL = "https://primary.example.com/v1/"
		cfg.OpenAIAPIKey = "primary-key"
		cfg.SleepProposerBaseURL = "http://127.0.0.1:8099/v1"
		cfg.SleepProposerAPIKey = "local-proposer-key"
		cfg.SleepProposerAllowCrossOriginPrivate = true
		cfg.SleepProposerModel = "local-proposer"

		var capturedAuth string
		hc := &http.Client{
			Transport: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				capturedAuth = req.Header.Get("Authorization")
				respJSON := `{"id":"cmpl-2","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"{\"action\":\"none\",\"rationale\":\"ok\"}"}}]}`
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(respJSON)),
				}, nil
			}),
		}

		proposer, err := NewLLMProposer(cfg, hc)
		require.NoError(t, err)

		out, err := proposer.Propose(context.Background(), ProposerInput{
			Trajectories: []*trajectory.Trajectory{
				{ID: "t-priv", PrivacyLevel: "private", UserInput: "run tests"},
			},
		})
		require.NoError(t, err)
		assert.Equal(t, ActionNone, out.Action)
		assert.Equal(t, "Bearer local-proposer-key", capturedAuth)
	})
}

func TestBuildProposerPrompt_RedactsBeforeTruncation(t *testing.T) {
	// Secret appears at the very tail of a >24KiB observation with Bearer prefix right near the boundary.
	obs := strings.Repeat("a", 25000) + "\nBearer my_very_long_secret_token_value\nERROR: build failed"
	_, userPrompt := BuildProposerPrompt(ProposerInput{
		Trajectories: []*trajectory.Trajectory{
			{
				ID:        "t1",
				UserInput: "build it",
				Steps: []trajectory.Step{
					{
						Index:       0,
						Action:      "bash",
						Thought:     "using https://user:topsecretpass@example.com/repo",
						Observation: obs,
					},
				},
				Breakdown: trajectory.EvalBreakdown{
					FeedbackNote: "fix sk-proj-secret1234567890abcd",
				},
			},
		},
		HistoricalSkill: &knowledge.SkillVersion{
			ItemID:               "skill_abc",
			ID:                   "skill_abc@1",
			Name:                 "build_skill",
			InstructionsMarkdown: "export API_KEY=supersecretvalue123\n" + strings.Repeat("b", 4000),
		},
	})

	assert.LessOrEqual(t, len(userPrompt), maxProposerPromptBytes)
	assert.NotContains(t, userPrompt, "my_very_long_secret_token_value")
	assert.NotContains(t, userPrompt, "topsecretpass")
	assert.NotContains(t, userPrompt, "sk-proj-secret1234567890abcd")
	assert.NotContains(t, userPrompt, "supersecretvalue123")
	assert.Contains(t, userPrompt, "ERROR: build failed")
}

func TestParseAndValidateProposerResponse(t *testing.T) {
	input := ProposerInput{
		HistoricalSkill: &knowledge.SkillVersion{
			ItemID: "skill_123",
			ID:     "skill_123@1",
		},
	}

	// Valid fenced JSON for revise_skill.
	raw := "```json\n" + `{
		"action": "revise_skill",
		"rationale": "Add flag check before running",
		"revises_skill_id": "skill_123",
		"skill": {
			"name": "safe_deploy",
			"description": "Deploy safely",
			"triggers": ["deploy app"],
			"tags": ["ops"],
			"instructions_markdown": "# Safe Deploy\nCheck status first."
		}
	}` + "\n```"
	out, err := ParseAndValidateProposerResponse(raw, input)
	require.NoError(t, err)
	assert.Equal(t, ActionReviseSkill, out.Action)
	assert.Equal(t, "skill_123", out.RevisesSkillID)

	// Invalid skill name rejected.
	badName := `{"action":"create_skill","rationale":"r","skill":{"name":"Bad-Name!","description":"d","triggers":["t"],"tags":["g"],"instructions_markdown":"x"}}`
	_, err = ParseAndValidateProposerResponse(badName, ProposerInput{})
	require.ErrorContains(t, err, "invalid skill name")

	// Mismatched revises_skill_id rejected.
	mismatch := `{"action":"revise_skill","rationale":"r","revises_skill_id":"skill_other","skill":{"name":"valid_name","description":"d","triggers":["t"],"tags":["g"],"instructions_markdown":"x"}}`
	_, err = ParseAndValidateProposerResponse(mismatch, input)
	require.ErrorContains(t, err, "does not match group skill")
}

func TestBuildProposerPrompt_IncludesAllGroupSources(t *testing.T) {
	var ts []*trajectory.Trajectory
	for i := 0; i < 20; i++ {
		ts = append(ts, &trajectory.Trajectory{
			ID:          fmt.Sprintf("group-traj-%02d", i),
			UserInput:   strings.Repeat("u", 768),
			FinalOutput: strings.Repeat("o", 768),
			Breakdown: trajectory.EvalBreakdown{
				FeedbackNote:    strings.Repeat("f", 512),
				HasUserFeedback: true,
				UserFeedback:    -1,
			},
			Steps: []trajectory.Step{{Action: "bash", Observation: strings.Repeat("x", 500)}},
		})
	}
	_, prompt := BuildProposerPrompt(ProposerInput{Trajectories: ts})
	assert.LessOrEqual(t, len(prompt), maxProposerPromptBytes)
	assert.Contains(t, prompt, "group-traj-00")
	assert.Contains(t, prompt, "group-traj-19")
}

func TestBuildProposerPrompt_HeadTailStepsKeepFinalFailure(t *testing.T) {
	steps := make([]trajectory.Step, 0, 12)
	for i := 0; i < 11; i++ {
		code := 0
		steps = append(steps, trajectory.Step{
			Index:       i,
			Action:      "bash",
			Thought:     "step thought " + strings.Repeat("t", 120),
			ActionArgs:  json.RawMessage(`{"cmd":"echo ok"}`),
			Observation: strings.Repeat("ok ", 120),
			ExitCode:    &code,
		})
	}
	failCode := 2
	steps = append(steps, trajectory.Step{
		Index:       11,
		Action:      "bash",
		Thought:     "final failing step",
		ActionArgs:  json.RawMessage(`{"cmd":"deploy"}`),
		Observation: "FATAL_FINAL_ERROR_LINE_999",
		ExitCode:    &failCode,
	})

	_, prompt := BuildProposerPrompt(ProposerInput{
		Trajectories: []*trajectory.Trajectory{
			{
				ID:        "traj-steps",
				UserInput: "deploy app",
				Steps:     steps,
				Breakdown: trajectory.EvalBreakdown{TotalToolCalls: 12, FailedToolCalls: 1, FSMFailed: true},
			},
		},
	})
	assert.Contains(t, prompt, "Step 11: action=bash exit=2")
	assert.Contains(t, prompt, "FATAL_FINAL_ERROR_LINE_999")
}

func TestParseAndValidateProposerResponse_RejectsHallucinatedReviseWithoutTarget(t *testing.T) {
	hallucinated := `{"action":"revise_skill","rationale":"update skill","revises_skill_id":"skill_nonexistent","skill":{"name":"valid_name","description":"d","triggers":["t"],"tags":["g"],"instructions_markdown":"steps"}}`
	_, err := ParseAndValidateProposerResponse(hallucinated, ProposerInput{
		ExistingSkillNames: []string{"other_skill"},
	})
	require.ErrorContains(t, err, "without an active or historical skill target")
}

func TestBuildProposerPrompt_GatesReviseSkillByGroupTarget(t *testing.T) {
	// Without HistoricalSkill or CurrentSkill, system prompt must omit revise_skill/revises_skill_id.
	sysWithout, _ := BuildProposerPrompt(ProposerInput{
		ExistingSkillNames: []string{"repo_issue_fix_and_verify"},
		Trajectories:       []*trajectory.Trajectory{{ID: "t1", UserInput: "fix bug"}},
	})
	assert.Contains(t, sysWithout, `"create_skill"`)
	assert.Contains(t, sysWithout, `"revise_skill" is NOT available`)
	assert.NotContains(t, sysWithout, `"revises_skill_id"`)

	// With HistoricalSkill or CurrentSkill, system prompt exposes revise_skill and revises_skill_id.
	sysWithHist, _ := BuildProposerPrompt(ProposerInput{
		HistoricalSkill: &knowledge.SkillVersion{
			ItemID: "skill_abc",
			ID:     "skill_abc@1",
			Name:   "repo_issue_fix_and_verify",
		},
		Trajectories: []*trajectory.Trajectory{{ID: "t2", UserInput: "fix bug"}},
	})
	assert.Contains(t, sysWithHist, `"revise_skill"`)
	assert.Contains(t, sysWithHist, `"revises_skill_id"`)

	// CurrentSkill-only input also exposes revise_skill and rejects revising a different catalog skill.
	curInput := ProposerInput{
		CurrentSkill: &knowledge.SkillVersion{
			ItemID: "skill_cur",
			ID:     "skill_cur@2",
			Name:   "repo_issue_fix_and_verify",
		},
		ExistingSkillNames: []string{"repo_issue_fix_and_verify", "other_catalog_skill"},
		Trajectories:       []*trajectory.Trajectory{{ID: "t3", UserInput: "fix bug"}},
	}
	sysWithCur, _ := BuildProposerPrompt(curInput)
	assert.Contains(t, sysWithCur, `"revise_skill"`)
	assert.Contains(t, sysWithCur, `"revises_skill_id"`)

	wrongTarget := `{"action":"revise_skill","rationale":"revise catalog skill","revises_skill_id":"skill_other","skill":{"name":"other_catalog_skill","description":"d","triggers":["t"],"tags":["g"],"instructions_markdown":"steps"}}`
	_, err := ParseAndValidateProposerResponse(wrongTarget, curInput)
	require.ErrorContains(t, err, "does not match group skill")
}

func TestParseAndValidateProposerResponse_RedactsProposedSkillSecrets(t *testing.T) {
	raw := `{
		"action": "create_skill",
		"rationale": "connect with postgres://u:ratsecret@host/db",
		"skill": {
			"name": "db_connect",
			"description": "Use postgres://u:descsecret@host/db cleanly",
			"triggers": ["PASSWORD=trigsecret", "db connection"],
			"tags": ["postgres", "X-Api-Key: tagsecret123"],
			"instructions_markdown": "Never pass --password bodysecret; use env PASSWORD=bodyenvsecret or xoxb-123456789012-1234567890123-slacksecret"
		}
	}`
	out, err := ParseAndValidateProposerResponse(raw, ProposerInput{})
	require.NoError(t, err)
	assert.NotContains(t, out.Rationale, "ratsecret")
	assert.NotContains(t, out.Skill.Description, "descsecret")
	assert.NotContains(t, strings.Join(out.Skill.Triggers, ","), "trigsecret")
	assert.NotContains(t, strings.Join(out.Skill.Tags, ","), "tagsecret123")
	assert.NotContains(t, out.Skill.InstructionsMarkdown, "bodysecret")
	assert.NotContains(t, out.Skill.InstructionsMarkdown, "bodyenvsecret")
	assert.NotContains(t, out.Skill.InstructionsMarkdown, "slacksecret")

	// Secret-shaped skill name becomes redacted and fails skill name validation.
	secretName := `{"action":"create_skill","rationale":"r","skill":{"name":"ghp_1234567890abcdef1234567890abcdef","description":"d","triggers":["t"],"tags":["g"],"instructions_markdown":"steps"}}`
	_, err = ParseAndValidateProposerResponse(secretName, ProposerInput{})
	require.ErrorContains(t, err, "invalid skill name")
}

type mockNetError struct{}

func (mockNetError) Error() string   { return "connection reset by peer" }
func (mockNetError) Timeout() bool   { return true }
func (mockNetError) Temporary() bool { return true }

func TestIsTransientProposerError(t *testing.T) {
	assert.True(t, isTransientProposerError(fmt.Errorf("wrapped: %w", ErrTransientProposer)))
	assert.True(t, isTransientProposerError(context.DeadlineExceeded))
	assert.True(t, isTransientProposerError(context.Canceled))
	assert.True(t, isTransientProposerError(&llm.TimeoutError{Kind: llm.TimeoutKindRequest}))
	assert.True(t, isTransientProposerError(fmt.Errorf("call failed: %w", &openai.APIError{HTTPStatusCode: http.StatusTooManyRequests, Message: "rate limit"})))
	assert.True(t, isTransientProposerError(fmt.Errorf("call failed: %w", &openai.APIError{HTTPStatusCode: http.StatusServiceUnavailable, Message: "unavailable"})))
	assert.True(t, isTransientProposerError(&openai.APIError{HTTPStatusCode: http.StatusRequestTimeout, Message: "timeout"}))
	assert.True(t, isTransientProposerError(&openai.RequestError{HTTPStatusCode: http.StatusBadGateway, Err: errors.New("bad gw")}))
	assert.True(t, isTransientProposerError(&openai.RequestError{HTTPStatusCode: 0, Err: errors.New("dial tcp failed")}))
	assert.True(t, isTransientProposerError(mockNetError{}))
	assert.True(t, isTransientProposerError(io.EOF))
	assert.True(t, isTransientProposerError(io.ErrUnexpectedEOF))

	assert.False(t, isTransientProposerError(nil))
	assert.False(t, isTransientProposerError(ErrCrossOriginPrivacyDenied))
	assert.False(t, isTransientProposerError(&openai.APIError{HTTPStatusCode: http.StatusBadRequest, Message: "bad request"}))
	assert.False(t, isTransientProposerError(&openai.APIError{HTTPStatusCode: http.StatusUnauthorized, Message: "unauthorized"}))
	assert.False(t, isTransientProposerError(errors.New("failed to parse proposer JSON")))
}
