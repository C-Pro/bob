package sleep

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"unicode/utf8"

	"bob/internal/config"
	"bob/internal/knowledge"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
)

const maxProposerPromptBytes = 24 * 1024

// ProposedSkillSpec holds validated skill metadata and instructions proposed by a reflection pass.
type ProposedSkillSpec struct {
	Name                 string   `json:"name"`
	Description          string   `json:"description"`
	Triggers             []string `json:"triggers"`
	Tags                 []string `json:"tags"`
	InstructionsMarkdown string   `json:"instructions_markdown"`
}

// ProposerInput provides the sanitized, owner-scoped trajectory group and skill history to a Proposer.
type ProposerInput struct {
	FrontendID         string
	ChatID             string
	ActorID            string
	Trajectories       []*trajectory.Trajectory
	HistoricalSkill    *knowledge.SkillVersion
	CurrentSkill       *knowledge.SkillVersion
	ExistingSkillNames []string
}

// ProposerOutput is the structured decision returned by a Proposer.
type ProposerOutput struct {
	Action         string             `json:"action"`
	Rationale      string             `json:"rationale"`
	RevisesSkillID string             `json:"revises_skill_id,omitempty"`
	Skill          *ProposedSkillSpec `json:"skill,omitempty"`
}

// Proposer analyzes a grouped set of high-signal trajectories and proposes a new or revised skill, or "none".
type Proposer interface {
	Propose(ctx context.Context, input ProposerInput) (*ProposerOutput, error)
}

// LLMProposer implements Proposer using an OpenAI-compatible *llm.Client with strict
// credential origin isolation and complete-prompt cross-origin privacy enforcement.
type LLMProposer struct {
	client                  *llm.Client
	model                   string
	distinctOrigin          bool
	allowCrossOriginPrivate bool
}

// NewLLMProposer constructs an LLMProposer with origin-safe credential handling.
func NewLLMProposer(cfg *config.Config, httpClient *http.Client) (*LLMProposer, error) {
	if cfg == nil {
		return nil, errors.New("configuration is required")
	}

	primaryBaseURL := strings.TrimSpace(cfg.OpenAIBaseURL)
	if primaryBaseURL == "" {
		primaryBaseURL = strings.TrimSpace(cfg.GeminiBaseURL)
	}
	primaryAPIKey := strings.TrimSpace(cfg.OpenAIAPIKey)
	if primaryAPIKey == "" {
		primaryAPIKey = strings.TrimSpace(cfg.GeminiAPIKey)
	}

	proposerBaseURL := strings.TrimSpace(cfg.SleepProposerBaseURL)
	distinctOrigin := false
	effectiveBaseURL := primaryBaseURL
	if proposerBaseURL != "" {
		effectiveBaseURL = proposerBaseURL
		sameOrigin, err := config.SameOrigin(proposerBaseURL, primaryBaseURL)
		if err != nil || !sameOrigin {
			distinctOrigin = true
		}
	}

	effectiveAPIKey := strings.TrimSpace(cfg.SleepProposerAPIKey)
	if distinctOrigin {
		// Never inherit OpenAIAPIKey/GeminiAPIKey across distinct URL origins.
		if effectiveAPIKey == "" && !cfg.SleepProposerAllowUnauthenticated {
			return nil, errors.New("cross-origin sleep proposer requires sleep.proposer_api_key or sleep.proposer_allow_unauthenticated")
		}
	} else {
		if effectiveAPIKey == "" {
			effectiveAPIKey = primaryAPIKey
		}
		if effectiveAPIKey == "" && !cfg.SleepProposerAllowUnauthenticated {
			return nil, errors.New("sleep proposer requires an API key")
		}
	}

	model := strings.TrimSpace(cfg.SleepProposerModel)
	if model == "" {
		model = strings.TrimSpace(cfg.OpenAIModel)
	}
	if model == "" {
		model = strings.TrimSpace(cfg.GeminiModel)
	}
	if model == "" {
		return nil, errors.New("sleep proposer model cannot be empty")
	}

	clientCfg := *cfg
	clientCfg.OpenAIBaseURL = effectiveBaseURL
	clientCfg.GeminiBaseURL = effectiveBaseURL
	clientCfg.OpenAIAPIKey = effectiveAPIKey
	clientCfg.GeminiAPIKey = effectiveAPIKey
	clientCfg.OpenAIModel = model
	clientCfg.GeminiModel = model

	return &LLMProposer{
		client:                  llm.NewClient(&clientCfg, httpClient),
		model:                   model,
		distinctOrigin:          distinctOrigin,
		allowCrossOriginPrivate: cfg.SleepProposerAllowCrossOriginPrivate,
	}, nil
}

// Propose sends a redacted, budgeted reflection prompt to the configured LLM and validates its JSON response.
func (p *LLMProposer) Propose(ctx context.Context, input ProposerInput) (*ProposerOutput, error) {
	if p == nil || p.client == nil {
		return nil, errors.New("sleep proposer client is not initialized")
	}
	if len(input.Trajectories) == 0 {
		return &ProposerOutput{Action: ActionNone, Rationale: "no trajectories supplied"}, nil
	}

	if err := p.checkCrossOriginPrivacy(input); err != nil {
		return nil, err
	}

	sysPrompt, userPrompt := BuildProposerPrompt(input)
	resp, err := p.client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{
		Model: p.model,
		Messages: []openai.ChatCompletionMessage{
			{Role: openai.ChatMessageRoleSystem, Content: sysPrompt},
			{Role: openai.ChatMessageRoleUser, Content: userPrompt},
		},
		Temperature: 0.1,
	})
	if err != nil {
		return nil, fmt.Errorf("sleep proposer LLM call failed: %w", err)
	}
	if resp == nil || len(resp.Choices) == 0 {
		return nil, errors.New("sleep proposer returned empty completion")
	}

	return ParseAndValidateProposerResponse(resp.Choices[0].Message.Content, input)
}

func isTransientProposerError(err error) bool {
	if err == nil || errors.Is(err, ErrCrossOriginPrivacyDenied) {
		return false
	}
	if errors.Is(err, ErrTransientProposer) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return true
	}
	var timeoutErr *llm.TimeoutError
	if errors.As(err, &timeoutErr) {
		return true
	}
	var apiErr *openai.APIError
	if errors.As(err, &apiErr) {
		return apiErr.HTTPStatusCode == http.StatusTooManyRequests ||
			apiErr.HTTPStatusCode == http.StatusRequestTimeout ||
			apiErr.HTTPStatusCode >= 500
	}
	var reqErr *openai.RequestError
	if errors.As(err, &reqErr) {
		if reqErr.HTTPStatusCode > 0 {
			return reqErr.HTTPStatusCode == http.StatusTooManyRequests ||
				reqErr.HTTPStatusCode == http.StatusRequestTimeout ||
				reqErr.HTTPStatusCode >= 500
		}
		// Transport error wrapped by go-openai RequestError without an HTTP status code.
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	return false
}

func (p *LLMProposer) checkCrossOriginPrivacy(input ProposerInput) error {
	if !p.distinctOrigin || p.allowCrossOriginPrivate {
		return nil
	}
	if input.HistoricalSkill != nil || input.CurrentSkill != nil || len(input.ExistingSkillNames) > 0 {
		return fmt.Errorf("%w: DM skill context cannot be sent to a distinct origin without sleep.proposer_allow_cross_origin_private", ErrCrossOriginPrivacyDenied)
	}
	for _, traj := range input.Trajectories {
		if traj == nil {
			continue
		}
		if !strings.EqualFold(strings.TrimSpace(traj.PrivacyLevel), "public") {
			return fmt.Errorf("%w: trajectory %s has privacy_level %q", ErrCrossOriginPrivacyDenied, traj.ID, traj.PrivacyLevel)
		}
	}
	return nil
}

const proposerSystemPromptWithSkill = `You are a reflective skill evolution analyzer for an autonomous software and research assistant.
Inspect the redacted execution trajectories and the attached existing skill history for a single user scope and decide whether to:
1. "revise_skill": update the attached historical/current skill in this group when it caused repeated failures, missing guardrails, or suboptimal workflows (you may ONLY revise the attached skill in this group).
2. "create_skill": draft a new reusable procedural skill when high-signal multi-step recovery or explicit negative feedback reveals a distinct missing repeatable procedure.
3. "none": when no durable procedural skill improvement is warranted (e.g., one-off errors, transient network issues, or already well-handled behavior).

Output ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:
{
  "action": "none" | "revise_skill" | "create_skill",
  "rationale": "concise explanation referencing observed failure/recovery patterns",
  "revises_skill_id": "skill_... (required when action is revise_skill)",
  "skill": {
    "name": "lowercase_alphanumeric_underscores_max_64",
    "description": "concise description <= 500 chars",
    "triggers": ["1 to 20 short trigger phrases <= 100 chars each"],
    "tags": ["1 to 10 category tags <= 50 chars each"],
    "instructions_markdown": "actionable markdown procedure <= 24KB"
  }
}
Omit or set "skill" to null when "action" is "none".`

const proposerSystemPromptWithoutSkill = `You are a reflective skill evolution analyzer for an autonomous software and research assistant.
Inspect the redacted execution trajectories for a single user scope and decide whether to:
1. "create_skill": draft a new reusable procedural skill when high-signal multi-step recovery or explicit negative feedback reveals a missing repeatable procedure not already covered by Existing Active Skills.
2. "none": when no durable procedural skill improvement is warranted (e.g., one-off errors, transient network issues, or when an Existing Active Skill already covers this workflow and simply was not loaded).

No skill was loaded during these trajectories, so "revise_skill" is NOT available in this call. Do NOT attempt to revise or duplicate an Existing Active Skill; return "action": "none" if an existing skill already covers this procedure.

Output ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:
{
  "action": "none" | "create_skill",
  "rationale": "concise explanation referencing observed failure/recovery patterns",
  "skill": {
    "name": "lowercase_alphanumeric_underscores_max_64",
    "description": "concise description <= 500 chars",
    "triggers": ["1 to 20 short trigger phrases <= 100 chars each"],
    "tags": ["1 to 10 category tags <= 50 chars each"],
    "instructions_markdown": "actionable markdown procedure <= 24KB"
  }
}
Omit or set "skill" to null when "action" is "none".`

// BuildProposerPrompt renders the system and budgeted user prompts after redacting secrets
// BEFORE any head+tail truncation.
func BuildProposerPrompt(input ProposerInput) (string, string) {
	systemPrompt := proposerSystemPromptWithoutSkill
	if input.HistoricalSkill != nil || input.CurrentSkill != nil {
		systemPrompt = proposerSystemPromptWithSkill
	}

	var b strings.Builder

	if len(input.ExistingSkillNames) > 0 {
		redactedNames := make([]string, 0, len(input.ExistingSkillNames))
		for _, n := range input.ExistingSkillNames {
			redactedNames = append(redactedNames, RedactSecrets(n))
		}
		fmt.Fprintf(&b, "Existing Active Skills: %s\n\n", TruncateHeadTail(strings.Join(redactedNames, ", "), 1024))
	}

	if input.HistoricalSkill != nil {
		b.WriteString("=== Historical Skill Used During Trajectories ===\n")
		writeRedactedSkillSection(&b, input.HistoricalSkill, 2048)
		if input.CurrentSkill != nil && input.CurrentSkill.ID != input.HistoricalSkill.ID {
			b.WriteString("=== Current Active Skill Revision (Supersedes Historical Version) ===\n")
			writeRedactedSkillSection(&b, input.CurrentSkill, 2048)
		}
	} else if input.CurrentSkill != nil {
		b.WriteString("=== Current Active Skill Revision ===\n")
		writeRedactedSkillSection(&b, input.CurrentSkill, 2048)
	}

	b.WriteString("=== High-Signal Trajectories ===\n")
	trajCount := len(input.Trajectories)
	if trajCount == 0 {
		return systemPrompt, truncateUTF8(b.String(), maxProposerPromptBytes)
	}

	remaining := maxProposerPromptBytes - b.Len()
	if remaining < 256 {
		remaining = 256
	}
	perTrajBudget := remaining / trajCount
	if perTrajBudget < 192 {
		perTrajBudget = 192
	}

	for _, traj := range input.Trajectories {
		if traj == nil {
			continue
		}
		section := formatRedactedTrajectory(traj, perTrajBudget)
		if b.Len()+len(section) > maxProposerPromptBytes {
			avail := maxProposerPromptBytes - b.Len()
			if avail > 64 {
				b.WriteString(truncateUTF8(section, avail))
			}
			break
		}
		b.WriteString(section)
	}

	return systemPrompt, truncateUTF8(b.String(), maxProposerPromptBytes)
}

func writeRedactedSkillSection(b *strings.Builder, sv *knowledge.SkillVersion, maxInstrBytes int) {
	if sv == nil {
		return
	}
	fmt.Fprintf(b, "ItemID: %s | VersionID: %s | Name: %s\n", sv.ItemID, sv.ID, RedactSecrets(sv.Name))
	fmt.Fprintf(b, "Description: %s\n", TruncateHeadTail(RedactSecrets(sv.Description), 500))
	if len(sv.Triggers) > 0 {
		trigs := make([]string, len(sv.Triggers))
		for i, t := range sv.Triggers {
			trigs[i] = RedactSecrets(t)
		}
		fmt.Fprintf(b, "Triggers: %s\n", strings.Join(trigs, ", "))
	}
	if len(sv.Tags) > 0 {
		tags := make([]string, len(sv.Tags))
		for i, t := range sv.Tags {
			tags[i] = RedactSecrets(t)
		}
		fmt.Fprintf(b, "Tags: %s\n", strings.Join(tags, ", "))
	}
	instr := TruncateHeadTail(RedactSecrets(sv.InstructionsMarkdown), maxInstrBytes)
	fmt.Fprintf(b, "Instructions:\n%s\n\n", instr)
}

func formatRedactedTrajectory(traj *trajectory.Trajectory, maxBytes int) string {
	var header strings.Builder
	fmt.Fprintf(&header, "--- Trajectory %s (rev=%d, tier=%d, r_eval=%.2f, tools=%d, failed_tools=%d, fsm_failed=%t, budget_exhausted=%t) ---\n",
		traj.ID, traj.Revision, trajectory.ConsolidationTier(traj), traj.Reward,
		traj.Breakdown.TotalToolCalls, traj.Breakdown.FailedToolCalls,
		traj.Breakdown.FSMFailed, traj.Breakdown.BudgetExhausted,
	)
	if len(traj.ActiveSkills) > 0 {
		fmt.Fprintf(&header, "ActiveSkills: %s\n", TruncateHeadTail(strings.Join(traj.ActiveSkills, ", "), 256))
	}
	if traj.Breakdown.HasUserFeedback || strings.TrimSpace(traj.Breakdown.FeedbackNote) != "" {
		noteCap := min(512, max(128, maxBytes/4))
		note := TruncateHeadTail(RedactSecrets(traj.Breakdown.FeedbackNote), noteCap)
		fmt.Fprintf(&header, "UserFeedback: rating=%.2f note=%q\n", traj.Breakdown.UserFeedback, note)
	}

	// Reserve space for steps and tail inside maxBytes while keeping Trajectory header & FeedbackNote intact.
	remAfterHeader := maxBytes - header.Len() - 2
	inputCap := min(512, max(48, remAfterHeader/5))
	outputCap := min(512, max(48, remAfterHeader/5))
	if remAfterHeader < 160 {
		inputCap = max(0, remAfterHeader/3)
		outputCap = max(0, remAfterHeader/3)
	}

	if inputCap > 0 {
		userInput := TruncateHeadTail(RedactSecrets(traj.UserInput), inputCap)
		fmt.Fprintf(&header, "UserInput: %s\n", userInput)
	}

	var tail strings.Builder
	if outputCap > 0 {
		finalOut := TruncateHeadTail(RedactSecrets(traj.FinalOutput), outputCap)
		if finalOut != "" {
			fmt.Fprintf(&tail, "FinalOutput: %s\n", finalOut)
		}
	}

	stepBudget := maxBytes - header.Len() - tail.Len() - 1
	stepsStr := formatHeadTailSteps(traj.Steps, stepBudget)
	out := header.String() + stepsStr + tail.String() + "\n"
	if len(out) > maxBytes && maxBytes > 0 {
		return truncateUTF8(out, maxBytes-1) + "\n"
	}
	return out
}

func formatHeadTailSteps(steps []trajectory.Step, stepBudget int) string {
	if len(steps) == 0 || stepBudget < 48 {
		return ""
	}
	const labelOverhead = 64
	perStep := stepBudget / len(steps)
	if perStep < labelOverhead+48 {
		perStep = labelOverhead + 48
	}
	contentBudget := perStep - labelOverhead
	thoughtCap := max(16, contentBudget/5)
	argsCap := max(16, contentBudget/5)
	obsCap := max(32, contentBudget-thoughtCap-argsCap)

	rendered := make([]string, len(steps))
	totalLen := 0
	for i, st := range steps {
		thought := TruncateHeadTail(RedactSecrets(st.Thought), thoughtCap)
		args := TruncateHeadTail(RedactSecrets(string(st.ActionArgs)), argsCap)
		obs := TruncateHeadTail(RedactSecrets(st.Observation), obsCap)
		exitStr := "nil"
		if st.ExitCode != nil {
			exitStr = fmt.Sprintf("%d", *st.ExitCode)
		}
		var sb strings.Builder
		fmt.Fprintf(&sb, "Step %d: action=%s exit=%s\n", st.Index, st.Action, exitStr)
		if thought != "" {
			fmt.Fprintf(&sb, "  thought: %s\n", thought)
		}
		if args != "" {
			fmt.Fprintf(&sb, "  args: %s\n", args)
		}
		if obs != "" {
			fmt.Fprintf(&sb, "  observation: %s\n", obs)
		}
		rendered[i] = sb.String()
		totalLen += len(rendered[i])
	}

	if totalLen <= stepBudget {
		return strings.Join(rendered, "")
	}

	// Head+tail selection: prioritize trailing/failing steps first, then opening setup steps.
	const marker = "...[middle steps truncated]...\n"
	avail := stepBudget - len(marker)
	if avail < 64 {
		// Fit only the final step snippet if budget is very tight.
		return truncateUTF8(rendered[len(rendered)-1], stepBudget)
	}

	tailBudget := (avail * 2) / 3
	tailStart := len(rendered)
	tailUsed := 0
	for i := len(rendered) - 1; i >= 0; i-- {
		if tailUsed+len(rendered[i]) > tailBudget && tailStart < len(rendered) {
			break
		}
		if tailUsed+len(rendered[i]) > avail {
			break
		}
		tailUsed += len(rendered[i])
		tailStart = i
	}
	if tailStart == len(rendered) {
		// Even the single final step exceeded avail: preserve its head+tail within stepBudget.
		return TruncateHeadTail(rendered[len(rendered)-1], stepBudget)
	}

	headBudget := avail - tailUsed
	var headParts []string
	headUsed := 0
	for i := 0; i < tailStart; i++ {
		if headUsed+len(rendered[i]) > headBudget {
			break
		}
		headParts = append(headParts, rendered[i])
		headUsed += len(rendered[i])
	}

	var out strings.Builder
	for _, h := range headParts {
		out.WriteString(h)
	}
	if len(headParts) < tailStart {
		out.WriteString(marker)
	}
	for i := tailStart; i < len(rendered); i++ {
		out.WriteString(rendered[i])
	}
	return out.String()
}

// ParseAndValidateProposerResponse parses raw JSON from the proposer LLM and enforces all skill schema bounds.
func ParseAndValidateProposerResponse(raw string, input ProposerInput) (*ProposerOutput, error) {
	cleaned := stripMarkdownJSONFence(raw)
	if cleaned == "" {
		return nil, errors.New("proposer returned empty JSON response")
	}

	var out ProposerOutput
	if err := json.Unmarshal([]byte(cleaned), &out); err != nil {
		return nil, fmt.Errorf("failed to parse proposer JSON: %w", err)
	}

	out.Action = strings.ToLower(strings.TrimSpace(out.Action))
	out.Rationale = SanitizeRationale(out.Rationale, defaultMaxRationaleBytes)
	out.RevisesSkillID = strings.TrimSpace(out.RevisesSkillID)

	switch out.Action {
	case ActionNone:
		if out.Rationale == "" {
			out.Rationale = "no procedural skill update warranted"
		}
		out.RevisesSkillID = ""
		out.Skill = nil
		return &out, nil

	case ActionCreateSkill, ActionReviseSkill:
		if out.Skill == nil {
			return nil, fmt.Errorf("proposer action %q requires non-nil skill payload", out.Action)
		}
		if out.Rationale == "" {
			return nil, fmt.Errorf("proposer action %q requires non-empty rationale", out.Action)
		}
		if err := validateProposedSkillSpec(out.Skill); err != nil {
			return nil, err
		}
		if out.Action == ActionReviseSkill {
			expectedItemID := ""
			if input.HistoricalSkill != nil {
				expectedItemID = input.HistoricalSkill.ItemID
			} else if input.CurrentSkill != nil {
				expectedItemID = input.CurrentSkill.ItemID
			}
			if expectedItemID == "" {
				return nil, fmt.Errorf("proposer returned action %q without an active or historical skill target in group", out.Action)
			}
			if out.RevisesSkillID == "" {
				out.RevisesSkillID = expectedItemID
			}
			itemID, _, _, err := knowledge.ParseItemOrVersionRef(out.RevisesSkillID)
			if err != nil || !strings.HasPrefix(itemID, knowledge.PrefixSkill) {
				return nil, fmt.Errorf("invalid revises_skill_id %q", out.RevisesSkillID)
			}
			if itemID != expectedItemID {
				return nil, fmt.Errorf("revises_skill_id %q does not match group skill %q", itemID, expectedItemID)
			}
			out.RevisesSkillID = itemID
		} else {
			out.RevisesSkillID = ""
		}
		return &out, nil

	default:
		return nil, fmt.Errorf("unsupported proposer action %q", out.Action)
	}
}

func stripMarkdownJSONFence(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if !strings.HasPrefix(trimmed, "```") {
		return trimmed
	}
	lines := strings.Split(trimmed, "\n")
	if len(lines) >= 2 && strings.HasPrefix(strings.TrimSpace(lines[0]), "```") {
		lines = lines[1:]
	}
	if len(lines) >= 1 && strings.TrimSpace(lines[len(lines)-1]) == "```" {
		lines = lines[:len(lines)-1]
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

func validateProposedSkillSpec(spec *ProposedSkillSpec) error {
	if spec == nil {
		return errors.New("skill spec cannot be nil")
	}
	name := strings.TrimSpace(RedactSecrets(spec.Name))
	if !isValidSkillName(name) {
		return fmt.Errorf("invalid skill name %q: must match ^[a-z0-9_]{1,64}$", spec.Name)
	}
	spec.Name = name

	desc := strings.TrimSpace(RedactSecrets(spec.Description))
	if desc == "" {
		return errors.New("skill description cannot be empty")
	}
	if utf8.RuneCountInString(desc) > 500 {
		return fmt.Errorf("skill description exceeds 500 characters (got %d)", utf8.RuneCountInString(desc))
	}
	spec.Description = desc

	triggers := make([]string, 0, len(spec.Triggers))
	for _, raw := range spec.Triggers {
		t := strings.TrimSpace(RedactSecrets(raw))
		if t == "" {
			continue
		}
		if utf8.RuneCountInString(t) > 100 {
			return fmt.Errorf("skill trigger %q exceeds 100 characters", t)
		}
		triggers = append(triggers, t)
	}
	if len(triggers) == 0 {
		return errors.New("skill triggers cannot be empty")
	}
	if len(triggers) > 20 {
		return fmt.Errorf("too many skill triggers: max 20, got %d", len(triggers))
	}
	spec.Triggers = triggers

	tags := make([]string, 0, len(spec.Tags))
	for _, raw := range spec.Tags {
		tg := strings.TrimSpace(RedactSecrets(raw))
		if tg == "" {
			continue
		}
		if utf8.RuneCountInString(tg) > 50 {
			return fmt.Errorf("skill tag %q exceeds 50 characters", tg)
		}
		tags = append(tags, tg)
	}
	if len(tags) == 0 {
		return errors.New("skill tags cannot be empty")
	}
	if len(tags) > 10 {
		return fmt.Errorf("too many skill tags: max 10, got %d", len(tags))
	}
	spec.Tags = tags

	instr := strings.TrimSpace(RedactSecrets(spec.InstructionsMarkdown))
	if instr == "" {
		return errors.New("skill instructions_markdown cannot be empty")
	}
	if len(instr) > 24*1024 {
		return fmt.Errorf("skill instructions_markdown exceeds 24KiB (got %d bytes)", len(instr))
	}
	spec.InstructionsMarkdown = instr
	return nil
}

func isValidSkillName(name string) bool {
	if len(name) == 0 || len(name) > 64 {
		return false
	}
	for _, r := range name {
		if (r < 'a' || r > 'z') && (r < '0' || r > '9') && r != '_' {
			return false
		}
	}
	return true
}
