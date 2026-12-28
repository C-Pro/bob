package fsm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"strings"
	"time"
	"unicode/utf8"

	"bob/internal/config"
	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
)

const (
	maxProbeStepArgsBytes   = 512
	maxProbeStepOutputBytes = 1024
	maxProbePrevStateBytes  = 8192
	maxProbePromptBytes     = 32768
	maxProbeCompletionToks  = 8192
	maxCompactedStateBytes  = 32768
)

var errMalformedCompactionJSON = errors.New("malformed compaction JSON")

// SystemOneControlConfig configures System-1 sidecar gating and fallback policies in the FSM.
type SystemOneControlConfig struct {
	CompactionEnabled        bool
	CompactionDeferThreshold float64 // 0 = use sidecar risk_threshold_5pct; < 0 = disable uncertainty deferral
	LoopGuardMode            string  // "off", "shadow", "warn", "hybrid", "enforce"
	LoopGuardStallThreshold  float64 // 0 = use sidecar risk_threshold_5pct; < 0 = disable semantic-stall intervention
	LoopGuardProbeAlways     bool
	LoopGuardAuditInterval   int // 0 = audit every four iterations
	FallbackOnError          bool
}

// CompactionConfig configures adaptive task trajectory compaction (SelfCompact) for the FSM tool loop.
type CompactionConfig struct {
	Enabled            bool
	MinIterations      int
	IntervalIterations int
	TailIterations     int
	SoftThresholdBytes int
	HardThresholdBytes int
	ProbeTimeout       time.Duration
	PressureOnly       bool
}

// DefaultCompactionConfig returns the standard SelfCompact configuration matching internal/config defaults.
func DefaultCompactionConfig() CompactionConfig {
	return CompactionConfig{
		Enabled:            true,
		MinIterations:      10,
		IntervalIterations: 3,
		TailIterations:     1,
		SoftThresholdBytes: 131072,
		HardThresholdBytes: 262144,
		ProbeTimeout:       config.DefaultCompactionProbeTimeout,
		PressureOnly:       true,
	}
}

func (c CompactionConfig) normalized() CompactionConfig {
	out := c
	if out.MinIterations <= 0 {
		out.MinIterations = 10
	}
	if out.IntervalIterations <= 0 {
		out.IntervalIterations = 3
	}
	if out.TailIterations < 0 {
		out.TailIterations = 1
	}
	if out.SoftThresholdBytes <= 0 {
		out.SoftThresholdBytes = 131072
	}
	if out.HardThresholdBytes <= 0 {
		out.HardThresholdBytes = 262144
	}
	if out.HardThresholdBytes < out.SoftThresholdBytes {
		out.HardThresholdBytes = out.SoftThresholdBytes
	}
	return out
}

// CompactionProbeInput encapsulates the run state and step history passed to a CompactionDecider.
type CompactionProbeInput struct {
	Run              *FSMRun
	Model            string
	TargetIter       int
	PreviousState    *CompactedTaskState
	StepsToCompact   []FSMStep
	TailSteps        []FSMStep
	OriginalUserGoal string
	ActiveBytes      int
	ActiveSkills     []string
	ActiveMemories   []string
	PromotedItems    []PromotedContextSummary
	OnRoute          func(attempt int, dec llm.RouteDecision)
}

// CompactionDecider evaluates the SelfCompact rubric and optionally produces a CompactedTaskState.
type CompactionDecider interface {
	DecideCompaction(ctx context.Context, input CompactionProbeInput) (*CompactionProbeResult, error)
}

// CompactionDeciderFunc adapts a function to the CompactionDecider interface.
type CompactionDeciderFunc func(ctx context.Context, input CompactionProbeInput) (*CompactionProbeResult, error)

// DecideCompaction calls f(ctx, input).
func (f CompactionDeciderFunc) DecideCompaction(ctx context.Context, input CompactionProbeInput) (*CompactionProbeResult, error) {
	return f(ctx, input)
}

type compactionTriggerMode int

const (
	compactionTriggerNone compactionTriggerMode = iota
	compactionTriggerProbeRubric
	compactionTriggerForceBackstop
)

// RenderCompactedStateMessage formats a CompactedTaskState as a structured system context message
// that replaces raw tool-call and tool-result messages for iterations 1..CompactedUpToIter.
func RenderCompactedStateMessage(state *CompactedTaskState) openai.ChatCompletionMessage {
	if state == nil {
		return openai.ChatCompletionMessage{
			Role: openai.ChatMessageRoleSystem,
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "[Compacted Task State v%d | Iterations 1..%d]\n", state.Version, state.CompactedUpToIter)
	if state.OriginalObjective != "" {
		fmt.Fprintf(&b, "Original Objective: %s\n", state.OriginalObjective)
	}
	if len(state.ImmutableConstraints) > 0 {
		b.WriteString("Immutable Constraints:\n")
		for _, c := range state.ImmutableConstraints {
			fmt.Fprintf(&b, "- %s\n", c)
		}
	}
	if len(state.VerifiedFindings) > 0 {
		b.WriteString("Verified Findings:\n")
		for _, f := range state.VerifiedFindings {
			if len(f.SourceStepIDs) > 0 {
				fmt.Fprintf(&b, "- %s [source_steps: %s]\n", f.Summary, strings.Join(f.SourceStepIDs, ", "))
			} else {
				fmt.Fprintf(&b, "- %s\n", f.Summary)
			}
		}
	}
	if len(state.DecisionsAndRejected) > 0 {
		b.WriteString("Decisions & Rejected Approaches:\n")
		for _, d := range state.DecisionsAndRejected {
			fmt.Fprintf(&b, "- %s\n", d)
		}
	}
	if state.CurrentSubgoal != "" {
		fmt.Fprintf(&b, "Current Subgoal: %s\n", state.CurrentSubgoal)
	}
	if len(state.NextIntendedActions) > 0 {
		b.WriteString("Next Intended Actions:\n")
		for _, a := range state.NextIntendedActions {
			fmt.Fprintf(&b, "- %s\n", a)
		}
	}
	if len(state.UnresolvedBlockers) > 0 {
		b.WriteString("Unresolved Blockers:\n")
		for _, u := range state.UnresolvedBlockers {
			fmt.Fprintf(&b, "- %s\n", u)
		}
	}
	if len(state.ProducedArtifacts) > 0 {
		b.WriteString("Produced Artifacts:\n")
		for _, p := range state.ProducedArtifacts {
			fmt.Fprintf(&b, "- %s\n", p)
		}
	}
	if len(state.ActiveSkillVersions) > 0 {
		fmt.Fprintf(&b, "Active Skills: %s\n", strings.Join(state.ActiveSkillVersions, ", "))
	}
	if len(state.ActiveMemoryVersions) > 0 {
		fmt.Fprintf(&b, "Active Memories: %s\n", strings.Join(state.ActiveMemoryVersions, ", "))
	}
	if len(state.CompactedStepIDs) > 0 {
		fmt.Fprintf(&b, "Compacted Steps: %s\n", strings.Join(state.CompactedStepIDs, ", "))
	}
	fmt.Fprintf(&b, "Note: Raw tool calls and observations for iterations 1..%d have been compacted into this structured state. Use recall_task_history if you need exact raw tool outputs from compacted steps.", state.CompactedUpToIter)

	return openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleSystem,
		Content: b.String(),
	}
}

func isStepFailure(s FSMStep) bool {
	if s.Status == StepStatusFailed || s.Status == StepStatusTimedOut || strings.TrimSpace(s.ErrorText) != "" {
		return true
	}
	decoded, _ := DecodeStoredToolResult(s.ResultJSON)
	content := strings.TrimSpace(decoded.Content)
	if content == "" {
		return false
	}
	if code := trajectory.ParseExitCode(content); code != nil && *code != 0 {
		return true
	}
	if strings.HasPrefix(content, "Error:") || strings.HasPrefix(content, "error:") {
		return true
	}
	var errObj struct {
		Error string `json:"error"`
	}
	if strings.HasPrefix(content, "{") && json.Unmarshal([]byte(content), &errObj) == nil && strings.TrimSpace(errObj.Error) != "" {
		return true
	}
	return false
}

// isStuckRepeatingFailure reports whether the last two iterations (currentIter-1 and currentIter)
// executed identical (ToolName, ArgsJSON) tool call sequences where at least one matching call failed in both iterations.
func isStuckRepeatingFailure(steps []FSMStep, currentIter int) bool {
	if currentIter < 2 {
		return false
	}
	var prevSteps, currSteps []FSMStep
	for _, s := range steps {
		switch s.Iteration {
		case currentIter - 1:
			prevSteps = append(prevSteps, s)
		case currentIter:
			currSteps = append(currSteps, s)
		}
	}
	if len(prevSteps) == 0 || len(prevSteps) != len(currSteps) {
		return false
	}

	matchedFailure := false
	for i := range prevSteps {
		if prevSteps[i].ToolName != currSteps[i].ToolName {
			return false
		}
		if strings.TrimSpace(prevSteps[i].ArgsJSON) != strings.TrimSpace(currSteps[i].ArgsJSON) {
			return false
		}
		if isStepFailure(prevSteps[i]) && isStepFailure(currSteps[i]) {
			matchedFailure = true
		}
	}
	return matchedFailure
}

func evaluateCompactionTrigger(
	cfg CompactionConfig,
	currentIter int,
	prevCompactedIter int,
	activeBytes int,
	allSteps []FSMStep,
) (compactionTriggerMode, int) {
	if !cfg.Enabled {
		return compactionTriggerNone, 0
	}
	cfg = cfg.normalized()

	for _, s := range allSteps {
		if s.Iteration <= currentIter && !s.Status.IsTerminal() {
			return compactionTriggerNone, 0
		}
	}

	targetIter := currentIter - cfg.TailIterations
	if targetIter <= 0 || targetIter <= prevCompactedIter {
		return compactionTriggerNone, 0
	}

	hasCompactableSteps := false
	for _, s := range allSteps {
		if s.Iteration > prevCompactedIter && s.Iteration <= targetIter {
			hasCompactableSteps = true
			break
		}
	}
	if !hasCompactableSteps {
		return compactionTriggerNone, 0
	}

	if activeBytes >= cfg.HardThresholdBytes {
		return compactionTriggerForceBackstop, targetIter
	}

	if currentIter < cfg.MinIterations || isStuckRepeatingFailure(allSteps, currentIter) {
		return compactionTriggerNone, 0
	}

	if activeBytes >= cfg.SoftThresholdBytes || (!cfg.PressureOnly && currentIter-prevCompactedIter >= cfg.IntervalIterations) {
		return compactionTriggerProbeRubric, targetIter
	}

	return compactionTriggerNone, 0
}

func extractOriginalObjective(messages []openai.ChatCompletionMessage) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != openai.ChatMessageRoleUser {
			continue
		}
		trimmed := strings.TrimSpace(messages[i].Content)
		if trimmed == "" || strings.HasPrefix(trimmed, LoopGuardAdvisoryPrefix) || trimmed == SynthesisPrompt {
			continue
		}
		return messages[i].Content
	}
	return ""
}

func extractActiveKnowledgeVersions(steps []FSMStep, prev *CompactedTaskState) (skills []string, memories []string) {
	seenSkills := make(map[string]bool)
	seenMemories := make(map[string]bool)
	if prev != nil {
		for _, v := range prev.ActiveSkillVersions {
			if v != "" && !seenSkills[v] {
				seenSkills[v] = true
				skills = append(skills, v)
			}
		}
		for _, v := range prev.ActiveMemoryVersions {
			if v != "" && !seenMemories[v] {
				seenMemories[v] = true
				memories = append(memories, v)
			}
		}
	}

	for _, s := range steps {
		if s.Status != StepStatusCompleted {
			continue
		}
		if s.ToolName != "load_skill" && s.ToolName != "load_memory" {
			continue
		}
		decoded, _ := DecodeStoredToolResult(s.ResultJSON)
		var payload struct {
			VersionID string `json:"version_id"`
		}
		if json.Unmarshal([]byte(decoded.Content), &payload) != nil || payload.VersionID == "" {
			continue
		}
		if s.ToolName == "load_skill" && !seenSkills[payload.VersionID] {
			seenSkills[payload.VersionID] = true
			skills = append(skills, payload.VersionID)
		}
		if s.ToolName == "load_memory" && !seenMemories[payload.VersionID] {
			seenMemories[payload.VersionID] = true
			memories = append(memories, payload.VersionID)
		}
	}
	return skills, memories
}

func collectCompactedStepIDs(prev *CompactedTaskState, stepsToCompact []FSMStep) []string {
	seen := make(map[string]bool)
	var out []string
	if prev != nil {
		for _, id := range prev.CompactedStepIDs {
			if id != "" && !seen[id] {
				seen[id] = true
				out = append(out, id)
			}
		}
	}
	for _, s := range stepsToCompact {
		if s.ID != "" && !seen[s.ID] {
			seen[s.ID] = true
			out = append(out, s.ID)
		}
	}
	return out
}

func resolveVerifiedFindingProvenance(state *CompactedTaskState, input CompactionProbeInput) error {
	allowed := make(map[string]bool)
	if input.PreviousState != nil {
		for _, id := range input.PreviousState.CompactedStepIDs {
			allowed[id] = true
		}
	}
	for _, step := range input.StepsToCompact {
		if step.Status == StepStatusCompleted || step.Status == StepStatusFailed || step.Status == StepStatusTimedOut {
			if !isBlockedLoopStep(step) {
				allowed[step.ID] = true
			}
		}
	}
	resolved := make([]VerifiedFinding, 0, len(state.VerifiedFindings))
	for index, finding := range state.VerifiedFindings {
		if len(finding.SourceStepIDs) > 0 {
			for _, id := range finding.SourceStepIDs {
				if !allowed[id] {
					return fmt.Errorf("verified finding %q has invalid source_step_id %q", finding.Summary, id)
				}
			}
			resolved = append(resolved, finding)
			continue
		}
		if !state.bareFindingIndices[index] {
			resolved = append(resolved, finding)
			continue
		}
		summary := strings.TrimSpace(finding.Summary)
		if summary == "" {
			continue
		}
		fromPrevious := false
		if input.PreviousState != nil {
			for _, previous := range input.PreviousState.VerifiedFindings {
				if previous.Summary == summary && len(previous.SourceStepIDs) > 0 {
					valid := true
					for _, id := range previous.SourceStepIDs {
						valid = valid && allowed[id]
					}
					if valid {
						finding.SourceStepIDs = append([]string(nil), previous.SourceStepIDs...)
						fromPrevious = true
						break
					}
				}
			}
		}
		if len(finding.SourceStepIDs) == 0 {
			for _, step := range input.StepsToCompact {
				if !allowed[step.ID] {
					continue
				}
				observed := storedResultForProbe(step.ResultJSON)
				if observed != "" && strings.Contains(strings.ToLower(observed), strings.ToLower(summary)) {
					finding.SourceStepIDs = append(finding.SourceStepIDs, step.ID)
				}
			}
		}
		if len(finding.SourceStepIDs) == 1 || fromPrevious {
			resolved = append(resolved, finding)
		}
	}
	state.VerifiedFindings = resolved
	return nil
}

func summarizeStepForState(s FSMStep) string {
	decoded, _ := DecodeStoredToolResult(s.ResultJSON)
	snippet := strings.TrimSpace(decoded.Content)
	if snippet == "" && s.ErrorText != "" {
		snippet = s.ErrorText
	}
	snippet = strings.Join(strings.Fields(snippet), " ")
	if len(snippet) > 240 {
		snippet = truncateUTF8Bytes(snippet, 240-3) + "..."
	}
	if snippet == "" {
		return fmt.Sprintf("Iter %d %s (%s)", s.Iteration, s.ToolName, s.Status)
	}
	return fmt.Sprintf("Iter %d %s (%s): %s", s.Iteration, s.ToolName, s.Status, snippet)
}

func buildDeterministicCompactedState(input CompactionProbeInput, verdict string) *CompactedTaskState {
	prevVer := 0
	var constraints, decisions, nextActions, blockers, artifacts []string
	var findings []VerifiedFinding
	objective := input.OriginalUserGoal
	subgoal := ""

	if input.PreviousState != nil {
		prevVer = input.PreviousState.Version
		if objective == "" {
			objective = input.PreviousState.OriginalObjective
		}
		subgoal = strings.TrimSpace(input.PreviousState.CurrentSubgoal)
		constraints = append(constraints, input.PreviousState.ImmutableConstraints...)
		findings = append(findings, input.PreviousState.VerifiedFindings...)
		decisions = append(decisions, input.PreviousState.DecisionsAndRejected...)
		nextActions = append(nextActions, input.PreviousState.NextIntendedActions...)
		blockers = append(blockers, input.PreviousState.UnresolvedBlockers...)
		artifacts = append(artifacts, input.PreviousState.ProducedArtifacts...)
	}

	if len(input.StepsToCompact) <= 8 {
		for _, s := range input.StepsToCompact {
			findings = append(findings, VerifiedFinding{
				Summary:       summarizeStepForState(s),
				SourceStepIDs: []string{s.ID},
			})
		}
	} else {
		var batchIDs []string
		firstIter := input.StepsToCompact[0].Iteration
		lastIter := input.StepsToCompact[len(input.StepsToCompact)-1].Iteration
		for _, s := range input.StepsToCompact {
			if s.ID != "" {
				batchIDs = append(batchIDs, s.ID)
			}
		}
		findings = append(findings, VerifiedFinding{
			Summary:       fmt.Sprintf("Consolidated %d tool steps from iterations %d..%d (last: %s)", len(input.StepsToCompact), firstIter, lastIter, summarizeStepForState(input.StepsToCompact[len(input.StepsToCompact)-1])),
			SourceStepIDs: batchIDs,
		})
	}

	if subgoal == "" {
		subgoal = fmt.Sprintf("Continue task execution after compacting iterations 1..%d", input.TargetIter)
		if len(input.TailSteps) > 0 {
			lastTail := input.TailSteps[len(input.TailSteps)-1]
			subgoal = fmt.Sprintf("Evaluate results from iteration %d (%s) and proceed toward objective", lastTail.Iteration, lastTail.ToolName)
		}
	}

	return &CompactedTaskState{
		Version:              prevVer + 1,
		ParentVersion:        prevVer,
		RunID:                input.Run.ID,
		CompactedUpToIter:    input.TargetIter,
		CompactedStepIDs:     collectCompactedStepIDs(input.PreviousState, input.StepsToCompact),
		OriginalObjective:    objective,
		ImmutableConstraints: constraints,
		VerifiedFindings:     findings,
		DecisionsAndRejected: decisions,
		CurrentSubgoal:       subgoal,
		NextIntendedActions:  nextActions,
		UnresolvedBlockers:   blockers,
		ProducedArtifacts:    artifacts,
		ActiveSkillVersions:  input.ActiveSkills,
		ActiveMemoryVersions: input.ActiveMemories,
		RubricVerdict:        verdict,
		Model:                input.Model,
		InputBytes:           input.ActiveBytes,
	}
}

const selfCompactRubricSystemPrompt = `You are a task trajectory compaction controller (SelfCompact).
Evaluate whether the agent's intermediate tool iterations up to the candidate boundary should be compacted into a Structured Task State.

COMPACT CRITERIA (should_compact = true):
1. A subtask has completed and its result is verified.
2. A search or investigation has converged on durable findings.
3. An earlier plan or failed approach is no longer active.
4. Large or repeated tool outputs can be distilled into a compact working state without losing actionable details.

DO-NOT-COMPACT CRITERIA (should_compact = false):
1. The agent is midway through an unresolved derivation or multi-step verification that requires exact raw intermediate lines.
2. The candidate steps have not yet reached a coherent checkpoint.
3. The agent is repeating identical failing calls.

For each item in "verified_findings", "source_step_ids" MUST cite the exact short StepID aliases (e.g. "S1", "S2") listed in the prompt. Do not abbreviate, invent, or cite compaction snapshot IDs or tail step references.
Items listed under "Promoted Context Pinned Verbatim in Uncompressible Prefix" are preserved verbatim outside compaction; do NOT repeat, paraphrase, or summarize their contents in the compacted state.

Respond ONLY with valid JSON matching this schema:
{
  "should_compact": true,
  "reason": "concise justification",
  "state": {
    "original_objective": "string",
    "immutable_constraints": ["string"],
    "verified_findings": [{"summary": "string", "source_step_ids": ["S1"]}],
    "decisions_and_rejected": ["string"],
    "current_subgoal": "string",
    "next_intended_actions": ["string"],
    "unresolved_blockers": ["string"],
    "produced_artifacts": ["string"]
  }
}`

const selfCompactSummarizerSystemPrompt = `You are evaluating Stage 2 of the SelfCompact trajectory summarizer for an autonomous tool-using agent.
A calibrated compaction gate has ALREADY approved compacting the candidate iterations into a durable task state snapshot.
Distill ONLY verified facts, constraints, decisions/rejected paths, exact artifact paths, current subgoal, next intended actions, and unresolved blockers strictly grounded in the candidate steps and prior compacted state. Do not invent outcomes or claim unverified checks passed.
Items listed under "Promoted Context Pinned Verbatim in Uncompressible Prefix" are preserved verbatim outside compaction; do NOT repeat, paraphrase, or summarize their contents in the compacted state.
For each item in "verified_findings", "source_step_ids" MUST cite the exact short StepID aliases (e.g. "S1", "S2") listed in the prompt. Do not abbreviate, invent, or cite compaction snapshot IDs or tail step references.

Respond ONLY with valid JSON matching this schema:
{
  "should_compact": true,
  "reason": "concise summary",
  "state": {
    "original_objective": "string",
    "immutable_constraints": ["string"],
    "verified_findings": [{"summary": "string", "source_step_ids": ["S1"]}],
    "decisions_and_rejected": ["string"],
    "current_subgoal": "string",
    "next_intended_actions": ["string"],
    "unresolved_blockers": ["string"],
    "produced_artifacts": ["string"]
  }
}`

type compactionStepAliases struct {
	idToAlias map[string]string
	aliasToID map[string]string
}

func isEligibleCompactionSourceStep(step FSMStep) bool {
	if step.ID == "" {
		return false
	}
	if step.Status != StepStatusCompleted && step.Status != StepStatusFailed && step.Status != StepStatusTimedOut {
		return false
	}
	return !isBlockedLoopStep(step)
}

func buildCompactionStepAliases(input CompactionProbeInput) compactionStepAliases {
	aliases := compactionStepAliases{
		idToAlias: make(map[string]string),
		aliasToID: make(map[string]string),
	}
	register := func(stepID string) {
		if stepID == "" {
			return
		}
		if _, exists := aliases.idToAlias[stepID]; exists {
			return
		}
		alias := fmt.Sprintf("S%d", len(aliases.idToAlias)+1)
		aliases.idToAlias[stepID] = alias
		aliases.aliasToID[alias] = stepID
	}

	if input.PreviousState != nil {
		for _, id := range input.PreviousState.CompactedStepIDs {
			register(id)
		}
	}
	for _, step := range input.StepsToCompact {
		if isEligibleCompactionSourceStep(step) {
			register(step.ID)
		}
	}
	return aliases
}

func (a compactionStepAliases) formatStepID(stepID string) string {
	if alias, ok := a.idToAlias[stepID]; ok {
		return alias
	}
	return "ineligible"
}

func (a compactionStepAliases) resolve(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	if canonical, ok := a.aliasToID[trimmed]; ok {
		return canonical
	}
	if canonical, ok := a.aliasToID[strings.ToUpper(trimmed)]; ok {
		return canonical
	}
	return trimmed
}

func (a compactionStepAliases) clonePreviousStateWithAliases(prev *CompactedTaskState) *CompactedTaskState {
	if prev == nil {
		return nil
	}
	cloned := *prev
	cloned.ID = ""

	if len(prev.CompactedStepIDs) > 0 {
		cloned.CompactedStepIDs = make([]string, 0, len(prev.CompactedStepIDs))
		for _, id := range prev.CompactedStepIDs {
			if alias, ok := a.idToAlias[id]; ok {
				cloned.CompactedStepIDs = append(cloned.CompactedStepIDs, alias)
			} else if id != "" {
				cloned.CompactedStepIDs = append(cloned.CompactedStepIDs, id)
			}
		}
	}

	if len(prev.VerifiedFindings) > 0 {
		cloned.VerifiedFindings = make([]VerifiedFinding, len(prev.VerifiedFindings))
		for i, f := range prev.VerifiedFindings {
			copiedIDs := make([]string, 0, len(f.SourceStepIDs))
			for _, id := range f.SourceStepIDs {
				if alias, ok := a.idToAlias[id]; ok {
					copiedIDs = append(copiedIDs, alias)
				} else if id != "" {
					copiedIDs = append(copiedIDs, id)
				}
			}
			cloned.VerifiedFindings[i] = VerifiedFinding{
				Summary:       f.Summary,
				SourceStepIDs: copiedIDs,
			}
		}
	}
	return &cloned
}

func (a compactionStepAliases) remapStateSourceStepIDs(state *CompactedTaskState) {
	if state == nil || len(state.VerifiedFindings) == 0 {
		return
	}
	for i := range state.VerifiedFindings {
		rawIDs := state.VerifiedFindings[i].SourceStepIDs
		if len(rawIDs) == 0 {
			continue
		}
		seen := make(map[string]bool, len(rawIDs))
		resolved := make([]string, 0, len(rawIDs))
		for _, raw := range rawIDs {
			id := a.resolve(raw)
			if id == "" || seen[id] {
				continue
			}
			seen[id] = true
			resolved = append(resolved, id)
		}
		state.VerifiedFindings[i].SourceStepIDs = resolved
	}
}

type llmCompactionDecider struct {
	client       LLMClient
	probeTimeout time.Duration
}

func (d *llmCompactionDecider) DecideCompaction(ctx context.Context, input CompactionProbeInput) (*CompactionProbeResult, error) {
	probeCtx, cancel := newCompactionProbeContext(ctx, d.probeTimeout)
	defer cancel()
	return runCompactionLLMQuery(probeCtx, d.client, selfCompactRubricSystemPrompt, input)
}

func newCompactionProbeContext(ctx context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	if timeout <= 0 {
		timeout = config.DefaultCompactionProbeTimeout
	}
	return context.WithTimeout(ctx, timeout)
}

func runCompactionLLMQuery(ctx context.Context, client LLMClient, systemPrompt string, input CompactionProbeInput) (*CompactionProbeResult, error) {
	if client == nil {
		return nil, fmt.Errorf("llm client is not configured for compaction decider")
	}

	userPrompt, aliases := renderFullCompactionPromptWithAliases(input)

	req := openai.ChatCompletionRequest{
		Model:               input.Model,
		MaxCompletionTokens: maxProbeCompletionToks,
		ReasoningEffort:     "none",
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleSystem,
				Content: systemPrompt,
			},
			{
				Role:    openai.ChatMessageRoleUser,
				Content: userPrompt,
			},
		},
	}

	callCompaction := func(callCtx context.Context, attempt int, r openai.ChatCompletionRequest) (*openai.ChatCompletionResponse, error) {
		if routed, ok := client.(llm.RoutedClient); ok {
			pinnedDeployment := ""
			if input.Run != nil {
				pinnedDeployment = input.Run.DeploymentID
			}
			resp, dec, err := routed.CreateRoutedChatCompletion(callCtx, r, llm.RouteRequest{
				RequestedTier:      llm.TierPrimary,
				ActiveTier:         llm.TierPrimary,
				TargetTier:         llm.TierPrimary,
				Phase:              "compaction",
				Reason:             "compaction_pinned_tier1",
				IsCompaction:       true,
				PinnedDeploymentID: pinnedDeployment,
			})
			if input.OnRoute != nil {
				input.OnRoute(attempt, dec)
			}
			return resp, err
		}
		return client.CreateChatCompletion(callCtx, r)
	}

	resp, err := callCompaction(ctx, 1, req)
	if err != nil && isUnsupportedReasoningEffortError(err) {
		slog.Debug("compaction backend rejected reasoning_effort=none; retrying without reasoning_effort", "model", input.Model, "error", err)
		req.ReasoningEffort = ""
		resp, err = callCompaction(llm.WithSkipReasoningBudget(ctx), 2, req)
	}
	if err != nil {
		return nil, err
	}
	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("compaction probe returned empty choices")
	}
	finishReason := resp.Choices[0].FinishReason
	if finishReason == openai.FinishReasonLength {
		slog.Warn("compaction probe output was truncated", "finish_reason", finishReason, "max_completion_tokens", maxProbeCompletionToks)
	}

	raw := strings.TrimSpace(resp.Choices[0].Message.Content)
	if len(raw) > maxCompactedStateBytes*2 {
		return nil, fmt.Errorf("compaction probe response (%d bytes) exceeds maximum allowed size", len(raw))
	}
	raw = stripMarkdownJSONFence(raw)

	var result CompactionProbeResult
	if err := json.Unmarshal([]byte(raw), &result); err != nil {
		return nil, fmt.Errorf("%w (finish_reason=%s, raw_preview=%.512q): %w", errMalformedCompactionJSON, finishReason, raw, err)
	}
	if result.State != nil {
		aliases.remapStateSourceStepIDs(result.State)
	}
	return &result, nil
}

func isUnsupportedReasoningEffortError(err error) bool {
	if err == nil {
		return false
	}
	var apiErr *openai.APIError
	if errors.As(err, &apiErr) && (apiErr.HTTPStatusCode == 400 || apiErr.HTTPStatusCode == 422) {
		if apiErr.Param != nil && strings.EqualFold(strings.TrimSpace(*apiErr.Param), "reasoning_effort") {
			return true
		}
		if strings.Contains(strings.ToLower(apiErr.Message), "reasoning_effort") {
			return true
		}
	}
	msg := strings.ToLower(err.Error())
	if !strings.Contains(msg, "reasoning_effort") {
		return false
	}
	for _, marker := range []string{"400", "422", "unsupported", "unknown", "unrecognized", "invalid", "not allowed", "unexpected", "extra inputs"} {
		if strings.Contains(msg, marker) {
			return true
		}
	}
	return false
}

func renderFullCompactionPromptWithAliases(input CompactionProbeInput) (string, compactionStepAliases) {
	aliases := buildCompactionStepAliases(input)

	var b strings.Builder
	fmt.Fprintf(&b, "Run ID: %s\n", input.Run.ID)
	fmt.Fprintf(&b, "Candidate Compaction Boundary: Iterations 1..%d (Current Run Iteration: %d)\n", input.TargetIter, input.Run.Iteration)
	goal := input.OriginalUserGoal
	if len(goal) > 2048 {
		goal = truncateUTF8Bytes(goal, 2048-15) + "...[truncated]"
	}
	fmt.Fprintf(&b, "Original Objective: %s\n\n", goal)

	if aliasedPrev := aliases.clonePreviousStateWithAliases(input.PreviousState); aliasedPrev != nil {
		prevJSON, _ := json.Marshal(aliasedPrev)
		prevStr := string(prevJSON)
		if len(prevStr) > maxProbePrevStateBytes {
			prevStr = truncateUTF8Bytes(prevStr, maxProbePrevStateBytes-15) + "...[truncated]"
		}
		fmt.Fprintf(&b, "Previous Compacted State (v%d, up to iter %d):\n%s\n\n", input.PreviousState.Version, input.PreviousState.CompactedUpToIter, prevStr)
	}

	if len(input.PromotedItems) > 0 {
		b.WriteString("Promoted Context Pinned Verbatim in Uncompressible Prefix (DO NOT duplicate or re-summarize in compacted state):\n")
		for _, item := range input.PromotedItems {
			fmt.Fprintf(&b, "- [%s] %s\n", item.Kind, item.Label)
		}
		b.WriteByte('\n')
	}

	b.WriteString("Candidate Steps to Compact:\n")
	for _, s := range input.StepsToCompact {
		args := strings.TrimSpace(s.ArgsJSON)
		if len(args) > maxProbeStepArgsBytes {
			args = truncateUTF8Bytes(args, maxProbeStepArgsBytes-23) + "...[truncated for probe]"
		}
		decoded, _ := DecodeStoredToolResult(s.ResultJSON)
		obs := strings.TrimSpace(decoded.Content)
		if obs == "" && s.ErrorText != "" {
			obs = s.ErrorText
		}
		if len(obs) > maxProbeStepOutputBytes {
			obs = truncateUTF8Bytes(obs, maxProbeStepOutputBytes-23) + "...[truncated for probe]"
		}
		fmt.Fprintf(&b, "- StepID=%s Iter=%d Tool=%s Status=%s Args=%s\n  Output: %s\n", aliases.formatStepID(s.ID), s.Iteration, s.ToolName, s.Status, args, obs)
		if b.Len() >= maxProbePromptBytes {
			b.WriteString("...[additional candidate steps truncated for probe budget]\n")
			break
		}
	}

	if len(input.TailSteps) > 0 && b.Len() < maxProbePromptBytes {
		b.WriteString("\nRetained Raw Tail Steps (not compacted in this pass):\n")
		for idx, s := range input.TailSteps {
			fmt.Fprintf(&b, "- TailRef=T%d Iter=%d Tool=%s Status=%s\n", idx+1, s.Iteration, s.ToolName, s.Status)
		}
	}

	userPrompt := b.String()
	if len(userPrompt) > maxProbePromptBytes {
		userPrompt = truncateUTF8Bytes(userPrompt, maxProbePromptBytes-16) + "\n...[truncated]"
	}
	return userPrompt, aliases
}

type systemOneCompactionDecider struct {
	s1Client        SystemOneDecisionClient
	llmClient       LLMClient
	fallbackDecider CompactionDecider
	cfg             SystemOneControlConfig
	probeTimeout    time.Duration
}

func (d *systemOneCompactionDecider) DecideCompaction(ctx context.Context, input CompactionProbeInput) (*CompactionProbeResult, error) {
	if d == nil || d.s1Client == nil {
		if d != nil && d.fallbackDecider != nil {
			return d.fallbackDecider.DecideCompaction(ctx, input)
		}
		return nil, fmt.Errorf("system1 client is not configured for compaction decider")
	}

	fallback := d.fallbackDecider
	if fallback == nil {
		fallback = &llmCompactionDecider{client: d.llmClient, probeTimeout: d.probeTimeout}
	}

	rendered := RenderSystemOneCompactionState(input)
	probeStart := time.Now()
	entry, resp, s1Err := d.s1Client.DecideCompaction(ctx, rendered.Text, llm.SystemOneCalibratedSeqLen)
	s1LatencyMs := time.Since(probeStart).Milliseconds()
	if resp != nil && resp.Latency > 0 {
		s1LatencyMs = resp.Latency.Milliseconds()
	}

	var telemetry *trajectory.SystemOneDecisionPayload
	if s1Err != nil {
		telemetry = &trajectory.SystemOneDecisionPayload{
			Task:          llm.SystemOneTaskCompaction,
			Truncated:     rendered.Truncated,
			LatencyMs:     s1LatencyMs,
			AppliedAction: "probe_error",
			FallbackUsed:  d.cfg.FallbackOnError,
			Error:         s1Err.Error(),
		}
		applySystemOneRenderTelemetry(telemetry, rendered)
		return d.handleGateError(ctx, input, fallback, telemetry, s1Err)
	}

	respProtocol := ""
	if resp != nil {
		respProtocol = resp.Protocol
	}
	telemetry = buildSystemOneDecisionTelemetry(llm.SystemOneTaskCompaction, entry, resp, s1LatencyMs, rendered)
	if err := validateCompactionCalibrationForProtocol(respProtocol, entry, d.cfg.CompactionDeferThreshold); err != nil {
		telemetry.AppliedAction = "calibration_error"
		telemetry.FallbackUsed = d.cfg.FallbackOnError
		telemetry.Error = err.Error()
		return d.handleGateError(ctx, input, fallback, telemetry, err)
	}

	effectiveDefer := resolveEffectiveDeferThreshold(entry, d.cfg.CompactionDeferThreshold)
	maxProb := entry.MaxProbability()
	compactProb := -1.0
	for _, score := range entry.Scores {
		if score.ID == "compact" {
			compactProb = score.Probability
			break
		}
	}
	isProviderCalibrated := respProtocol == config.SystemOneProtocolJev
	balancedThreshold := 1.0
	if entry.Calibration.BalancedThreshold != nil {
		balancedThreshold = *entry.Calibration.BalancedThreshold
	}
	selectivePolicy := entry.Calibration.SelectivePolicy
	var shouldDefer bool
	if isProviderCalibrated {
		shouldDefer = effectiveDefer > 0 && maxProb < effectiveDefer
	} else {
		if selectivePolicy && effectiveDefer > 0 && compactProb >= 0 && compactProb < effectiveDefer {
			telemetry.AppliedAction = "system1_skip"
			return &CompactionProbeResult{ShouldCompact: false,
				Reason:         fmt.Sprintf("system1_selective_skip (p_compact=%.4f < skip_threshold=%.4f)", compactProb, effectiveDefer),
				DecisionSource: "system1_skip", SystemOneLatencyMs: s1LatencyMs, DecisionTelemetry: telemetry}, nil
		}
		shouldDefer = effectiveDefer > 0 && compactProb >= 0 && compactProb < balancedThreshold
	}
	if shouldDefer {
		telemetry.DeferReason = fmt.Sprintf("max_prob=%.4f < defer_threshold=%.4f", maxProb, effectiveDefer)
		telemetry.AppliedAction = "defer_to_system2"
		sumStart := time.Now()
		res, fbErr := fallback.DecideCompaction(ctx, input)
		sumLatencyMs := time.Since(sumStart).Milliseconds()
		if fbErr != nil {
			telemetry.Error = fbErr.Error()
			return &CompactionProbeResult{
				DecisionSource:     "system2_defer",
				SystemOneLatencyMs: s1LatencyMs,
				DecisionTelemetry:  telemetry,
			}, fbErr
		}
		if res == nil {
			res = &CompactionProbeResult{}
		}
		res.DecisionSource = "system2_defer"
		res.SystemOneLatencyMs = s1LatencyMs
		res.SummarizerLatencyMs = sumLatencyMs
		res.DecisionTelemetry = telemetry
		return res, nil
	}

	if isProviderCalibrated {
		if compactProb < 0 {
			err := errors.New("jev compaction response missing compact probability")
			telemetry.AppliedAction = "probe_error"
			telemetry.FallbackUsed = d.cfg.FallbackOnError
			telemetry.Error = err.Error()
			return d.handleGateError(ctx, input, fallback, telemetry, err)
		}
		if compactProb < 0.5 {
			telemetry.AppliedAction = "skip"
			return &CompactionProbeResult{
				ShouldCompact:      false,
				Reason:             fmt.Sprintf("system1_provider_skip (p_compact=%.4f < 0.5000)", compactProb),
				DecisionSource:     "system1_skip",
				SystemOneLatencyMs: s1LatencyMs,
				DecisionTelemetry:  telemetry,
			}, nil
		}
	} else {
		if entry.Choice == "skip" && (!selectivePolicy || compactProb < effectiveDefer) {
			telemetry.AppliedAction = "skip"
			return &CompactionProbeResult{
				ShouldCompact:      false,
				Reason:             fmt.Sprintf("system1_calibrated_skip (p=%.4f)", maxProb),
				DecisionSource:     "system1_skip",
				SystemOneLatencyMs: s1LatencyMs,
				DecisionTelemetry:  telemetry,
			}, nil
		}

		if entry.Choice != "compact" {
			err := fmt.Errorf("unexpected bob-s1 compaction choice %q", entry.Choice)
			telemetry.AppliedAction = "probe_error"
			telemetry.FallbackUsed = d.cfg.FallbackOnError
			telemetry.Error = err.Error()
			return d.handleGateError(ctx, input, fallback, telemetry, err)
		}
	}

	sumStart := time.Now()
	sumCtx, cancel := newCompactionProbeContext(ctx, d.probeTimeout)
	defer cancel()
	sumRes, sumErr := runCompactionLLMQuery(sumCtx, d.llmClient, selfCompactSummarizerSystemPrompt, input)
	if errors.Is(sumErr, errMalformedCompactionJSON) && sumCtx.Err() == nil {
		sumRes, sumErr = runCompactionLLMQuery(sumCtx, d.llmClient,
			selfCompactSummarizerSystemPrompt+"\nYour previous response was malformed JSON. Repair it and return only valid JSON matching the schema.", input)
	}
	sumLatencyMs := time.Since(sumStart).Milliseconds()
	if sumErr != nil {
		telemetry.AppliedAction = "probe_error"
		telemetry.Error = fmt.Sprintf("stage2_summarizer_error: %v", sumErr)
		return &CompactionProbeResult{
			DecisionSource:      "system1_gate_system2_summarizer",
			SystemOneLatencyMs:  s1LatencyMs,
			SummarizerLatencyMs: sumLatencyMs,
			RequireNonNilState:  true,
			DecisionTelemetry:   telemetry,
		}, fmt.Errorf("stage2 compaction summarizer failed: %w", sumErr)
	}
	if sumRes == nil || sumRes.State == nil {
		err := fmt.Errorf("stage2 compaction summarizer returned nil state")
		telemetry.AppliedAction = "probe_error"
		telemetry.Error = err.Error()
		return &CompactionProbeResult{
			DecisionSource:      "system1_gate_system2_summarizer",
			SystemOneLatencyMs:  s1LatencyMs,
			SummarizerLatencyMs: sumLatencyMs,
			RequireNonNilState:  true,
			DecisionTelemetry:   telemetry,
		}, err
	}

	telemetry.AppliedAction = "compact"
	sumRes.ShouldCompact = true
	sumRes.DecisionSource = "system1_gate_system2_summarizer"
	sumRes.SystemOneLatencyMs = s1LatencyMs
	sumRes.SummarizerLatencyMs = sumLatencyMs
	sumRes.RequireNonNilState = true
	sumRes.DecisionTelemetry = telemetry
	return sumRes, nil
}

func (d *systemOneCompactionDecider) handleGateError(
	ctx context.Context,
	input CompactionProbeInput,
	fallback CompactionDecider,
	telemetry *trajectory.SystemOneDecisionPayload,
	gateErr error,
) (*CompactionProbeResult, error) {
	if !d.cfg.FallbackOnError || fallback == nil {
		return &CompactionProbeResult{
			ShouldCompact:      false,
			DecisionSource:     "system1_error",
			SystemOneLatencyMs: telemetry.LatencyMs,
			DecisionTelemetry:  telemetry,
		}, gateErr
	}
	fbStart := time.Now()
	res, fbErr := fallback.DecideCompaction(ctx, input)
	fbLatencyMs := time.Since(fbStart).Milliseconds()
	if fbErr != nil {
		telemetry.Error = fmt.Sprintf("%s; fallback_error: %v", telemetry.Error, fbErr)
		return &CompactionProbeResult{
			DecisionSource:     "system2_fallback",
			SystemOneLatencyMs: telemetry.LatencyMs,
			DecisionTelemetry:  telemetry,
		}, fbErr
	}
	if res == nil {
		res = &CompactionProbeResult{}
	}
	if res.ShouldCompact {
		telemetry.AppliedAction = "compact"
	} else {
		telemetry.AppliedAction = "skip"
	}
	res.DecisionSource = "system2_fallback"
	res.SystemOneLatencyMs = telemetry.LatencyMs
	res.SummarizerLatencyMs = fbLatencyMs
	res.DecisionTelemetry = telemetry
	return res, nil
}

func validateCompactionCalibration(entry *llm.DecisionResultEntry, configuredThreshold float64) error {
	return validateCompactionCalibrationForProtocol(llm.SystemOneProtocolV1, entry, configuredThreshold)
}

func validateCompactionCalibrationForProtocol(protocol string, entry *llm.DecisionResultEntry, configuredThreshold float64) error {
	if entry == nil {
		return fmt.Errorf("system1 compaction returned nil entry")
	}
	if !entry.Calibration.Applied {
		reason := ""
		if entry.Calibration.MismatchReason != nil {
			reason = *entry.Calibration.MismatchReason
		}
		return fmt.Errorf("bob-s1 compaction calibration was not applied (%s)", reason)
	}
	if protocol == config.SystemOneProtocolJev {
		if entry.ProbabilityKind != llm.SystemOneProbabilityKindProviderCalibrated {
			return fmt.Errorf("jev compaction probability_kind=%q, expected provider_calibrated", entry.ProbabilityKind)
		}
		return nil
	}
	if entry.ProbabilityKind != "calibrated_affine" {
		return fmt.Errorf("bob-s1 compaction probability_kind=%q, expected calibrated_affine", entry.ProbabilityKind)
	}
	if configuredThreshold == 0 && entry.Calibration.RiskThreshold5Pct == nil {
		return fmt.Errorf("bob-s1 compaction response missing calibration.risk_threshold_5pct")
	}
	return nil
}

func resolveEffectiveDeferThreshold(entry *llm.DecisionResultEntry, configuredThreshold float64) float64 {
	if math.IsNaN(configuredThreshold) || math.IsInf(configuredThreshold, 0) || configuredThreshold < 0 {
		return -1
	}
	if configuredThreshold > 0 {
		return configuredThreshold
	}
	if entry != nil && entry.ProbabilityKind == llm.SystemOneProbabilityKindProviderCalibrated {
		return -1
	}
	if entry != nil && entry.Calibration.RiskThreshold5Pct != nil {
		return *entry.Calibration.RiskThreshold5Pct
	}
	return -1
}

func buildSystemOneDecisionTelemetry(
	task string,
	entry *llm.DecisionResultEntry,
	resp *llm.DecisionResponse,
	fallbackLatencyMs int64,
	rendered SystemOneStateRenderResult,
) *trajectory.SystemOneDecisionPayload {
	p := &trajectory.SystemOneDecisionPayload{
		Task:      task,
		LatencyMs: fallbackLatencyMs,
	}
	applySystemOneRenderTelemetry(p, rendered)
	if resp != nil {
		if resp.Latency > 0 {
			p.LatencyMs = resp.Latency.Milliseconds()
		}
		if resp.Preparation.Truncated {
			p.Truncated = true
		}
	}
	if entry == nil {
		return p
	}
	p.Choice = entry.Choice
	p.ChoiceBasis = entry.ChoiceBasis
	p.CalibrationApplied = entry.Calibration.Applied
	if entry.Calibration.Profile != nil {
		p.CalibrationProfile = *entry.Calibration.Profile
	}
	if entry.Calibration.MismatchReason != nil {
		p.MismatchReason = *entry.Calibration.MismatchReason
	}
	p.PrefixTokens = entry.PrefixTokens
	if p.PrefixTokens == 0 && resp != nil && resp.Protocol == config.SystemOneProtocolJev && resp.PromptTokens > 0 {
		p.PrefixTokens = resp.PromptTokens
	}
	p.SuffixTokens = entry.SuffixTokens
	if entry.Truncated {
		p.Truncated = true
	}
	if len(entry.Scores) > 0 {
		p.Scores = make([]trajectory.SystemOneScoreEntry, len(entry.Scores))
		for i, s := range entry.Scores {
			p.Scores[i] = trajectory.SystemOneScoreEntry{
				ID:          s.ID,
				Logit:       s.Logit,
				Probability: s.Probability,
			}
		}
	}
	return p
}

func applySystemOneRenderTelemetry(p *trajectory.SystemOneDecisionPayload, rendered SystemOneStateRenderResult) {
	p.Truncated = p.Truncated || rendered.Truncated
	p.RetainedSteps = rendered.RetainedSteps
	p.OmittedSteps = rendered.OmittedSteps
	p.RetainedStepRange = append([]int(nil), rendered.RetainedStepRange...)
	p.OmittedSections = append([]string(nil), rendered.OmittedSections...)
	p.EssentialEvidencePresent = rendered.EssentialEvidencePresent
}

func stripMarkdownJSONFence(s string) string {
	trimmed := strings.TrimSpace(s)
	// If it contains a code fence anywhere (e.g. after a preamble), extract within the fence.
	if start := strings.Index(trimmed, "```"); start != -1 {
		rest := trimmed[start+3:]
		if nl := strings.IndexByte(rest, '\n'); nl != -1 {
			rest = rest[nl+1:]
		}
		if end := strings.LastIndex(rest, "```"); end != -1 {
			rest = rest[:end]
		}
		return strings.TrimSpace(rest)
	}
	// If it contains a raw JSON object with leading or trailing prose, extract the outer braces.
	if !strings.HasPrefix(trimmed, "{") {
		if start := strings.IndexByte(trimmed, '{'); start != -1 {
			if end := strings.LastIndexByte(trimmed, '}'); end != -1 && end > start {
				return strings.TrimSpace(trimmed[start : end+1])
			}
		}
	}
	return trimmed
}

func recordProbeSkipEvent(ctx context.Context, store *Store, runID string, iteration, prevVersion, prevCompactedIter int, model string, activeBytes int, reason string, meta ...CompactionEventMeta) error {
	var m CompactionEventMeta
	if len(meta) > 0 {
		m = meta[0]
	}
	ev, err := trajectory.MakeCompactionEvent(runID, runID, 1, iteration, "", trajectory.CompactionEventPayload{
		Version:             0,
		ParentVersion:       prevVersion,
		CompactedUpToIter:   prevCompactedIter,
		ShouldCompact:       false,
		RubricVerdict:       CompactionVerdictProbedSkip,
		Reason:              reason,
		Model:               model,
		InputBytes:          activeBytes,
		DecisionSource:      m.DecisionSource,
		SystemOneLatencyMs:  m.SystemOneLatencyMs,
		SummarizerLatencyMs: m.SummarizerLatencyMs,
	})
	if err != nil {
		return fmt.Errorf("failed to build probe skip event: %w", err)
	}
	if err := store.RecordEvent(ctx, ev); err != nil {
		return fmt.Errorf("failed to record probe skip event: %w", err)
	}
	return nil
}

func validateCandidateCompaction(
	state *CompactedTaskState,
	baseMsgs []openai.ChatCompletionMessage,
	allSteps []FSMStep,
	promoted []PromotedContextEntry,
	activeBytes int,
) (skipReason string, err error) {
	stateBytes, err := NormalizeCompactionState(state)
	if err != nil {
		return "", err
	}
	renderedMsg := RenderCompactedStateMessage(state)
	if len(stateBytes) > maxCompactedStateBytes || len(renderedMsg.Content) > maxCompactedStateBytes {
		return "probe_oversized_state", nil
	}

	candidateMsgs := reconstructChatMessagesWithPromoted(baseMsgs, allSteps, state, promoted)
	encodedCandidate, err := EncodeMessages(candidateMsgs)
	if err != nil {
		return "", fmt.Errorf("failed to encode candidate compacted messages: %w", err)
	}
	if len(encodedCandidate) >= activeBytes {
		return "compaction_did_not_shrink_context", nil
	}
	return "", nil
}

func (r *ToolLoopRunner) maybeCompact(ctx context.Context, run *FSMRun, store *Store, model string) error {
	r.mu.RLock()
	cfg := r.compactionCfg
	decider := r.compactionDecider
	s1Client := r.systemOneClient
	s1Cfg := r.systemOneCfg
	r.mu.RUnlock()

	if !cfg.Enabled || store == nil || run == nil {
		return nil
	}
	cfg = cfg.normalized()

	alreadyRecorded, err := store.HasCompactionEventForIteration(ctx, run.ID, run.Iteration)
	if err != nil {
		return err
	}
	if alreadyRecorded {
		return nil
	}

	allSteps, err := store.ListStepsByRun(ctx, run.ID)
	if err != nil {
		return fmt.Errorf("failed to list steps for compaction check: %w", err)
	}

	latestCompaction, err := store.GetLatestCompaction(ctx, run.ID)
	if err != nil {
		return fmt.Errorf("failed to load latest compaction for run %s: %w", run.ID, err)
	}

	prevCompactedIter := 0
	prevVersion := 0
	if latestCompaction != nil {
		prevCompactedIter = latestCompaction.CompactedUpToIter
		prevVersion = latestCompaction.Version
	}

	baseMsgs, err := DecodeMessages(run.ContextJSON)
	if err != nil {
		return fmt.Errorf("failed to decode base messages for compaction check: %w", err)
	}
	promoted := collectPromotedContextEntries(run, allSteps)
	activeMsgs := reconstructChatMessagesWithPromoted(baseMsgs, allSteps, latestCompaction, promoted)
	encodedActive, err := EncodeMessages(activeMsgs)
	if err != nil {
		return fmt.Errorf("failed to encode active messages for compaction check: %w", err)
	}
	activeBytes := len(encodedActive)

	mode, targetIter := evaluateCompactionTrigger(cfg, run.Iteration, prevCompactedIter, activeBytes, allSteps)
	if mode == compactionTriggerNone {
		return nil
	}
	if mode == compactionTriggerProbeRubric {
		lastProbeIter, probeErr := store.GetLastCompactionProbeIteration(ctx, run.ID)
		if probeErr != nil {
			return probeErr
		}
		if lastProbeIter > 0 && run.Iteration-lastProbeIter < cfg.IntervalIterations {
			return nil
		}
	}

	var stepsToCompact, tailSteps []FSMStep
	for _, s := range allSteps {
		if s.Iteration > prevCompactedIter && s.Iteration <= targetIter {
			stepsToCompact = append(stepsToCompact, s)
		} else if s.Iteration > targetIter && s.Iteration <= run.Iteration {
			tailSteps = append(tailSteps, s)
		}
	}

	originalGoal := extractOriginalObjective(baseMsgs)
	if strings.TrimSpace(originalGoal) == "" && latestCompaction != nil && latestCompaction.OriginalObjective != "" {
		originalGoal = latestCompaction.OriginalObjective
	}
	activeSkills, activeMemories := extractActiveKnowledgeVersions(allSteps, latestCompaction)

	input := CompactionProbeInput{
		Run:              run,
		Model:            model,
		TargetIter:       targetIter,
		PreviousState:    latestCompaction,
		StepsToCompact:   stepsToCompact,
		TailSteps:        tailSteps,
		OriginalUserGoal: originalGoal,
		OnRoute: func(attempt int, dec llm.RouteDecision) {
			if store == nil {
				return
			}
			seqCtx := ctx
			var cancel context.CancelFunc
			if ctx.Err() != nil {
				seqCtx, cancel = context.WithTimeout(context.Background(), 2*time.Second)
				defer cancel()
			}
			if seq, seqErr := store.NextDispatchSeq(seqCtx, run.ID); seqErr == nil {
				if recErr := recordModelRoute(seqCtx, store, run, "compaction", attempt, seq, dec); recErr != nil {
					slog.Warn("failed to record compaction model_route event", "run_id", run.ID, "error", recErr)
				}
			}
		},
		ActiveBytes:    activeBytes,
		ActiveSkills:   activeSkills,
		ActiveMemories: activeMemories,
		PromotedItems:  SummarizePromotedContext(promoted),
	}

	if mode == compactionTriggerForceBackstop {
		state := buildDeterministicCompactedState(input, CompactionVerdictBackstopForced)
		skipReason, err := validateCandidateCompaction(state, baseMsgs, allSteps, promoted, activeBytes)
		if err != nil {
			return err
		}
		if skipReason != "" {
			slog.Warn("fsm forced backstop compaction skipped because candidate state failed validation",
				"run_id", run.ID,
				"iteration", run.Iteration,
				"reason", skipReason,
			)
			return recordProbeSkipEvent(ctx, store, run.ID, run.Iteration, prevVersion, prevCompactedIter, model, activeBytes, skipReason)
		}
		ev, err := MakeSnapshotCompactionEvent(state, run.ID, 1, run.Iteration, "active context exceeded hard byte threshold")
		if err != nil {
			return fmt.Errorf("failed to build forced compaction event: %w", err)
		}
		if err := store.SaveCompactionWithEvent(ctx, state, ev); err != nil {
			return fmt.Errorf("failed to save forced compaction state: %w", err)
		}
		slog.Info("fsm trajectory compacted via hard byte backstop",
			"run_id", run.ID,
			"version", state.Version,
			"compacted_up_to_iter", state.CompactedUpToIter,
			"input_bytes", state.InputBytes,
			"output_bytes", state.OutputBytes,
		)
		return nil
	}

	if decider == nil {
		baseDecider := CompactionDecider(&llmCompactionDecider{client: r.llmClient, probeTimeout: cfg.ProbeTimeout})
		if s1Client != nil && s1Cfg.CompactionEnabled {
			decider = &systemOneCompactionDecider{
				s1Client:        s1Client,
				llmClient:       r.llmClient,
				fallbackDecider: baseDecider,
				cfg:             s1Cfg,
				probeTimeout:    cfg.ProbeTimeout,
			}
		} else {
			decider = baseDecider
		}
	}

	probeRes, err := decider.DecideCompaction(ctx, input)
	recordS1Telemetry := func(appliedOverride string) {
		if probeRes == nil || probeRes.DecisionTelemetry == nil {
			return
		}
		tel := *probeRes.DecisionTelemetry
		if appliedOverride != "" {
			tel.AppliedAction = appliedOverride
		}
		if telErr := store.RecordSystemOneDecision(ctx, run.ID, run.Iteration, "compaction", "", tel); telErr != nil {
			slog.Warn("failed to record system1 compaction decision telemetry", "run_id", run.ID, "iteration", run.Iteration, "error", telErr)
		}
	}

	var compMeta CompactionEventMeta
	if probeRes != nil {
		compMeta = CompactionEventMeta{
			DecisionSource:      probeRes.DecisionSource,
			SystemOneLatencyMs:  probeRes.SystemOneLatencyMs,
			SummarizerLatencyMs: probeRes.SummarizerLatencyMs,
		}
	}

	if err != nil {
		slog.Warn("fsm compaction rubric probe failed, recording probe skip event", "run_id", run.ID, "iteration", run.Iteration, "error", err)
		recordS1Telemetry("probe_error")
		return recordProbeSkipEvent(ctx, store, run.ID, run.Iteration, prevVersion, prevCompactedIter, model, activeBytes, fmt.Sprintf("probe_error: %v", err), compMeta)
	}
	if probeRes == nil || !probeRes.ShouldCompact {
		reason := ""
		if probeRes != nil {
			reason = probeRes.Reason
		}
		recordS1Telemetry("")
		return recordProbeSkipEvent(ctx, store, run.ID, run.Iteration, prevVersion, prevCompactedIter, model, activeBytes, reason, compMeta)
	}

	state := probeRes.State
	if state == nil {
		if probeRes.RequireNonNilState {
			slog.Warn("fsm stage2 compaction summarizer returned nil state, recording probe_error skip", "run_id", run.ID, "iteration", run.Iteration)
			recordS1Telemetry("probe_error")
			return recordProbeSkipEvent(ctx, store, run.ID, run.Iteration, prevVersion, prevCompactedIter, model, activeBytes, "probe_error: stage2_summarizer_returned_nil_state", compMeta)
		}
		state = buildDeterministicCompactedState(input, CompactionVerdictProbedCompact)
	} else {
		state.ID = ""
		state.Version = prevVersion + 1
		state.ParentVersion = prevVersion
		state.RunID = run.ID
		state.CompactedUpToIter = targetIter
		state.CompactedStepIDs = collectCompactedStepIDs(latestCompaction, stepsToCompact)
		if strings.TrimSpace(originalGoal) != "" {
			state.OriginalObjective = originalGoal

		}
		if strings.TrimSpace(state.CurrentSubgoal) == "" {
			if latestCompaction != nil && strings.TrimSpace(latestCompaction.CurrentSubgoal) != "" {
				state.CurrentSubgoal = latestCompaction.CurrentSubgoal
			} else {
				state.CurrentSubgoal = fmt.Sprintf("Continue execution from iteration %d", targetIter+1)
			}
		}
		if len(state.NextIntendedActions) == 0 && latestCompaction != nil {
			state.NextIntendedActions = append([]string(nil), latestCompaction.NextIntendedActions...)
		}
		if len(state.ActiveSkillVersions) == 0 {
			state.ActiveSkillVersions = activeSkills
		}
		if len(state.ActiveMemoryVersions) == 0 {
			state.ActiveMemoryVersions = activeMemories
		}
		state.RubricVerdict = CompactionVerdictProbedCompact
		state.Model = model
		state.InputBytes = activeBytes
	}

	if err := resolveVerifiedFindingProvenance(state, input); err != nil {
		recordS1Telemetry("probe_error")
		return recordProbeSkipEvent(ctx, store, run.ID, run.Iteration, prevVersion, prevCompactedIter, model, activeBytes, fmt.Sprintf("probe_error: %v", err), compMeta)
	}

	skipReason, err := validateCandidateCompaction(state, baseMsgs, allSteps, promoted, activeBytes)
	if err != nil {
		return err
	}
	if skipReason != "" {
		slog.Warn("fsm compaction probe candidate rejected by size/reduction check",
			"run_id", run.ID,
			"iteration", run.Iteration,
			"reason", skipReason,
		)
		recordS1Telemetry("skip:" + skipReason)
		return recordProbeSkipEvent(ctx, store, run.ID, run.Iteration, prevVersion, prevCompactedIter, model, activeBytes, skipReason, compMeta)
	}

	ev, err := MakeSnapshotCompactionEventWithMeta(state, run.ID, 1, run.Iteration, probeRes.Reason, compMeta)
	if err != nil {
		recordS1Telemetry("probe_error")
		return fmt.Errorf("failed to build probed compaction event: %w", err)
	}
	if err := store.SaveCompactionWithEvent(ctx, state, ev); err != nil {
		recordS1Telemetry("probe_error")
		return fmt.Errorf("failed to save probed compaction state: %w", err)
	}
	recordS1Telemetry("compact")
	slog.Info("fsm trajectory compacted via rubric probe",
		"run_id", run.ID,
		"version", state.Version,
		"compacted_up_to_iter", state.CompactedUpToIter,
		"input_bytes", state.InputBytes,
		"output_bytes", state.OutputBytes,
	)
	return nil
}

func truncateUTF8Bytes(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}
