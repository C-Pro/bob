package trajectory

import (
	"encoding/json"
	"strings"
	"time"
)

// ConsolidationStatus represents the sleep consolidation lifecycle state of a trajectory.
type ConsolidationStatus string

const (
	ConsolidationStatusPending      ConsolidationStatus = "pending"
	ConsolidationStatusConsolidated ConsolidationStatus = "consolidated"
	ConsolidationStatusSkipped      ConsolidationStatus = "skipped"
	ConsolidationStatusFailed       ConsolidationStatus = "failed"
)

// ListUnconsolidatedOptions configures owner-scoped consolidation priority queries.
type ListUnconsolidatedOptions struct {
	FrontendID     string
	ScopeID        string
	ActorID        string
	Limit          int
	MaxAttempts    int
	OnlyHighSignal bool
	OnlyLowSignal  bool
	ExcludeIDs     []string
}

// CountUnconsolidatedOptions configures owner-scoped unconsolidated trajectory counts.
type CountUnconsolidatedOptions struct {
	FrontendID  string
	ScopeID     string
	ActorID     string
	MaxAttempts int
}

// ConsolidationTier returns the disjoint priority tier (1 = highest surprise, 5 = trivial)
// for a trajectory according to the Phase 2.1 sleep consolidation ranking rules.
func ConsolidationTier(t *Trajectory) int {
	if t == nil {
		return 5
	}
	b := t.Breakdown
	if (b.HasUserFeedback && b.UserFeedback < 0) || (strings.TrimSpace(b.FeedbackNote) != "" && b.UserFeedback <= 0) {
		return 1
	}
	if t.Reward < 0 || b.FSMFailed || b.BudgetExhausted || (b.FailedToolCalls > 0 && t.Reward <= 0) {
		return 2
	}
	if (t.Reward > 0 && b.FailedToolCalls > 0) || b.TotalToolCalls >= 4 {
		return 3
	}
	if b.TotalToolCalls >= 1 && b.TotalToolCalls <= 3 {
		return 4
	}
	return 5
}

// Canonical trajectory event type identifiers.
const (
	EventTypeTurnStart       = "turn_start"
	EventTypeToolAttempt     = "tool_attempt"
	EventTypeLLMResponse     = "llm_response"
	EventTypeCompaction      = "compaction"
	EventTypeTurnTerminal    = "turn_terminal"
	EventTypeSystemOneChoice = "system1_decision"
	EventTypeModelRoute      = "model_route"
)

// ModelRoutePayload records an immutable routing decision/dispatch event without secrets, URLs, or prompt text.
type ModelRoutePayload struct {
	DispatchSeq    int    `json:"dispatch_seq"`
	Phase          string `json:"phase"`
	Attempt        int    `json:"attempt"`
	FromTier       string `json:"from_tier,omitempty"`
	TargetTier     string `json:"target_tier"`
	SelectedTier   string `json:"selected_tier,omitempty"`
	Model          string `json:"model,omitempty"`
	AdapterID      string `json:"adapter_id,omitempty"`
	DeploymentID   string `json:"deployment_id,omitempty"`
	ManifestSHA256 string `json:"manifest_sha256,omitempty"`
	Generation     uint64 `json:"generation,omitempty"`
	Reason         string `json:"reason"`
	Outcome        string `json:"outcome"`
	ErrorClass     string `json:"error_class,omitempty"`
	LatencyMS      int64  `json:"latency_ms,omitempty"`
}

// Event represents an immutable lifecycle event in the execution outbox.
type Event struct {
	ID           string          `json:"id"`            // UUID
	TrajectoryID string          `json:"trajectory_id"` // Trajectory UUID
	RunID        string          `json:"run_id"`        // FSM Run ID
	Generation   int             `json:"generation"`    // Durable execution generation
	Iteration    int             `json:"iteration"`     // FSM loop iteration counter
	Phase        string          `json:"phase"`         // "start", "loop", "compaction", "synthesis", "terminal"
	StepID       string          `json:"step_id"`       // FSM step identifier
	Attempt      int             `json:"attempt"`       // 1-based retry attempt
	EventType    string          `json:"event_type"`    // "turn_start", "tool_attempt", "llm_response", "compaction", "turn_terminal"
	Payload      json.RawMessage `json:"payload"`       // Type-specific event details
	CreatedAt    time.Time       `json:"created_at"`
}

// Step represents a single tool execution action-observation pair within a turn.
type Step struct {
	Index       int             `json:"index"`
	Iteration   int             `json:"iteration"`           // FSM iteration
	Attempt     int             `json:"attempt"`             // 1-based attempt counter for retries
	Thought     string          `json:"thought,omitempty"`   // z: reasoning trace / provider reasoning content
	Action      string          `json:"action"`              // a: tool name
	ActionArgs  json.RawMessage `json:"action_args"`         // a: tool input arguments JSON
	Observation string          `json:"observation"`         // o: raw untruncated tool output / stdout / stderr
	ExitCode    *int            `json:"exit_code,omitempty"` // nullable: exit code for execute/sandbox tools
	DurationMs  int64           `json:"duration_ms"`         // tool execution duration
}

// EvalBreakdown decomposes the components contributing to R_eval.
type EvalBreakdown struct {
	TotalToolCalls      int     `json:"total_tool_calls"`      // Total logical tool calls attempted
	SuccessfulToolCalls int     `json:"successful_tool_calls"` // Tool calls completing without error / exit 0
	FailedToolCalls     int     `json:"failed_tool_calls"`     // Tool calls returning errors or non-zero exits
	ToolSuccessRate     float64 `json:"tool_success_rate"`     // [0.0, 1.0] fraction of successful invocations
	BudgetExhausted     bool    `json:"budget_exhausted"`      // true if iteration or token budget was hit
	FSMFailed           bool    `json:"fsm_failed"`            // true if FSM terminated with unhandled error
	TerminationReason   string  `json:"termination_reason"`    // "completed", "budget_exhausted", "fsm_failed", "cancelled", "delivery_failed"
	HasUserFeedback     bool    `json:"has_user_feedback"`     // true if explicit user feedback was received
	UserFeedback        float64 `json:"user_feedback"`         // -1.0 (bad), 0.0 (neutral), +1.0 (good)
	FeedbackNote        string  `json:"feedback_note,omitempty"`
	ImplicitSignal      float64 `json:"implicit_signal"`               // -1.0 to +1.0 derived from follow-up turns
	ImplicitProvenance  string  `json:"implicit_provenance,omitempty"` // explanation/source of implicit score
	RewardVersion       string  `json:"reward_version"`                // e.g. "v1"
}

// Trajectory represents the canonical rollout record for a single logical turn.
type Trajectory struct {
	ID             string        `json:"id"`              // UUID / unique trajectory ID
	RunID          string        `json:"run_id"`          // FSM Run ID or Turn ID
	FrontendID     string        `json:"frontend_id"`     // "besedka", "cli", etc.
	SessionID      string        `json:"session_id"`      // Chat ID or CLI session string
	ScopeID        string        `json:"scope_id"`        // Channel / DM / workspace identifier
	ActorID        string        `json:"actor_id"`        // User ID string
	Model          string        `json:"model"`           // LLM model identifier
	ExecutionKind  string        `json:"execution_kind"`  // "interactive" or "scheduled"
	PrivacyLevel   string        `json:"privacy_level"`   // "public", "private", "internal"
	ExportApproved bool          `json:"export_approved"` // true if approved for objectstore upload
	Generation     int           `json:"generation"`      // Durable execution generation (e.g. 1=FSM, 2=volatile fallback)
	CreatedAt      time.Time     `json:"created_at"`      // Turn start timestamp
	CompletedAt    time.Time     `json:"completed_at"`    // Turn completion timestamp
	UserInput      string        `json:"x"`               // x: raw stripped user input
	TaskState      string        `json:"phi_task"`        // \Phi_{task}: active memory/task context
	ActiveSkills   []string      `json:"active_skills,omitempty"`
	ActiveMemories []string      `json:"active_memories,omitempty"`
	Steps          []Step        `json:"steps"` // (z, a, o) sequence
	FinalOutput    string        `json:"y"`     // y: final assistant response
	Reward            float64             `json:"r_eval"`
	Breakdown         EvalBreakdown       `json:"eval_breakdown"`
	Revision          int                 `json:"revision"` // Monotonic revision counter (starts at 1)
	InitialTier       string              `json:"initial_tier,omitempty"`
	FinalTier         string              `json:"final_tier,omitempty"`
	FinalModel        string              `json:"final_model,omitempty"`
	FinalAdapterID    string              `json:"final_adapter_id,omitempty"`
	EscalationCount   int                 `json:"escalation_count,omitempty"`
	EscalationReason  string              `json:"escalation_reason,omitempty"`
	EscalationBlocked bool                `json:"escalation_blocked,omitempty"`
	RoutingHistory    []ModelRoutePayload `json:"routing_history,omitempty"`
}

// FeedbackRequest encapsulates an incoming user feedback command or reaction.
type FeedbackRequest struct {
	MessageID    string  // Source message idempotency key
	FrontendID   string  // Frontend identifier
	SessionID    string  // Session/chat identifier
	ScopeID      string  // Scope identifier (e.g. channel or dm)
	ActorID      string  // User providing feedback
	TrajectoryID string  // Optional explicit ID; if empty, targets actor's latest interactive turn
	Rating       float64 // +1.0, -1.0, 0.0
	Note         string  // Optional user feedback text
}

// TurnStartPayload contains initial session and task context recorded at turn start.
type TurnStartPayload struct {
	RunID           string          `json:"run_id"`
	FrontendID      string          `json:"frontend_id"`
	SessionID       string          `json:"session_id"`
	ScopeID         string          `json:"scope_id"`
	ActorID         string          `json:"actor_id"`
	Model           string          `json:"model"`
	ExecutionKind   string          `json:"execution_kind"`
	PrivacyLevel    string          `json:"privacy_level"`
	ExportApproved  bool            `json:"export_approved"`
	Generation      int             `json:"generation"`
	Input           string          `json:"input"`
	TaskState       string          `json:"task_state"`
	ActiveSkills    []string        `json:"active_skills,omitempty"`
	ActiveMemories  []string        `json:"active_memories,omitempty"`
	ContextManifest json.RawMessage `json:"context_manifest,omitempty"`
}

// TurnTerminalPayload records the final outcome when a turn finishes.
type TurnTerminalPayload struct {
	Generation     int      `json:"generation"`
	Reason         string   `json:"reason"` // "completed", "fsm_failed", "cancelled", "budget_exhausted"
	Failed         bool     `json:"failed"`
	FinalReply     string   `json:"final_reply"`
	ActiveSkills   []string `json:"active_skills,omitempty"`
	ActiveMemories []string `json:"active_memories,omitempty"`
}

// CompactionEventPayload records a task trajectory compaction probe or snapshot transition.
type CompactionEventPayload struct {
	Version             int             `json:"version"`
	ParentVersion       int             `json:"parent_version"`
	CompactedUpToIter   int             `json:"compacted_up_to_iter"`
	ShouldCompact       bool            `json:"should_compact"`
	RubricVerdict       string          `json:"rubric_verdict"` // "probed_compact", "probed_skip", or "backstop_forced"
	Reason              string          `json:"reason,omitempty"`
	Model               string          `json:"model,omitempty"`
	InputBytes          int             `json:"input_bytes"`
	OutputBytes         int             `json:"output_bytes"`
	StateJSON           json.RawMessage `json:"state_json,omitempty"`
	DecisionSource      string          `json:"decision_source,omitempty"`
	SystemOneLatencyMs  int64           `json:"system1_latency_ms,omitempty"`
	SummarizerLatencyMs int64           `json:"summarizer_latency_ms,omitempty"`
}

// SystemOneScoreEntry captures a single option score from a bob-s1 decision response.
type SystemOneScoreEntry struct {
	ID          string  `json:"id"`
	Logit       float64 `json:"logit"`
	Probability float64 `json:"probability"`
}

// SystemOneDecisionPayload records a System-1 sidecar decision probe and control-plane outcome.
type SystemOneDecisionPayload struct {
	Task                     string                `json:"task"`
	Choice                   string                `json:"choice,omitempty"`
	ChoiceBasis              string                `json:"choice_basis,omitempty"`
	Scores                   []SystemOneScoreEntry `json:"scores,omitempty"`
	CalibrationProfile       string                `json:"calibration_profile,omitempty"`
	CalibrationApplied       bool                  `json:"calibration_applied"`
	MismatchReason           string                `json:"mismatch_reason,omitempty"`
	PrefixTokens             int                   `json:"prefix_tokens"`
	SuffixTokens             int                   `json:"suffix_tokens"`
	Truncated                bool                  `json:"truncated"`
	RetainedSteps            int                   `json:"retained_steps,omitempty"`
	OmittedSteps             int                   `json:"omitted_steps,omitempty"`
	RetainedStepRange        []int                 `json:"retained_step_range,omitempty"`
	OmittedSections          []string              `json:"omitted_sections,omitempty"`
	EssentialEvidencePresent bool                  `json:"essential_evidence_present"`
	ProbeTrigger             string                `json:"probe_trigger,omitempty"`
	CacheHit                 bool                  `json:"cache_hit,omitempty"`
	LatencyMs                int64                 `json:"latency_ms"`
	AppliedAction            string                `json:"applied_action"`
	HeuristicAction          string                `json:"heuristic_action,omitempty"`
	FallbackUsed             bool                  `json:"fallback_used"`
	ShadowMode               bool                  `json:"shadow_mode"`
	DeferReason              string                `json:"defer_reason,omitempty"`
	Error                    string                `json:"error,omitempty"`
}
