package fsm

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"path"
	"reflect"
	"strings"
	"sync"
	"time"

	"bob/internal/llm"
	"bob/internal/trajectory"

	openai "github.com/sashabaranov/go-openai"
)

const loopGuardHybridBackstopCeiling = 5
const loopGuardDecisionCacheSize = 128
const loopGuardSemanticMinStepsSinceEdit = 3
const loopGuardSemanticCooldownIters = 2

type loopDecisionCacheKey struct {
	client SystemOneDecisionClient
	model  string
	mode   string
	state  [32]byte
}

type loopDecisionCacheValue struct {
	key   loopDecisionCacheKey
	entry *llm.DecisionResultEntry
	resp  *llm.DecisionResponse
}

var loopDecisionCache = struct {
	sync.Mutex
	entries map[loopDecisionCacheKey]*list.Element
	order   *list.List
}{entries: make(map[loopDecisionCacheKey]*list.Element), order: list.New()}

func cachedLoopDecision(key loopDecisionCacheKey) (*llm.DecisionResultEntry, *llm.DecisionResponse, bool) {
	loopDecisionCache.Lock()
	defer loopDecisionCache.Unlock()
	element := loopDecisionCache.entries[key]
	if element == nil {
		return nil, nil, false
	}
	loopDecisionCache.order.MoveToFront(element)
	value := element.Value.(loopDecisionCacheValue)
	return value.entry, value.resp, true
}

func cacheLoopDecision(key loopDecisionCacheKey, entry *llm.DecisionResultEntry, resp *llm.DecisionResponse) {
	loopDecisionCache.Lock()
	defer loopDecisionCache.Unlock()
	if element := loopDecisionCache.entries[key]; element != nil {
		element.Value = loopDecisionCacheValue{key: key, entry: entry, resp: resp}
		loopDecisionCache.order.MoveToFront(element)
		return
	}
	element := loopDecisionCache.order.PushFront(loopDecisionCacheValue{key: key, entry: entry, resp: resp})
	loopDecisionCache.entries[key] = element
	if loopDecisionCache.order.Len() > loopGuardDecisionCacheSize {
		last := loopDecisionCache.order.Back()
		delete(loopDecisionCache.entries, last.Value.(loopDecisionCacheValue).key)
		loopDecisionCache.order.Remove(last)
	}
}

// LoopGuardNoticePrefix is the prefix used for step observations intercepted by the loop guard.
const LoopGuardNoticePrefix = "Loop guard notice:"

// LoopGuardAdvisoryPrefix is the prefix used for non-blocking semantic-stall advisory messages.
const LoopGuardAdvisoryPrefix = "Loop guard advisory:"

// LoopGuardBlockedErrorText is the error text recorded on steps intercepted by the loop guard.
const LoopGuardBlockedErrorText = "loop_guard_blocked"

// LoopGuardConfig configures loop detection and prevention in the tool loop FSM.
type LoopGuardConfig struct {
	Enabled             bool
	MaxConsecutiveCalls int // Number of consecutive identical calls before interception (default: 3)
	MaxCycleRepetitions int // Number of identical cycle repetitions before interception (default: 2)
	MaxCycleLength      int // Maximum cycle period to inspect (default: 5)
}

// DefaultLoopGuardConfig returns standard production defaults for the loop guard.
func DefaultLoopGuardConfig() LoopGuardConfig {
	return LoopGuardConfig{
		Enabled:             true,
		MaxConsecutiveCalls: 3,
		MaxCycleRepetitions: 2,
		MaxCycleLength:      5,
	}
}

// LoopVerdictAction indicates the action recommended by the loop guard.
type LoopVerdictAction string

const (
	LoopActionNone           LoopVerdictAction = "none"
	LoopActionWarn           LoopVerdictAction = "warn"            // Non-blocking semantic-stall advisory
	LoopActionIntercept      LoopVerdictAction = "intercept"       // Strike 1: Intercept execution and return notice
	LoopActionForceSynthesis LoopVerdictAction = "force_synthesis" // Strike 2: Terminate tool loop and force synthesis
)

// LoopVerdict contains the outcome of loop guard analysis.
type LoopVerdict struct {
	Action         LoopVerdictAction
	Reason         string
	NoticeByCall   map[int]string // candidate tool call index -> notice message
	AdvisoryNotice string         // non-blocking advisory message when Action == LoopActionWarn
}

type toolCallSig struct {
	name string
	args string // normalized
}

func normalizeToolArgs(args string) string {
	trimmed := strings.TrimSpace(args)
	if trimmed == "" {
		return ""
	}
	var v any
	if err := json.Unmarshal([]byte(trimmed), &v); err == nil {
		if b, err := json.Marshal(v); err == nil {
			return string(b)
		}
	}
	return trimmed
}

func normalizeToolArgsForSig(toolName, args string) string {
	trimmed := strings.TrimSpace(args)
	if trimmed == "" {
		return ""
	}
	normName := strings.ToLower(strings.TrimSpace(toolName))
	if normName == "execute" || normName == "sandbox_exec" {
		if decoded, ok := decodeJSONBounded(trimmed); ok {
			if obj, isMap := decoded.(map[string]any); isMap {
				delete(obj, "description")
				if b, err := json.Marshal(obj); err == nil {
					return string(b)
				}
			}
		}
	}
	return normalizeToolArgs(trimmed)
}

func makeSig(name, args string) toolCallSig {
	return toolCallSig{
		name: strings.TrimSpace(name),
		args: normalizeToolArgsForSig(name, args),
	}
}

// FormatLoopGuardNotice creates the user/model-visible observation returned when a step is intercepted.
func FormatLoopGuardNotice(toolName, argsJSON string) string {
	return fmt.Sprintf("%s Tool %q with identical arguments was already executed with unchanged output. Redundant execution was blocked to prevent an infinite loop. Do not repeat this command. Proceed immediately to take action (e.g. create or edit files) or provide your final response.", LoopGuardNoticePrefix, toolName)
}

// FormatSemanticStallNotice creates the observation returned when a semantic stall intercepts a non-mutating tool call.
func FormatSemanticStallNotice(toolName string, pStall, threshold float64) string {
	return fmt.Sprintf("%s Semantic stall detected (p_stall=%.2f >= %.2f): recent tool calls are repeating an unproductive pattern without progress. Tool %q was blocked to break the stall. Change your strategy—inspect a different artifact, test a concrete hypothesis, edit files, or provide your final response.", LoopGuardNoticePrefix, pStall, threshold, toolName)
}

// FormatSemanticStallAdvisory creates a non-blocking hint appended after tool execution when a semantic stall is detected.
func FormatSemanticStallAdvisory(pStall, threshold float64) string {
	return fmt.Sprintf("%s Semantic stall detected (p_stall=%.2f >= %.2f): recent steps appear stuck in an unproductive loop without clear progress. After reviewing the latest tool output, change your approach, verify a concrete hypothesis, edit files, or synthesize your final response.", LoopGuardAdvisoryPrefix, pStall, threshold)
}

// DetectLoop analyzes previous execution steps and candidate tool calls to identify stuck repetitive loops.
func DetectLoop(history []FSMStep, candidateCalls []openai.ToolCall, cfg LoopGuardConfig) LoopVerdict {
	if !cfg.Enabled || len(candidateCalls) == 0 {
		return LoopVerdict{Action: LoopActionNone}
	}
	if cfg.MaxConsecutiveCalls <= 0 {
		cfg.MaxConsecutiveCalls = 3
	}
	if cfg.MaxCycleRepetitions < 2 {
		cfg.MaxCycleRepetitions = 2
	}
	if cfg.MaxCycleLength <= 0 {
		cfg.MaxCycleLength = 5
	}

	evidence := inspectLoopHistory(history, candidateCalls, cfg)
	if len(evidence.notices) == 0 {
		return LoopVerdict{Action: LoopActionNone}
	}
	if evidence.struck && len(evidence.notices) == len(candidateCalls) {
		return LoopVerdict{Action: LoopActionForceSynthesis, Reason: evidence.reason}
	}
	return LoopVerdict{Action: LoopActionIntercept, Reason: evidence.reason, NoticeByCall: evidence.notices}
}

func isBlockedLoopStep(s FSMStep) bool {
	if s.ErrorText == LoopGuardBlockedErrorText || strings.HasPrefix(s.ResultJSON, LoopGuardNoticePrefix) {
		return true
	}
	var marker struct {
		Blocked bool `json:"loop_guard_blocked"`
	}
	return json.Unmarshal([]byte(s.ResultJSON), &marker) == nil && marker.Blocked
}

func isSemanticBlockedLoopStep(s FSMStep) bool {
	return isBlockedLoopStep(s) && strings.Contains(s.ResultJSON, "Semantic stall detected")
}

type loopHistoryEvidence struct {
	notices map[int]string
	reason  string
	struck  bool
}

func normalizeLoopObservation(toolName, raw string) string {
	normalized := strings.ReplaceAll(raw, "\r\n", "\n")
	normTool := strings.ToLower(strings.TrimSpace(toolName))
	if normTool != "execute" && normTool != "sandbox_exec" && normTool != "run_command" {
		return strings.TrimSpace(normalized)
	}
	exitLine, rest, ok := strings.Cut(strings.TrimSpace(normalized), "\n")
	if !ok || !strings.HasPrefix(strings.ToLower(exitLine), "exit code:") {
		return strings.TrimSpace(normalized)
	}
	timingLine, output, _ := strings.Cut(rest, "\n")
	timing := strings.TrimSpace(timingLine)
	if !strings.HasPrefix(strings.ToLower(timing), "duration:") {
		return strings.TrimSpace(normalized)
	}
	if _, err := time.ParseDuration(strings.TrimSpace(timing[len("duration:"):])); err != nil {
		return strings.TrimSpace(normalized)
	}
	return strings.TrimSpace(exitLine + "\n" + output)
}

func loopObservation(s FSMStep) [32]byte {
	content := strings.TrimSpace(storedResultForProbe(s.ResultJSON))
	var plain struct {
		Content string `json:"content"`
	}
	if json.Unmarshal([]byte(content), &plain) == nil && plain.Content != "" {
		content = plain.Content
	}
	content = normalizeLoopObservation(s.ToolName, content)
	return sha256.Sum256([]byte(content + "\x00" + s.ErrorText))
}

func isStateMutatingStep(s FSMStep) bool {
	if (s.Status != StepStatusCompleted && s.Status != StepStatusFailed && s.Status != StepStatusTimedOut) || isBlockedLoopStep(s) {
		return false
	}
	name := strings.ToLower(s.ToolName)
	for _, marker := range []string{"write", "edit", "patch", "delete", "create_file", "save_file"} {
		if strings.Contains(name, marker) {
			return true
		}
	}
	args := strings.ToLower(s.ArgsJSON)
	for _, marker := range []string{"apply_patch", "sed -i", " >", "> ", ">>", ".write_text(", ".write_bytes(",
		"git checkout", "git restore", "git commit", "git add", "git apply", "mkdir ", "touch ", "tee "} {
		if strings.Contains(args, marker) {
			return true
		}
	}
	return false
}

func executedLoopSteps(history []FSMStep) []FSMStep {
	var executed []FSMStep
	for _, step := range history {
		if isStateMutatingStep(step) {
			executed = nil
			continue
		}
		if isBlockedLoopStep(step) || (step.Status != StepStatusCompleted && step.Status != StepStatusFailed && step.Status != StepStatusTimedOut) {
			continue
		}
		executed = append(executed, step)
	}
	return executed
}

func candidateLoopEvidence(executed []FSMStep, candidateCalls []openai.ToolCall, cfg LoopGuardConfig) (map[int]string, string) {
	if cfg.MaxConsecutiveCalls <= 0 {
		cfg.MaxConsecutiveCalls = 3
	}
	if cfg.MaxCycleRepetitions < 2 {
		cfg.MaxCycleRepetitions = 2
	}
	if cfg.MaxCycleLength <= 0 {
		cfg.MaxCycleLength = 5
	}
	notices := make(map[int]string)
	reason := ""
	for index, call := range candidateCalls {
		sig := makeSig(call.Function.Name, call.Function.Arguments)
		if isStateMutatingStep(FSMStep{ToolName: call.Function.Name, ArgsJSON: call.Function.Arguments, Status: StepStatusCompleted}) {
			continue
		}
		needed := max(2, cfg.MaxConsecutiveCalls-1)
		if len(executed) >= needed {
			last := executed[len(executed)-1]
			matching := true
			for i := len(executed) - needed; i < len(executed); i++ {
				if makeSig(executed[i].ToolName, executed[i].ArgsJSON) != sig || loopObservation(executed[i]) != loopObservation(last) {
					matching = false
					break
				}
			}
			if matching {
				notices[index] = FormatLoopGuardNotice(call.Function.Name, call.Function.Arguments)
				reason = fmt.Sprintf("tool %q repeated %d consecutive times without state progress", sig.name, needed+1)
				continue
			}
		}
		for period := 2; period <= cfg.MaxCycleLength && period*cfg.MaxCycleRepetitions <= len(executed); period++ {
			start := len(executed) - period*cfg.MaxCycleRepetitions
			matching := true
			for i := start + period; i < len(executed); i++ {
				if makeSig(executed[i].ToolName, executed[i].ArgsJSON) != makeSig(executed[i-period].ToolName, executed[i-period].ArgsJSON) || loopObservation(executed[i]) != loopObservation(executed[i-period]) {
					matching = false
					break
				}
			}
			if matching && sig == makeSig(executed[len(executed)-period+index%period].ToolName, executed[len(executed)-period+index%period].ArgsJSON) {
				notices[index] = FormatLoopGuardNotice(call.Function.Name, call.Function.Arguments)
				reason = fmt.Sprintf("cyclic sequence of %d tool calls repeated %d times", period, cfg.MaxCycleRepetitions)
				break
			}
		}
	}
	return notices, reason
}

func inspectLoopHistory(history []FSMStep, candidateCalls []openai.ToolCall, cfg LoopGuardConfig) loopHistoryEvidence {
	executed := executedLoopSteps(history)
	notices, reason := candidateLoopEvidence(executed, candidateCalls, cfg)
	evidence := loopHistoryEvidence{notices: notices, reason: reason}
	if len(notices) == 0 {
		return evidence
	}
	for i := len(history) - 1; i >= 0; i-- {
		step := history[i]
		if isStateMutatingStep(step) {
			break
		}
		if !isBlockedLoopStep(step) {
			if step.Status == StepStatusCompleted || step.Status == StepStatusFailed || step.Status == StepStatusTimedOut {
				break
			}
			continue
		}
		prior := executedLoopSteps(history[:i])
		blockedCall := openai.ToolCall{Function: openai.FunctionCall{Name: step.ToolName, Arguments: step.ArgsJSON}}
		priorNotices, _ := candidateLoopEvidence(prior, []openai.ToolCall{blockedCall}, cfg)
		if len(priorNotices) == 0 {
			continue
		}
		for index := range notices {
			if makeSig(candidateCalls[index].Function.Name, candidateCalls[index].Function.Arguments) == makeSig(step.ToolName, step.ArgsJSON) {
				evidence.struck = true
				evidence.reason = fmt.Sprintf("tool %q repeated after being blocked by loop guard", step.ToolName)
				return evidence
			}
		}
	}
	return evidence
}

func trailingUnchangedExecuted(history []FSMStep, candidate openai.ToolCall) int {
	executed := executedLoopSteps(history)
	if len(executed) == 0 {
		return 0
	}
	sig := makeSig(candidate.Function.Name, candidate.Function.Arguments)
	last := loopObservation(executed[len(executed)-1])
	count := 0
	for i := len(executed) - 1; i >= 0; i-- {
		if makeSig(executed[i].ToolName, executed[i].ArgsJSON) != sig || loopObservation(executed[i]) != last {
			break
		}
		count++
	}
	return count
}

type loopProgressLedger struct {
	targets             map[string]bool
	observations        map[[32]byte]int
	repeatedObservation bool
	recentFailure       bool
	consecutiveFailures int
	stateMutatingEdits  int
	stepsSinceEdit      int
}

func isGenericCommandStem(cmd string) bool {
	switch strings.ToLower(strings.TrimSpace(path.Base(cmd))) {
	case "cd", "grep", "rg", "sed", "awk", "cat", "head", "tail", "ls", "find",
		"git", "python", "python3", "pytest", "echo", "pwd", "wc", "sort", "uniq",
		"xargs", "sh", "bash", "env":
		return true
	default:
		return false
	}
}

func loopTargetKeys(name, args string) []string {
	name = strings.ToLower(strings.TrimSpace(name))
	keys := []string{name + "|args:" + normalizeToolArgsForSig(name, args)}
	decoded, ok := decodeJSONBounded(args)
	if !ok {
		return keys
	}
	obj, ok := decoded.(map[string]any)
	if !ok {
		return keys
	}
	for _, field := range []string{"path", "file", "url", "query", "resource", "command"} {
		value, ok := obj[field].(string)
		if !ok {
			continue
		}
		normalized := strings.Join(strings.Fields(strings.ToLower(value)), " ")
		if normalized == "" {
			continue
		}
		keys = append(keys, name+"|"+field+":"+normalized)
		if field == "command" {
			words := strings.Fields(normalized)
			if len(words) > 0 && !isGenericCommandStem(words[0]) {
				if len(words) > 2 {
					words = words[:2]
				}
				keys = append(keys, name+"|command_stem:"+strings.Join(words, " "))
			}
		}
	}
	return keys
}

func buildLoopProgressLedger(history []FSMStep) loopProgressLedger {
	ledger := loopProgressLedger{targets: make(map[string]bool), observations: make(map[[32]byte]int)}
	var sinceEdit []FSMStep
	for _, step := range history {
		if isStateMutatingStep(step) {
			ledger.targets = make(map[string]bool)
			sinceEdit = nil
			ledger.stateMutatingEdits++
			continue
		}
		if isBlockedLoopStep(step) || (step.Status != StepStatusCompleted && step.Status != StepStatusFailed && step.Status != StepStatusTimedOut) {
			continue
		}
		for _, key := range loopTargetKeys(step.ToolName, step.ArgsJSON) {
			ledger.targets[key] = true
		}
		sinceEdit = append(sinceEdit, step)
	}
	ledger.stepsSinceEdit = len(sinceEdit)
	recent := sinceEdit
	if len(recent) > systemOneLoopGuardHistoryWindow {
		recent = recent[len(recent)-systemOneLoopGuardHistoryWindow:]
	}
	for _, step := range recent {
		fingerprint := loopObservation(step)
		ledger.observations[fingerprint]++
		if ledger.observations[fingerprint] >= 2 {
			ledger.repeatedObservation = true
		}
	}
	failureWindow := recent
	if len(failureWindow) > 4 {
		failureWindow = failureWindow[len(failureWindow)-4:]
	}
	for _, step := range failureWindow {
		if isStepFailure(step) {
			ledger.recentFailure = true
			ledger.consecutiveFailures++
		} else {
			ledger.consecutiveFailures = 0
		}
	}
	return ledger
}

func loopGuardProbeTrigger(run *FSMRun, history []FSMStep, candidates []openai.ToolCall, heuristic LoopVerdict, evidence loopHistoryEvidence, cfg SystemOneControlConfig) string {
	if cfg.LoopGuardProbeAlways {
		return "forced"
	}
	if heuristic.Action != LoopActionNone || len(evidence.notices) > 0 {
		return "executed_stall"
	}
	ledger := buildLoopProgressLedger(history)
	for _, call := range candidates {
		for _, key := range loopTargetKeys(call.Function.Name, call.Function.Arguments) {
			if ledger.targets[key] {
				return "target_revisit"
			}
		}
	}
	if ledger.repeatedObservation {
		return "repeated_observation"
	}
	if ledger.recentFailure {
		return "recent_failure"
	}
	interval := cfg.LoopGuardAuditInterval
	if interval <= 0 {
		interval = 4
	}
	if run != nil && run.Iteration > 0 && run.Iteration%interval == 0 {
		return "periodic_audit"
	}
	return ""
}

func allCandidatesStateMutating(candidates []openai.ToolCall) bool {
	if len(candidates) == 0 {
		return false
	}
	for _, call := range candidates {
		if !isStateMutatingStep(FSMStep{ToolName: call.Function.Name, ArgsJSON: call.Function.Arguments, Status: StepStatusCompleted}) {
			return false
		}
	}
	return true
}

func inSemanticStallCooldown(run *FSMRun, history []FSMStep) bool {
	if run == nil {
		return false
	}
	for i := len(history) - 1; i >= 0; i-- {
		step := history[i]
		if isStateMutatingStep(step) {
			return false
		}
		if isSemanticBlockedLoopStep(step) {
			return run.Iteration-step.Iteration <= loopGuardSemanticCooldownIters
		}
	}
	return false
}

// EvaluateLoopGuard runs deterministic and optional System-1 semantic loop detection
// according to off/shadow/warn/hybrid/enforce policies.
func EvaluateLoopGuard(
	ctx context.Context,
	run *FSMRun,
	goal string,
	history []FSMStep,
	candidateCalls []openai.ToolCall,
	cfg LoopGuardConfig,
	s1Client SystemOneDecisionClient,
	s1Cfg SystemOneControlConfig,
) (LoopVerdict, *trajectory.SystemOneDecisionPayload, error) {
	return EvaluateLoopGuardWithBinding(ctx, run, goal, history, candidateCalls, cfg, s1Client, s1Cfg, nil)
}

func isShellExecToolName(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "execute", "sandbox_exec", "run_command":
		return true
	default:
		return false
	}
}

func splitSimpleShellSegments(cmd string) ([]string, bool) {
	var segments []string
	var cur strings.Builder
	inSingle := false
	inDouble := false
	escaped := false

	for i := 0; i < len(cmd); i++ {
		ch := cmd[i]
		if escaped {
			cur.WriteByte(ch)
			escaped = false
			continue
		}
		if ch == '\\' && !inSingle {
			cur.WriteByte(ch)
			escaped = true
			continue
		}
		if ch == '\'' && !inDouble {
			inSingle = !inSingle
			cur.WriteByte(ch)
			continue
		}
		if ch == '"' && !inSingle {
			inDouble = !inDouble
			cur.WriteByte(ch)
			continue
		}
		if inSingle || inDouble {
			cur.WriteByte(ch)
			continue
		}
		switch ch {
		case '`', '(', ')', '{', '}':
			return nil, false
		case '$':
			if i+1 < len(cmd) && cmd[i+1] == '(' {
				return nil, false
			}
			cur.WriteByte(ch)
		case '>':
			// Allow stderr-to-stdout redirection (2>&1) without treating it as a file write.
			if cur.Len() > 0 && cur.String()[cur.Len()-1] == '2' && i+2 < len(cmd) && cmd[i+1] == '&' && cmd[i+2] == '1' && (i+3 == len(cmd) || cmd[i+3] == ' ' || cmd[i+3] == '\t' || cmd[i+3] == ';' || cmd[i+3] == '|' || cmd[i+3] == '&') {
				cur.WriteString(">&1")
				i += 2
				continue
			}
			return nil, false
		case ';', '\n':
			segments = append(segments, cur.String())
			cur.Reset()
		case '|':
			if i+1 < len(cmd) && cmd[i+1] == '|' {
				i++
			}
			segments = append(segments, cur.String())
			cur.Reset()
		case '&':
			if i+1 < len(cmd) && cmd[i+1] == '&' {
				i++
				segments = append(segments, cur.String())
				cur.Reset()
				continue
			}
			return nil, false
		default:
			cur.WriteByte(ch)
		}
	}
	if inSingle || inDouble || escaped {
		return nil, false
	}
	segments = append(segments, cur.String())
	return segments, true
}

func isEnvAssignmentToken(tok string) bool {
	eq := strings.IndexByte(tok, '=')
	if eq <= 0 {
		return false
	}
	for i := 0; i < eq; i++ {
		c := tok[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
		isDigit := c >= '0' && c <= '9'
		if !isAlpha && (i == 0 || !isDigit) {
			return false
		}
	}
	return true
}

func isKnownReadOnlyShellSegment(seg string) bool {
	fields := strings.Fields(strings.TrimSpace(seg))
	for len(fields) > 0 && isEnvAssignmentToken(fields[0]) {
		fields = fields[1:]
	}
	if len(fields) == 0 {
		return true
	}
	cmd := strings.ToLower(path.Base(strings.Trim(fields[0], `"'`)))
	args := fields[1:]
	switch cmd {
	case "cd", "pwd", "ls", "dir", "cat", "head", "tail", "less", "more", "nl", "wc",
		"grep", "egrep", "fgrep", "rg", "ag", "ack", "locate", "which", "whereis",
		"stat", "file", "readlink", "realpath", "basename", "dirname", "id", "whoami",
		"uname", "env", "printenv", "echo", "printf", "date", "du", "df", "ps", "pgrep",
		"strings", "nm", "objdump", "readelf", "xxd", "hexdump", "od",
		"md5sum", "sha1sum", "sha256sum", "cksum", "diff", "cmp", "comm",
		"uniq", "cut", "tr", "paste", "fold", "column", "jq", "tree", "seq", "true", "false", "test", "[":
		return true
	case "sort":
		for _, a := range args {
			if a == "-o" || strings.HasPrefix(a, "-o") || strings.HasPrefix(a, "--output") {
				return false
			}
		}
		return true
	case "find":
		for _, a := range args {
			lower := strings.ToLower(a)
			switch lower {
			case "-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls":
				return false
			}
		}
		return true
	case "git":
		i := 0
		for i < len(args) {
			a := args[i]
			if a == "-C" || a == "-c" || a == "--git-dir" || a == "--work-tree" {
				i += 2
				continue
			}
			if strings.HasPrefix(a, "-") {
				i++
				continue
			}
			break
		}
		if i >= len(args) {
			return true
		}
		sub := strings.ToLower(args[i])
		switch sub {
		case "status", "diff", "log", "show", "rev-parse", "ls-files", "ls-tree", "grep", "blame", "describe", "shortlog", "cat-file", "for-each-ref", "name-rev", "merge-base":
			for _, a := range args[i+1:] {
				if a == "-o" || strings.HasPrefix(a, "--output") {
					return false
				}
			}
			return true
		default:
			return false
		}
	default:
		return false
	}
}

func isKnownReadOnlyShellCommand(argsJSON string) bool {
	decoded, ok := decodeJSONBounded(strings.TrimSpace(argsJSON))
	if !ok {
		return false
	}
	obj, ok := decoded.(map[string]any)
	if !ok {
		return false
	}
	rawCmd, ok := obj["command"].(string)
	if !ok || strings.TrimSpace(rawCmd) == "" {
		return false
	}
	segments, ok := splitSimpleShellSegments(rawCmd)
	if !ok {
		return false
	}
	hasCommand := false
	for _, seg := range segments {
		if strings.TrimSpace(seg) == "" {
			continue
		}
		hasCommand = true
		if !isKnownReadOnlyShellSegment(seg) {
			return false
		}
	}
	return hasCommand
}

func isCandidateEligibleForSemanticInterception(call openai.ToolCall, binding *ToolBinding) bool {
	if isStateMutatingStep(FSMStep{ToolName: call.Function.Name, ArgsJSON: call.Function.Arguments, Status: StepStatusCompleted}) {
		return false
	}
	if isShellExecToolName(call.Function.Name) {
		return isKnownReadOnlyShellCommand(call.Function.Arguments)
	}
	if binding != nil {
		def, ok := binding.Definition(call.Function.Name)
		return ok && def.ReadOnly
	}
	return IsReadOnlyTool(call.Function.Name)
}

func hasSemanticInterceptableCandidate(candidates []openai.ToolCall, binding *ToolBinding) bool {
	for _, call := range candidates {
		if isCandidateEligibleForSemanticInterception(call, binding) {
			return true
		}
	}
	return false
}

func semanticLoopGuardProbeTrigger(run *FSMRun, history []FSMStep, candidates []openai.ToolCall, heuristic LoopVerdict, evidence loopHistoryEvidence, cfg SystemOneControlConfig, binding *ToolBinding) string {
	if heuristic.Action != LoopActionNone || len(evidence.notices) > 0 {
		return "executed_stall"
	}
	if cfg.LoopGuardProbeAlways {
		return "forced"
	}
	mode := strings.ToLower(strings.TrimSpace(cfg.LoopGuardMode))
	if cfg.LoopGuardStallThreshold < 0 || allCandidatesStateMutating(candidates) || inSemanticStallCooldown(run, history) {
		return ""
	}
	if mode == "enforce" && !hasSemanticInterceptableCandidate(candidates, binding) {
		return ""
	}
	ledger := buildLoopProgressLedger(history)
	if ledger.stepsSinceEdit < loopGuardSemanticMinStepsSinceEdit {
		return ""
	}
	for _, call := range candidates {
		for _, key := range loopTargetKeys(call.Function.Name, call.Function.Arguments) {
			if ledger.targets[key] {
				return "target_revisit"
			}
		}
	}
	if ledger.repeatedObservation {
		return "repeated_observation"
	}
	if ledger.consecutiveFailures >= 2 {
		return "recent_failure"
	}
	return ""
}

func resolveEffectiveLoopStallThreshold(entry *llm.DecisionResultEntry, configuredThreshold float64) (float64, bool) {
	if math.IsNaN(configuredThreshold) || math.IsInf(configuredThreshold, 0) || configuredThreshold < 0 || configuredThreshold > 1.0 {
		return 0, false
	}
	if configuredThreshold > 0 {
		return configuredThreshold, true
	}
	if entry == nil || !entry.Calibration.Applied || entry.Calibration.RiskThreshold5Pct == nil {
		return 0, false
	}
	thr := *entry.Calibration.RiskThreshold5Pct
	if math.IsNaN(thr) || math.IsInf(thr, 0) || thr <= 0 || thr > 1.0 {
		return 0, false
	}
	return thr, true
}

// EvaluateLoopGuardWithBinding runs deterministic and optional System-1 semantic loop detection
// using bound tool read-only metadata where available.
func EvaluateLoopGuardWithBinding(
	ctx context.Context,
	run *FSMRun,
	goal string,
	history []FSMStep,
	candidateCalls []openai.ToolCall,
	cfg LoopGuardConfig,
	s1Client SystemOneDecisionClient,
	s1Cfg SystemOneControlConfig,
	binding *ToolBinding,
) (LoopVerdict, *trajectory.SystemOneDecisionPayload, error) {
	if !cfg.Enabled || len(candidateCalls) == 0 {
		return LoopVerdict{Action: LoopActionNone}, nil, nil
	}

	evidence := inspectLoopHistory(history, candidateCalls, cfg)
	heuristicVerdict := DetectLoop(history, candidateCalls, cfg)
	mode := strings.ToLower(strings.TrimSpace(s1Cfg.LoopGuardMode))
	if s1Client == nil || mode == "" || mode == "off" {
		return heuristicVerdict, nil, nil
	}
	isSemanticMode := mode == "warn" || mode == "enforce"
	// Hybrid probes can affect execution only with actionable evidence before the deterministic stop.
	if mode == "hybrid" && !s1Cfg.LoopGuardProbeAlways && (len(evidence.notices) == 0 || heuristicVerdict.Action == LoopActionForceSynthesis) {
		return heuristicVerdict, nil, nil
	}
	if isSemanticMode && heuristicVerdict.Action == LoopActionForceSynthesis {
		return heuristicVerdict, nil, nil
	}

	var trigger string
	if isSemanticMode {
		trigger = semanticLoopGuardProbeTrigger(run, history, candidateCalls, heuristicVerdict, evidence, s1Cfg, binding)
	} else {
		trigger = loopGuardProbeTrigger(run, history, candidateCalls, heuristicVerdict, evidence, s1Cfg)
	}
	if trigger == "" {
		return heuristicVerdict, nil, nil
	}

	rendered := RenderSystemOneLoopGuardState(run, goal, history, candidateCalls)
	probeStart := time.Now()
	var entry *llm.DecisionResultEntry
	var resp *llm.DecisionResponse
	var s1Err error
	var cacheHit bool
	if reflect.TypeOf(s1Client).Comparable() {
		key := loopDecisionCacheKey{client: s1Client, model: s1Client.Model(), mode: mode, state: sha256.Sum256([]byte(rendered.Text))}
		entry, resp, cacheHit = cachedLoopDecision(key)
		if !cacheHit {
			entry, resp, s1Err = s1Client.DecideLoopGuard(ctx, rendered.Text, nil)
			if s1Err == nil && entry != nil {
				cacheLoopDecision(key, entry, resp)
			}
		}
	} else {
		entry, resp, s1Err = s1Client.DecideLoopGuard(ctx, rendered.Text, nil)
	}
	elapsedMs := time.Since(probeStart).Milliseconds()
	if s1Err != nil {
		latencyMs := elapsedMs
		if resp != nil && resp.Latency > 0 {
			latencyMs = resp.Latency.Milliseconds()
		}
		telemetry := &trajectory.SystemOneDecisionPayload{
			Task:            llm.SystemOneTaskLoopGuard,
			Truncated:       rendered.Truncated,
			ProbeTrigger:    trigger,
			LatencyMs:       latencyMs,
			AppliedAction:   string(heuristicVerdict.Action),
			HeuristicAction: string(heuristicVerdict.Action),
			FallbackUsed:    mode != "shadow" && s1Cfg.FallbackOnError,
			ShadowMode:      mode == "shadow",
			Error:           s1Err.Error(),
		}
		applySystemOneRenderTelemetry(telemetry, rendered)
		if heuristicVerdict.Action == LoopActionForceSynthesis {
			return heuristicVerdict, telemetry, nil
		}
		if mode == "shadow" {
			// Shadow mode never alters deterministic execution; strict policy still logs/surfaces error explicitly.
			if !s1Cfg.FallbackOnError {
				slog.Error("system1 loop_guard shadow probe failed under strict fallback_on_error=false",
					"error", s1Err,
					"latency_ms", latencyMs,
				)
			}
			return heuristicVerdict, telemetry, nil
		}
		if !s1Cfg.FallbackOnError {
			telemetry.AppliedAction = "error"
			return LoopVerdict{}, telemetry, fmt.Errorf("system1 loop_guard probe failed: %w", s1Err)
		}
		return heuristicVerdict, telemetry, nil
	}

	if cacheHit {
		resp = nil
		elapsedMs = 0
	}
	telemetry := buildSystemOneDecisionTelemetry(llm.SystemOneTaskLoopGuard, entry, resp, elapsedMs, rendered)
	telemetry.HeuristicAction = string(heuristicVerdict.Action)
	telemetry.ShadowMode = mode == "shadow"
	telemetry.ProbeTrigger = trigger
	telemetry.CacheHit = cacheHit
	if heuristicVerdict.Action == LoopActionForceSynthesis {
		telemetry.AppliedAction = string(LoopActionForceSynthesis)
		return heuristicVerdict, telemetry, nil
	}

	if mode == "shadow" {
		telemetry.AppliedAction = string(heuristicVerdict.Action)
		return heuristicVerdict, telemetry, nil
	}

	if mode != "hybrid" && !isSemanticMode {
		err := fmt.Errorf("unsupported system1 loop_guard_mode %q", s1Cfg.LoopGuardMode)
		telemetry.Error = err.Error()
		if !s1Cfg.FallbackOnError {
			telemetry.AppliedAction = "error"
			return LoopVerdict{}, telemetry, err
		}
		telemetry.AppliedAction = string(heuristicVerdict.Action)
		telemetry.FallbackUsed = true
		return heuristicVerdict, telemetry, nil
	}

	if isSemanticMode && len(evidence.notices) == 0 {
		threshold, enabled := resolveEffectiveLoopStallThreshold(entry, s1Cfg.LoopGuardStallThreshold)
		pStall, hasProb := entry.StallProbability()
		if !enabled || !hasProb || pStall < threshold {
			telemetry.AppliedAction = string(LoopActionNone)
			return LoopVerdict{Action: LoopActionNone}, telemetry, nil
		}
		telemetry.DeferReason = fmt.Sprintf("p_stall=%.4f >= threshold=%.4f", pStall, threshold)
		if mode == "warn" {
			telemetry.AppliedAction = string(LoopActionWarn)
			return LoopVerdict{
				Action:         LoopActionWarn,
				Reason:         fmt.Sprintf("bob-s1 semantic stall advisory (p_stall=%.4f >= %.4f)", pStall, threshold),
				AdvisoryNotice: FormatSemanticStallAdvisory(pStall, threshold),
			}, telemetry, nil
		}
		notices := make(map[int]string)
		for index, call := range candidateCalls {
			if !isCandidateEligibleForSemanticInterception(call, binding) {
				continue
			}
			notices[index] = FormatSemanticStallNotice(call.Function.Name, pStall, threshold)
		}
		if len(notices) == 0 {
			telemetry.AppliedAction = string(LoopActionWarn)
			return LoopVerdict{
				Action:         LoopActionWarn,
				Reason:         fmt.Sprintf("bob-s1 semantic stall downgraded to advisory for state-mutating batch (p_stall=%.4f >= %.4f)", pStall, threshold),
				AdvisoryNotice: FormatSemanticStallAdvisory(pStall, threshold),
			}, telemetry, nil
		}
		telemetry.AppliedAction = string(LoopActionIntercept)
		return LoopVerdict{
			Action:       LoopActionIntercept,
			Reason:       fmt.Sprintf("bob-s1 semantic stall intercepted (p_stall=%.4f >= %.4f)", pStall, threshold),
			NoticeByCall: notices,
		}, telemetry, nil
	}

	choice := ""
	if entry != nil {
		choice = entry.Choice
	}

	switch choice {
	case string(LoopActionNone):
		// Enforce deterministic hard backstop ceiling (>= 5 consecutive unchanged calls) against false negatives.
		for index := range evidence.notices {
			consecutive := trailingUnchangedExecuted(history, candidateCalls[index]) + 1
			if consecutive < loopGuardHybridBackstopCeiling {
				continue
			}
			reason := fmt.Sprintf("hard backstop triggered after %d consecutive unchanged calls to %q", consecutive, candidateCalls[index].Function.Name)
			if evidence.struck && len(evidence.notices) == len(candidateCalls) {
				telemetry.AppliedAction = string(LoopActionForceSynthesis)
				return LoopVerdict{Action: LoopActionForceSynthesis, Reason: reason}, telemetry, nil
			}
			telemetry.AppliedAction = string(LoopActionIntercept)
			return LoopVerdict{
				Action:       LoopActionIntercept,
				Reason:       reason,
				NoticeByCall: evidence.notices,
			}, telemetry, nil
		}
		telemetry.AppliedAction = string(LoopActionNone)
		return LoopVerdict{Action: LoopActionNone}, telemetry, nil

	case string(LoopActionIntercept):
		if len(evidence.notices) == 0 {
			telemetry.AppliedAction = "advisory"
			return LoopVerdict{Action: LoopActionNone}, telemetry, nil
		}
		telemetry.AppliedAction = string(LoopActionIntercept)
		return LoopVerdict{
			Action:       LoopActionIntercept,
			Reason:       "bob-s1 loop_guard intercepted repetitive tool execution",
			NoticeByCall: evidence.notices,
		}, telemetry, nil

	case string(LoopActionForceSynthesis):
		if len(evidence.notices) == 0 {
			telemetry.AppliedAction = "advisory"
			return LoopVerdict{Action: LoopActionNone}, telemetry, nil
		}
		if !evidence.struck || len(evidence.notices) != len(candidateCalls) {
			telemetry.AppliedAction = string(LoopActionIntercept)
			return LoopVerdict{
				Action:       LoopActionIntercept,
				Reason:       "bob-s1 loop_guard downgraded force_synthesis to intercept before strike 1",
				NoticeByCall: evidence.notices,
			}, telemetry, nil
		}
		telemetry.AppliedAction = string(LoopActionForceSynthesis)
		return LoopVerdict{
			Action: LoopActionForceSynthesis,
			Reason: "bob-s1 loop_guard confirmed repeated blocked loop; forcing synthesis",
		}, telemetry, nil

	default:
		err := fmt.Errorf("unexpected bob-s1 loop_guard choice %q", choice)
		telemetry.Error = err.Error()
		if !s1Cfg.FallbackOnError {
			telemetry.AppliedAction = "error"
			return LoopVerdict{}, telemetry, err
		}
		telemetry.AppliedAction = string(heuristicVerdict.Action)
		telemetry.FallbackUsed = true
		return heuristicVerdict, telemetry, nil
	}
}
