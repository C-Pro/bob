package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"
	"unicode/utf8"

	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/models"
	"bob/internal/sandbox"
	"bob/internal/tools/tavily"
	"bob/internal/tools/webfetch"
	"bob/internal/tools/websearch"

	openai "github.com/sashabaranov/go-openai"
)

type chatContextKey struct{}

// ChatSessionContext holds request-scoped chat context for tool execution.
type ChatSessionContext struct {
	ChatID                string
	UserID                string
	IsDM                  bool
	IsScheduled           bool
	SupportsInteractiveUI bool
	SourceMessageSeq      *int64
	FSMRunID              string
	Notifier              func(chatID, text string) error
	UINotifier            func(chatID, text string, ui *models.UIData) error
	SandboxRequestCreated *bool
	StagedAttachments     *StagedAttachmentCollector
	KnowledgeBudget       *KnowledgeBudgetTracker
	Actions               *ActionCollector
}

// StageAttachment appends an attachment to the staged attachments collector if configured.
func (s ChatSessionContext) StageAttachment(att models.Attachment) error {
	if s.StagedAttachments == nil {
		return errors.New("attachment staging collector is not configured")
	}
	return s.StagedAttachments.Add(att)
}

// GetStagedAttachments returns all attachments currently staged in the session context.
func (s ChatSessionContext) GetStagedAttachments() []models.Attachment {
	if s.StagedAttachments == nil {
		return nil
	}
	return s.StagedAttachments.All()
}

// NewChatSessionContext creates a ChatSessionContext with initialized collectors.
func NewChatSessionContext(chatID, userID string, isDM bool, limits ...KnowledgeBudgetLimits) ChatSessionContext {
	lim := DefaultKnowledgeBudgetLimits()
	if len(limits) > 0 {
		lim = limits[0]
	}
	return ChatSessionContext{
		ChatID:            chatID,
		UserID:            userID,
		IsDM:              isDM,
		StagedAttachments: NewStagedAttachmentCollector(),
		KnowledgeBudget:   NewKnowledgeBudgetTracker(lim),
		Actions:           NewActionCollector(),
	}
}

// WithChatSession returns a new context with the given ChatSessionContext attached.
func WithChatSession(ctx context.Context, session ChatSessionContext) context.Context {
	return context.WithValue(ctx, chatContextKey{}, session)
}

// ChatSessionFromContext retrieves the ChatSessionContext from context if present.
func ChatSessionFromContext(ctx context.Context) (ChatSessionContext, bool) {
	s, ok := ctx.Value(chatContextKey{}).(ChatSessionContext)
	return s, ok
}

// Registry manages available LLM tool definitions and executes tool calls.
type Registry struct {
	tavilyClient                   *tavily.Client
	webSearchService               *websearch.Service
	memoryManager                  *memory.Manager
	sandboxManager                 *sandbox.Manager
	attachmentClient               AttachmentClient
	maxAttachmentSizeBytes         int64
	schedulerStoreProvider         SchedulerStoreProvider
	schedulerMinRunTimeout         time.Duration
	schedulerMaxRunTimeout         time.Duration
	schedulerMinMaxTurns           int
	schedulerMaxMaxTurns           int
	knowledgeStoreProvider         KnowledgeStoreProvider
	knowledgeSearcherProvider      KnowledgeSearcherProvider
	knowledgeLimits                KnowledgeBudgetLimits
	knowledgeDefaultDiscoveryLimit int
	knowledgeMaxDiscoveryLimit     int
	taskHistoryProvider            TaskHistoryProvider
	dmAuthorizer                   DMAuthorizer
	toolDefinitions                []openai.Tool
	dmToolDefinitions              []openai.Tool
	knowledgeToolDefs              []openai.Tool
}

// DMAuthorizer validates that chatID is an authorized 1-on-1 DM owned by userID.
type DMAuthorizer func(ctx context.Context, chatID, userID string) error

// SetDMAuthorizer sets the authoritative DM validator function for knowledge tools.
func (r *Registry) SetDMAuthorizer(authorizer DMAuthorizer) {
	r.dmAuthorizer = authorizer
}

// NewRegistry creates a new tool registry and initializes static tool definitions once.
func NewRegistry(tavilyClient *tavily.Client, memoryManager *memory.Manager, sandboxManager ...*sandbox.Manager) *Registry {
	var sm *sandbox.Manager
	if len(sandboxManager) > 0 {
		sm = sandboxManager[0]
	}
	r := &Registry{
		tavilyClient:                   tavilyClient,
		memoryManager:                  memoryManager,
		sandboxManager:                 sm,
		knowledgeLimits:                DefaultKnowledgeBudgetLimits(),
		knowledgeDefaultDiscoveryLimit: KnowledgeDefaultDiscoveryLimit,
		knowledgeMaxDiscoveryLimit:     KnowledgeMaxDiscoveryLimit,
	}
	r.initToolDefinitions()
	return r
}

// SetMemoryManager updates the memory manager.
func (r *Registry) SetMemoryManager(m *memory.Manager) {
	r.memoryManager = m
}

// SetWebSearchService configures the resilient multi-provider web search service.
// This method is initialization-only and must be called before concurrent Execute invocations.
func (r *Registry) SetWebSearchService(svc *websearch.Service) {
	r.webSearchService = svc
}

// SetSandboxManager updates the sandbox manager.
func (r *Registry) SetSandboxManager(sm *sandbox.Manager) {
	r.sandboxManager = sm
	r.initToolDefinitions()
}

// SetSchedulerStoreProvider configures the scheduler store provider for the registry.
func (r *Registry) SetSchedulerStoreProvider(p SchedulerStoreProvider) {
	r.schedulerStoreProvider = p
}

// SetSchedulerLimits configures validation boundaries for scheduled tasks.
func (r *Registry) SetSchedulerLimits(minTimeout, maxTimeout time.Duration, minTurns, maxTurns int) {
	r.schedulerMinRunTimeout = minTimeout
	r.schedulerMaxRunTimeout = maxTimeout
	r.schedulerMinMaxTurns = minTurns
	r.schedulerMaxMaxTurns = maxTurns
}

// SetAttachmentClient configures the client used for attachment downloads and uploads.
func (r *Registry) SetAttachmentClient(c AttachmentClient) {
	r.attachmentClient = c
}

// SetMaxAttachmentSize sets the maximum attachment size boundary in bytes.
func (r *Registry) SetMaxAttachmentSize(bytes int64) {
	r.maxAttachmentSizeBytes = bytes
	r.initToolDefinitions()
}

// SetKnowledgeStoreProvider configures the knowledge store provider for the registry.
func (r *Registry) SetKnowledgeStoreProvider(p KnowledgeStoreProvider) {
	r.knowledgeStoreProvider = p
}

// SetKnowledgeSearcherProvider configures the knowledge searcher provider for the registry.
func (r *Registry) SetKnowledgeSearcherProvider(p KnowledgeSearcherProvider) {
	r.knowledgeSearcherProvider = p
}

// SetKnowledgeLimits configures budget and discovery boundaries for knowledge tools.
func (r *Registry) SetKnowledgeLimits(limits KnowledgeBudgetLimits, defaultDiscoveryLimit, maxDiscoveryLimit int) {
	if limits.MaxLoadedMemories > 0 {
		r.knowledgeLimits.MaxLoadedMemories = limits.MaxLoadedMemories
	}
	if limits.MaxLoadedMemoryBytes > 0 {
		r.knowledgeLimits.MaxLoadedMemoryBytes = limits.MaxLoadedMemoryBytes
	}
	if limits.MaxLoadedSkills > 0 {
		r.knowledgeLimits.MaxLoadedSkills = limits.MaxLoadedSkills
	}
	if limits.MaxLoadedSkillBytes > 0 {
		r.knowledgeLimits.MaxLoadedSkillBytes = limits.MaxLoadedSkillBytes
	}
	if defaultDiscoveryLimit > 0 {
		r.knowledgeDefaultDiscoveryLimit = defaultDiscoveryLimit
	}
	if maxDiscoveryLimit > 0 {
		r.knowledgeMaxDiscoveryLimit = maxDiscoveryLimit
	}
}

// KnowledgeLimits returns the currently configured knowledge budget limits.
func (r *Registry) KnowledgeLimits() KnowledgeBudgetLimits {
	return r.knowledgeLimits
}

func (r *Registry) initToolDefinitions() {
	webSearchSchema := map[string]interface{}{
		"type": "object",
		"properties": map[string]interface{}{
			"query": map[string]interface{}{
				"type":        "string",
				"description": "The search query to look up on the live web.",
			},
			"search_depth": map[string]interface{}{
				"type":        "string",
				"enum":        []string{"basic", "advanced"},
				"description": "Search depth. 'basic' is faster; 'advanced' performs deeper search.",
			},
			"max_results": map[string]interface{}{
				"type":        "integer",
				"description": "Maximum number of search results to return (1-20, default 5).",
			},
		},
		"required": []string{"query"},
	}

	webFetchSchema := map[string]interface{}{
		"type": "object",
		"properties": map[string]interface{}{
			"url": map[string]interface{}{
				"type":        "string",
				"description": "The target HTTP or HTTPS URL to fetch content from.",
			},
			"mode": map[string]interface{}{
				"type":        "string",
				"enum":        []string{"auto", "raw", "extract"},
				"description": "Operational fetching mode. 'auto' (default) parses HTML into readable text with dynamic fallback; 'raw' returns the direct body without HTML parsing (recommended for code, scripts, configs, JSON); 'extract' queries Tavily Extract directly for heavy dynamic SPAs or if 'auto' failed to capture needed content). All modes truncate output to 16KB.",
			},
		},
		"required": []string{"url"},
	}

	recallMemorySchema := map[string]interface{}{
		"type": "object",
		"properties": map[string]interface{}{
			"query": map[string]interface{}{
				"type":        "string",
				"description": "Search query to recall past conversations, topics, facts, episodes, or discussions from long-term memory. Optional when chunk_id, start_seq, or end_seq is provided.",
			},
			"chunk_id": map[string]interface{}{
				"type":        "string",
				"description": "Optional exact chunk_id (e.g. 'chunk_townhall_1_33') or episode_id (e.g. 'ep_townhall_1_33') to retrieve raw conversation chunks directly.",
			},
			"start_seq": map[string]interface{}{
				"type":        "integer",
				"description": "Optional starting message sequence number to retrieve raw conversation chunks overlapping [start_seq, end_seq].",
			},
			"end_seq": map[string]interface{}{
				"type":        "integer",
				"description": "Optional ending message sequence number to retrieve raw conversation chunks overlapping [start_seq, end_seq].",
			},
			"limit": map[string]interface{}{
				"type":        "integer",
				"description": "Maximum number of memory passages to retrieve (1-10, default 5).",
			},
		},
	}

	allowedNetworkModes := []string{"none", "restricted"}
	if r.sandboxManager != nil {
		allowedNetworkModes = r.sandboxManager.AllowedNetworkModes()
	}

	var networkDescriptions []string
	for _, m := range allowedNetworkModes {
		switch strings.ToLower(m) {
		case "none":
			networkDescriptions = append(networkDescriptions, "'none' (default, completely offline)")
		case "restricted":
			networkDescriptions = append(networkDescriptions, "'restricted' (access limited to whitelisted domains)")
		case "full":
			networkDescriptions = append(networkDescriptions, "'full' (unrestricted internet access)")
		}
	}
	networkDesc := "Network access level. Permitted modes on this server: " + strings.Join(networkDescriptions, ", ") + ". Request minimal permissions needed to achieve the task."

	var availableDrivers []string
	hasDocker := false
	if r.sandboxManager != nil {
		probeCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		drivers := r.sandboxManager.AvailableDrivers(probeCtx)
		cancel()
		for _, d := range drivers {
			ds := string(d)
			availableDrivers = append(availableDrivers, ds)
			if d == sandbox.DriverDocker {
				hasDocker = true
			}
		}
	}

	var driverDescs []string
	for _, d := range availableDrivers {
		switch sandbox.DriverType(d) {
		case sandbox.DriverBwrap:
			driverDescs = append(driverDescs, "'bwrap' (fast local isolation via Bubblewrap)")
		case sandbox.DriverDocker:
			driverDescs = append(driverDescs, "'docker' (container isolation)")
		default:
			driverDescs = append(driverDescs, fmt.Sprintf("'%s'", d))
		}
	}
	driverDesc := "Sandbox driver."
	if len(driverDescs) > 0 {
		driverDesc = "Sandbox driver: " + strings.Join(driverDescs, " or ") + "."
	}

	reqProps := map[string]interface{}{
		"driver": map[string]interface{}{
			"type":        "string",
			"enum":        availableDrivers,
			"description": driverDesc,
		},
		"network": map[string]interface{}{
			"type":        "string",
			"enum":        allowedNetworkModes,
			"description": networkDesc,
		},
		"domains": map[string]interface{}{
			"type": "array",
			"items": map[string]interface{}{
				"type": "string",
			},
			"description": "List of domains to allow when network is 'restricted' (e.g. ['pypi.org', 'files.pythonhosted.org']). If internet access for dependencies or APIs is required, provide the specific domains needed.",
		},
		"mounts": map[string]interface{}{
			"type": "array",
			"items": map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"path": map[string]interface{}{
						"type":        "string",
						"description": "Relative directory path inside your private workspace (e.g. '.' for whole workspace, or 'project1' for a specific subdirectory).",
					},
					"read_only": map[string]interface{}{
						"type":        "boolean",
						"description": "Whether the mount is read-only (default false).",
					},
				},
				"required": []string{"path"},
			},
			"description": "Subdirectories or whole workspace ('.') in your user workspace to mount into the sandbox.",
		},
		"lifetime_minutes": map[string]interface{}{
			"type":        "integer",
			"description": "Requested sandbox lifetime in minutes (1-30, default 30).",
		},
		"reason": map[string]interface{}{
			"type":        "string",
			"description": "Plain explanation to the user describing why the sandbox and each requested permission are needed.",
		},
	}
	if hasDocker {
		reqProps["image"] = map[string]interface{}{
			"type":        "string",
			"description": "Container image name when using 'docker' (e.g. 'alpine:latest', 'golang:alpine', 'python:3.11-slim', 'node:20-slim').",
		}
	}

	sandboxRequestSchema := map[string]interface{}{
		"type":       "object",
		"properties": reqProps,
		"required":   []string{"driver", "reason"},
	}

	sandboxExecSchema := map[string]interface{}{
		"type": "object",
		"properties": map[string]interface{}{
			"command": map[string]interface{}{
				"type":        "string",
				"description": "Shell command line to execute inside your active sandbox. IMPORTANT: Use one-shot, non-interactive commands only (do NOT use TUI tools like nano, vim, top, or interactive prompts).",
			},
			"description": map[string]interface{}{
				"type":        "string",
				"description": "Short one-line description of what this command runs or accomplishes in the sandbox (e.g. 'Running test suite', 'Calculating factorial of 6', 'Installing dependencies'). Used to report real-time progress to the user.",
			},
			"timeout_seconds": map[string]interface{}{
				"type":        "integer",
				"description": "Command execution timeout in seconds (default 30, min 5, max 600). Specify a higher limit for long-running commands like tests or builds.",
			},
		},
		"required": []string{"command", "description"},
	}

	sandboxDestroySchema := map[string]interface{}{
		"type":       "object",
		"properties": map[string]interface{}{},
	}

	utcNowSchema := map[string]interface{}{
		"type":       "object",
		"properties": map[string]interface{}{},
	}

	r.toolDefinitions = []openai.Tool{
		{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "web_search",
				Description: "Search the live web for current information, news, documentation, and facts. When using results from this tool in your response, always cite sources and include the original markdown links [Title](URL) provided in the search results.",
				Parameters:  webSearchSchema,
			},
		},
		{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "web_fetch",
				Description: "Fetch and extract text content from a web page URL or raw text/code file. Supports 3 modes: 'auto' (default: parses HTML into clean readable text with dynamic fallback), 'raw' (recommended for raw code, scripts, JSON, or configs without HTML parsing), and 'extract' (uses Tavily Extract directly for heavy dynamic SPAs or if 'auto' failed to capture needed content). All outputs are capped at 16KB.",
				Parameters:  webFetchSchema,
			},
		},
		{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "recall_memory",
				Description: "Recall relevant past conversation history, discussions, topics, and episode navigation summaries from long-term memory. Provide 'query' for search, or 'chunk_id' / 'start_seq' / 'end_seq' to retrieve exact raw chunks. Episode summaries labeled [Model-Derived Episode Summary | seq <start>-<end>] are navigation indexes only; only when a summary is relevant and you need exact details, inspect its raw chunks (skip irrelevant summaries).",
				Parameters:  recallMemorySchema,
			},
		},
		{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        UTCTimeToolName,
				Description: "Return the current UTC date and time (RFC3339, Unix timestamp, and weekday). Use this when you need to know the current date or time.",
				Parameters:  utcNowSchema,
			},
		},
	}

	schedTools := scheduleToolDefinitions()
	var sandboxTools []openai.Tool
	if len(availableDrivers) > 0 {
		sandboxTools = append(sandboxTools, openai.Tool{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "sandbox_request",
				Description: "Request creation of a secure isolated execution sandbox. Consider what you need to achieve the task and request appropriate permissions and allowed domains, keeping them minimal for the task. The human user must explicitly approve your request before the sandbox is created. Available only in 1-on-1 direct messages.",
				Parameters:  sandboxRequestSchema,
			},
		})
	}
	sandboxTools = append(sandboxTools,
		openai.Tool{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "sandbox_exec",
				Description: fmt.Sprintf("Execute a shell command inside your active sandbox. Output (stdout, stderr, exit code) is returned upon completion, truncated to a maximum of %dKB per stream. If expected output can be more than %dKB, pipe it to a file when a volume is mounted. Use non-interactive, one-shot commands only. Provide a short one-line description of what is being run to report progress to the user.", sandbox.DefaultMaxOutputBytes/1024, sandbox.DefaultMaxOutputBytes/1024),
				Parameters:  sandboxExecSchema,
			},
		},
		openai.Tool{
			Type: openai.ToolTypeFunction,
			Function: &openai.FunctionDefinition{
				Name:        "sandbox_destroy",
				Description: "Explicitly terminate and tear down your active sandbox when finished or when permissions/domains need to be reconfigured with sandbox_request, freeing system resources.",
				Parameters:  sandboxDestroySchema,
			},
		},
	)

	dmTools := make([]openai.Tool, 0, len(r.toolDefinitions)+len(schedTools)+len(sandboxTools))
	dmTools = append(dmTools, r.toolDefinitions...)
	dmTools = append(dmTools, schedTools...)
	if r.sandboxManager != nil {
		dmTools = append(dmTools, sandboxTools...)
	}
	r.dmToolDefinitions = dmTools
	r.knowledgeToolDefs = r.knowledgeToolDefinitions()
}

// ToolDefinitions returns the cached slice of OpenAI tool definitions (for Townhall / public chats).
func (r *Registry) ToolDefinitions() []openai.Tool {
	return r.toolDefinitions
}

// ToolDefinitionsForSession returns tool definitions tailored to the session.
// In DM chats, scheduler tools and optional sandbox tools are included.
// Knowledge tools (propose/discover/load for memories and skills) are only included in
// interactive DM chats and excluded from scheduled background runs.
// When the user already has an active running sandbox, sandbox_request is excluded
// so the agent interacts with the active sandbox rather than requesting a redundant one.
// In Townhall, only base tools (search, fetch, recall) are provided.
func (r *Registry) ToolDefinitionsForSession(session ChatSessionContext) []openai.Tool {
	return r.ToolDefinitionsForSessionContext(context.Background(), session)
}

// ToolDefinitionsForSessionContext returns tool definitions tailored to the session using ctx
// to gate empty memory/skill read tools when the session's knowledge store has 0 active items.
func (r *Registry) ToolDefinitionsForSessionContext(ctx context.Context, session ChatSessionContext) []openai.Tool {
	if ctx == nil {
		ctx = context.Background()
	}
	var tools []openai.Tool
	if session.IsDM {
		tools = make([]openai.Tool, 0, len(r.dmToolDefinitions)+len(r.knowledgeToolDefs)+3)
		var sbx *sandbox.UserSandbox
		hasSbx := false
		if r.sandboxManager != nil && session.UserID != "" {
			sbx, hasSbx = r.sandboxManager.GetStatus(session.UserID)
		}
		sbxRunning := hasSbx && sbx != nil && sbx.Status == sandbox.StatusRunning
		sbxPending := hasSbx && sbx != nil && (sbx.Status == sandbox.StatusPendingApproval || sbx.Status == sandbox.StatusCreating)

		for _, t := range r.dmToolDefinitions {
			name := ""
			if t.Function != nil {
				name = t.Function.Name
			}
			switch {
			case sbxRunning && name == "sandbox_request":
				continue
			case sbxPending && (name == "sandbox_request" || name == "sandbox_exec" || name == "sandbox_destroy"):
				continue
			case !sbxRunning && !sbxPending && (name == "sandbox_exec" || name == "sandbox_destroy"):
				continue
			}
			tools = append(tools, t)
		}
		if sbxRunning {
			tools = append(tools, r.attachmentToolDefinitions()...)
		}
		if !session.IsScheduled {
			tools = append(tools, r.knowledgeToolDefinitionsForSession(ctx, session)...)
		}
	} else {
		tools = make([]openai.Tool, 0, len(r.toolDefinitions)+2)
		tools = append(tools, r.toolDefinitions...)
	}

	if r.taskHistoryProvider != nil && strings.TrimSpace(session.FSMRunID) != "" {
		tools = append(tools, RecallTaskHistoryToolDefinition())
	}
	if session.SupportsInteractiveUI && !session.IsScheduled {
		tools = append(tools, AskUserToolDefinition())
	}
	return tools
}

func (r *Registry) knowledgeToolDefinitionsForSession(ctx context.Context, session ChatSessionContext) []openai.Tool {
	if r.knowledgeStoreProvider == nil || strings.TrimSpace(session.ChatID) == "" {
		return r.knowledgeToolDefs
	}
	kStore, err := r.knowledgeStoreProvider.GetKnowledgeStore(ctx, session.ChatID, session.IsDM)
	if err != nil || kStore == nil {
		return r.knowledgeToolDefs
	}
	var counts knowledge.KnowledgeCounts
	if strings.TrimSpace(session.UserID) != "" {
		counts, err = kStore.ActiveCountsForOwner(ctx, session.ChatID, session.UserID)
	} else {
		counts, err = kStore.ActiveCounts(ctx, session.ChatID)
	}
	if err != nil {
		return r.knowledgeToolDefs
	}

	filtered := make([]openai.Tool, 0, len(r.knowledgeToolDefs))
	for _, toolDef := range r.knowledgeToolDefs {
		if toolDef.Function == nil {
			continue
		}
		switch toolDef.Function.Name {
		case "discover_memories", "load_memory":
			if counts.MemoryCount == 0 {
				continue
			}
		case "discover_skills", "load_skill":
			if counts.SkillCount == 0 {
				continue
			}
		}
		filtered = append(filtered, toolDef)
	}
	return filtered
}

// ToolDefinitionsForChat returns tool definitions for a given chat session context.
func (r *Registry) ToolDefinitionsForChat(ctx context.Context, chatID string, isDM bool) []openai.Tool {
	session, ok := ChatSessionFromContext(ctx)
	if !ok {
		session = NewChatSessionContext(chatID, "", isDM, r.knowledgeLimits)
	} else {
		if session.ChatID == "" {
			session.ChatID = chatID
		}
		session.IsDM = isDM
		if session.KnowledgeBudget == nil {
			session.KnowledgeBudget = NewKnowledgeBudgetTracker(r.knowledgeLimits)
		}
	}
	return r.ToolDefinitionsForSessionContext(ctx, session)
}

// WebSearchArgs defines arguments for the web_search tool.
type WebSearchArgs struct {
	Query       string `json:"query"`
	SearchDepth string `json:"search_depth,omitempty"`
	MaxResults  int    `json:"max_results,omitempty"`
}

// WebFetchArgs defines arguments for the web_fetch tool.
type WebFetchArgs struct {
	URL  string `json:"url"`
	Mode string `json:"mode,omitempty"`
}

// RecallMemoryArgs defines arguments for the recall_memory tool.
type RecallMemoryArgs struct {
	Query    string `json:"query"`
	ChunkID  string `json:"chunk_id,omitempty"`
	StartSeq *int64 `json:"start_seq,omitempty"`
	EndSeq   *int64 `json:"end_seq,omitempty"`
	Limit    int    `json:"limit,omitempty"`
}

// Execute dispatches a tool execution by function name and arguments JSON.
func (r *Registry) Execute(ctx context.Context, name string, argsJSON string) (string, error) {
	switch name {
	case "web_search":
		return r.executeWebSearch(ctx, argsJSON)
	case "web_fetch":
		return r.executeWebFetch(ctx, argsJSON)
	case "recall_memory":
		return r.executeRecallMemory(ctx, argsJSON)
	case "sandbox_request":
		return r.executeSandboxRequest(ctx, argsJSON)
	case "sandbox_exec":
		return r.executeSandboxExec(ctx, argsJSON)
	case "sandbox_destroy":
		return r.executeSandboxDestroy(ctx, argsJSON)
	case "sandbox_download_attachment":
		return r.executeSandboxDownloadAttachment(ctx, argsJSON)
	case "sandbox_upload_attachment":
		return r.executeSandboxUploadAttachment(ctx, argsJSON)
	case "schedule_task":
		return r.executeScheduleTask(ctx, argsJSON)
	case "list_schedules":
		return r.executeListSchedules(ctx, argsJSON)
	case "cancel_schedule":
		return r.executeCancelSchedule(ctx, argsJSON)
	case "propose_memory":
		return r.executeProposeMemory(ctx, argsJSON)
	case "discover_memories":
		return r.executeDiscoverMemories(ctx, argsJSON)
	case "load_memory":
		return r.executeLoadMemory(ctx, argsJSON)
	case "propose_skill":
		return r.executeProposeSkill(ctx, argsJSON)
	case "discover_skills":
		return r.executeDiscoverSkills(ctx, argsJSON)
	case "load_skill":
		return r.executeLoadSkill(ctx, argsJSON)
	case AskUserToolName:
		return r.executeAskUser(ctx, argsJSON)
	case RecallTaskHistoryToolName:
		return r.executeRecallTaskHistory(ctx, argsJSON)
	case UTCTimeToolName:
		return r.executeUTCNow(ctx, argsJSON)
	default:
		return "", fmt.Errorf("unknown tool: %s", name)
	}
}

// UTCTimeToolName is the registered tool name for querying the current UTC time.
const UTCTimeToolName = "utc_now"

func (r *Registry) executeUTCNow(_ context.Context, _ string) (string, error) {
	now := time.Now().UTC()
	payload := struct {
		UTC     string `json:"utc"`
		Unix    int64  `json:"unix"`
		Weekday string `json:"weekday"`
	}{
		UTC:     now.Format(time.RFC3339),
		Unix:    now.Unix(),
		Weekday: now.Weekday().String(),
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("failed to marshal utc_now response: %w", err)
	}
	return string(b), nil
}

// MaxRecallMemoryResponseBytes caps the total serialized JSON response of recall_memory to 16 KiB.
const MaxRecallMemoryResponseBytes = 16 * 1024

func (r *Registry) executeRecallMemory(ctx context.Context, argsJSON string) (string, error) {
	if r.memoryManager == nil {
		return "", errors.New("memory manager is not configured")
	}

	var args RecallMemoryArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", fmt.Errorf("failed to parse arguments: %w", err)
	}

	args.Query = strings.TrimSpace(args.Query)
	args.ChunkID = strings.TrimSpace(args.ChunkID)
	isRawLookup := args.ChunkID != "" || args.StartSeq != nil || args.EndSeq != nil
	if args.Query == "" && !isRawLookup {
		return "", errors.New("query cannot be empty (or provide chunk_id, start_seq, or end_seq)")
	}

	limit := args.Limit
	if limit <= 0 {
		limit = 5
	}
	if limit > 10 {
		limit = 10
	}

	session, _ := ChatSessionFromContext(ctx)
	chatID := session.ChatID
	if chatID == "" {
		chatID = "townhall"
	}
	isDM := session.IsDM
	if chatID == "townhall" {
		isDM = false
	}

	var (
		items []memory.MemoryItem
		err   error
	)

	if isRawLookup {
		items, err = r.memoryManager.GetRawChunks(ctx, chatID, isDM, memory.RawChunkQuery{
			ChunkID:  args.ChunkID,
			StartSeq: args.StartSeq,
			EndSeq:   args.EndSeq,
			Limit:    limit,
		})
		if err != nil {
			return "", fmt.Errorf("memory chunk lookup error: %w", err)
		}
		slog.Info("executed recall_memory raw chunk lookup", "chunk_id", args.ChunkID, "start_seq", args.StartSeq, "end_seq", args.EndSeq, "hits", len(items))
	} else {
		items, err = r.memoryManager.Search(ctx, args.Query, chatID, isDM, limit)
		if err != nil {
			return "", fmt.Errorf("memory search error: %w", err)
		}
		slog.Info("executed recall_memory", "query", args.Query, "hits", len(items))
	}

	items = deduplicateRecallMemoryItems(items)

	return marshalBoundedRecallMemoryResponse(args.Query, args.ChunkID, items)
}

func deduplicateRecallMemoryItems(items []memory.MemoryItem) []memory.MemoryItem {
	if len(items) <= 1 {
		return items
	}
	seenIDs := make(map[string]struct{}, len(items))
	seenEpisodeItems := make(map[string]struct{}, len(items))
	out := make([]memory.MemoryItem, 0, len(items))
	for _, it := range items {
		if _, ok := seenIDs[it.ID]; ok {
			continue
		}
		if it.Kind == "episode" && it.EpisodeID != "" {
			if _, ok := seenEpisodeItems[it.EpisodeID]; ok {
				continue
			}
			seenEpisodeItems[it.EpisodeID] = struct{}{}
		}
		seenIDs[it.ID] = struct{}{}
		out = append(out, it)
	}
	return out
}

func formatRecallMemoryResults(items []memory.MemoryItem) string {
	var sb strings.Builder
	var chunkItems, episodeItems []memory.MemoryItem
	for _, item := range items {
		if item.Kind == "episode" {
			episodeItems = append(episodeItems, item)
		} else {
			chunkItems = append(chunkItems, item)
		}
	}

	if len(chunkItems) > 0 {
		sb.WriteString("### Recalled Conversation Chunks:\n")
		for _, item := range chunkItems {
			var timeRange string
			if item.StartTime > 0 && item.EndTime > 0 {
				startT := time.Unix(item.StartTime, 0).UTC().Format("2006-01-02 15:04:05")
				endT := time.Unix(item.EndTime, 0).UTC().Format("2006-01-02 15:04:05")
				timeRange = fmt.Sprintf(" (%s to %s UTC)", startT, endT)
			} else if item.StartTime > 0 {
				timeRange = fmt.Sprintf(" (%s UTC)", time.Unix(item.StartTime, 0).UTC().Format("2006-01-02 15:04:05"))
			}

			seqRange := fmt.Sprintf("seq %d-%d", item.StartSeq, item.EndSeq)
			if item.StartSeq == item.EndSeq {
				seqRange = fmt.Sprintf("seq %d", item.StartSeq)
			}

			fmt.Fprintf(&sb, "\n--- %s [%s]%s ---\n", item.Source, seqRange, timeRange)
			if item.EpisodeID != "" {
				fmt.Fprintf(&sb, "[Raw Conversation Chunk | chunk_id: %s | episode_id: %s]\n", item.ID, item.EpisodeID)
			} else {
				fmt.Fprintf(&sb, "[Raw Conversation Chunk | chunk_id: %s]\n", item.ID)
			}
			fmt.Fprintf(&sb, "%s\n", strings.TrimSpace(item.Content))
		}
	}

	if len(episodeItems) > 0 {
		if sb.Len() > 0 {
			sb.WriteString("\n")
		}
		sb.WriteString("### Matching Episode Navigation Summaries:\n")
		for _, item := range episodeItems {
			fmt.Fprintf(&sb, "\n--- %s [seq %d-%d] ---\n%s\n", item.Source, item.StartSeq, item.EndSeq, strings.TrimSpace(item.Content))
		}
	}

	return strings.TrimSpace(sb.String())
}

func sanitizeBoundedMemoryItemMetadata(it memory.MemoryItem, maxSliceItems, maxElemBytes int) (memory.MemoryItem, bool) {
	// Never truncate lookup identifiers (ID, EpisodeID, ChatID, SourceChunkIDs) with "...";
	// if identifier pointers alone are pathologically large, drop the item rather than emitting broken pointers.
	idBytes := len(it.ID) + len(it.EpisodeID) + len(it.ChatID)
	for _, cid := range it.SourceChunkIDs {
		idBytes += len(cid)
	}
	if idBytes > 2048 {
		return memory.MemoryItem{}, false
	}
	if len(it.SourceChunkIDs) > 0 {
		copiedChunks := make([]string, len(it.SourceChunkIDs))
		copy(copiedChunks, it.SourceChunkIDs)
		it.SourceChunkIDs = copiedChunks
	}
	it.Source = truncateUTF8String(it.Source, 64)
	it.TaskStatus = truncateUTF8String(it.TaskStatus, 64)
	it.Participants = boundStringElements(it.Participants, maxSliceItems, maxElemBytes)
	it.TopicTags = boundStringElements(it.TopicTags, maxSliceItems, maxElemBytes)
	return it, true
}

func boundStringElements(in []string, maxItems, maxElemBytes int) []string {
	if len(in) == 0 {
		return nil
	}
	n := len(in)
	if n > maxItems {
		n = maxItems
	}
	out := make([]string, n)
	for i := 0; i < n; i++ {
		out[i] = truncateUTF8String(in[i], maxElemBytes)
	}
	return out
}

func formatBoundedEpisodeContent(item memory.MemoryItem, maxBytes int) (string, bool) {
	header := fmt.Sprintf("[Model-Derived Episode Summary | seq %d-%d]", item.StartSeq, item.EndSeq)
	chunksLine := ""
	if len(item.SourceChunkIDs) > 0 {
		chunksLine = fmt.Sprintf("Source Chunks: %s\n", strings.Join(item.SourceChunkIDs, ", "))
	}
	note := "(Note: Navigation summary only — if this episode is relevant and you need exact details, inspect its raw chunks via recall_memory with start_seq/end_seq or chunk_id.)"
	mandatoryBytes := len(header) + 1 + len(chunksLine) + len(note)
	if maxBytes < mandatoryBytes {
		return "", false
	}

	if len(item.Content) <= maxBytes && strings.HasPrefix(item.Content, header) {
		return item.Content, true
	}

	remaining := maxBytes - mandatoryBytes
	var b strings.Builder
	b.WriteString(header)
	b.WriteString("\n")
	b.WriteString(chunksLine)
	if remaining > 16 {
		body := strings.TrimSpace(item.Content)
		if strings.HasPrefix(body, header) {
			body = strings.TrimSpace(strings.TrimPrefix(body, header))
		}
		if idx := strings.Index(body, "(Note: Navigation summary only"); idx >= 0 {
			body = strings.TrimSpace(body[:idx])
		}
		if body != "" {
			b.WriteString(truncateUTF8String(body, remaining-1))
			b.WriteString("\n")
		}
	}
	b.WriteString(note)
	return b.String(), true
}

func marshalBoundedRecallMemoryResponse(query, chunkID string, items []memory.MemoryItem) (string, error) {
	boundedQuery := truncateUTF8String(query, 256)
	boundedChunkID := truncateUTF8String(chunkID, 512)

	if len(items) == 0 {
		payload := map[string]interface{}{
			"query":    boundedQuery,
			"count":    0,
			"memories": []interface{}{},
			"message":  "No relevant memories found in long-term memory for the given query.",
		}
		if boundedChunkID != "" {
			payload["chunk_id"] = boundedChunkID
		}
		respBytes, err := json.Marshal(payload)
		if err != nil {
			return "", fmt.Errorf("failed to format memory response: %w", err)
		}
		return string(respBytes), nil
	}

	// Sanitize display metadata on all items upfront while preserving exact lookup identifiers
	sanitized := make([]memory.MemoryItem, 0, len(items))
	for _, it := range items {
		if cleaned, ok := sanitizeBoundedMemoryItemMetadata(it, 8, 64); ok {
			sanitized = append(sanitized, cleaned)
		}
	}

	if len(sanitized) == 0 {
		fallback := map[string]interface{}{
			"query":     boundedQuery,
			"count":     0,
			"memories":  []interface{}{},
			"truncated": true,
			"message":   "Memory results exceeded the 16 KiB response budget; retry with a narrower query, chunk_id, or start_seq/end_seq.",
		}
		respBytes, _ := json.Marshal(fallback)
		return string(respBytes), nil
	}

	buildPayload := func(cur []memory.MemoryItem) ([]byte, error) {
		payload := map[string]interface{}{
			"query":             boundedQuery,
			"count":             len(cur),
			"memories":          cur,
			"formatted_results": formatRecallMemoryResults(cur),
		}
		if boundedChunkID != "" {
			payload["chunk_id"] = boundedChunkID
		}
		return json.Marshal(payload)
	}

	respBytes, err := buildPayload(sanitized)
	if err != nil {
		return "", fmt.Errorf("failed to format memory response: %w", err)
	}
	if len(respBytes) <= MaxRecallMemoryResponseBytes {
		return string(respBytes), nil
	}

	// Iteratively shrink item contents (preserving raw chunks ahead of episode summaries, and dropping episodes if their mandatory header cannot fit)
	perItemBudget := (MaxRecallMemoryResponseBytes / (len(sanitized) * 2)) - 256
	if perItemBudget < 256 {
		perItemBudget = 256
	}

	var working []memory.MemoryItem
	for attempt := 0; attempt < 6; attempt++ {
		working = make([]memory.MemoryItem, 0, len(sanitized))
		for _, orig := range sanitized {
			it, ok := sanitizeBoundedMemoryItemMetadata(orig, 4, 48)
			if !ok {
				continue
			}
			if it.Kind == "episode" {
				epBudget := perItemBudget
				if epBudget > 512 {
					epBudget = 512
				}
				formattedEp, ok := formatBoundedEpisodeContent(it, epBudget)
				if !ok {
					// Omit the episode rather than truncating its mandatory trust header
					continue
				}
				it.Content = formattedEp
			} else {
				it.Content = truncateUTF8String(it.Content, perItemBudget)
			}
			working = append(working, it)
		}

		respBytes, err = buildPayload(working)
		if err != nil {
			return "", fmt.Errorf("failed to format memory response: %w", err)
		}
		if len(respBytes) <= MaxRecallMemoryResponseBytes {
			return string(respBytes), nil
		}
		perItemBudget /= 2
		if perItemBudget < 64 {
			perItemBudget = 64
		}
	}

	// Drop trailing items (dropping episode items before raw chunk items) until <= 16 KiB
	for len(working) > 1 && len(respBytes) > MaxRecallMemoryResponseBytes {
		droppedEp := false
		for i := len(working) - 1; i >= 0; i-- {
			if working[i].Kind == "episode" {
				working = append(working[:i], working[i+1:]...)
				droppedEp = true
				break
			}
		}
		if !droppedEp {
			working = working[:len(working)-1]
		}
		respBytes, err = buildPayload(working)
		if err != nil {
			return "", fmt.Errorf("failed to format memory response: %w", err)
		}
	}

	if len(respBytes) > MaxRecallMemoryResponseBytes {
		fallback := map[string]interface{}{
			"query":     boundedQuery,
			"count":     0,
			"memories":  []interface{}{},
			"truncated": true,
			"message":   "Memory results exceeded the 16 KiB response budget; retry with a narrower query, chunk_id, or start_seq/end_seq.",
		}
		respBytes, _ = json.Marshal(fallback)
	}
	return string(respBytes), nil
}

func truncateUTF8String(s string, maxBytes int) string {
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
	return s[:cut] + "..."
}

func (r *Registry) executeWebSearch(ctx context.Context, argsJSON string) (string, error) {
	var args WebSearchArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", ClassifyWebSearchError(fmt.Errorf("failed to parse arguments: %w", err))
	}

	args.Query = strings.TrimSpace(args.Query)
	if args.Query == "" {
		return "", ClassifyWebSearchError(errors.New("query cannot be empty"))
	}

	searchDepth := strings.ToLower(strings.TrimSpace(args.SearchDepth))
	if searchDepth != "" && searchDepth != "basic" && searchDepth != "advanced" {
		return "", ClassifyWebSearchError(fmt.Errorf("invalid search_depth %q: must be 'basic' or 'advanced'", args.SearchDepth))
	}

	maxResults := args.MaxResults
	if maxResults <= 0 {
		maxResults = websearch.DefaultMaxResults
	} else if maxResults > websearch.MaxAllowedResults {
		maxResults = websearch.MaxAllowedResults
	}

	if r.webSearchService != nil {
		resp, err := r.webSearchService.Search(ctx, websearch.SearchRequest{
			Query:       args.Query,
			SearchDepth: searchDepth,
			MaxResults:  maxResults,
		})
		if err != nil {
			return "", ClassifyWebSearchError(fmt.Errorf("search error: %w", err))
		}

		payload := map[string]interface{}{
			"query":       resp.Query,
			"answer":      resp.Answer,
			"results":     resp.Results,
			"provider":    resp.Provider,
			"coverage":    resp.Coverage,
			"instruction": "When presenting these search findings to the user, cite your sources with original markdown links [Title](URL) from the results.",
		}
		if resp.FallbackReason != "" {
			payload["fallback_reason"] = resp.FallbackReason
		}

		respBytes, err := json.Marshal(payload)
		if err != nil {
			return "", ClassifyWebSearchError(fmt.Errorf("failed to format search response: %w", err))
		}
		return string(respBytes), nil
	}

	if r.tavilyClient == nil {
		return "", ClassifyWebSearchError(errors.New("web search is not configured"))
	}

	req := tavily.SearchRequest{
		Query:         args.Query,
		SearchDepth:   searchDepth,
		MaxResults:    maxResults,
		IncludeAnswer: true,
	}

	resp, err := r.tavilyClient.Search(ctx, req)
	if err != nil {
		return "", sanitizeTavilyToolError("web_search", "search error", err)
	}

	payload := map[string]interface{}{
		"query":       resp.Query,
		"answer":      resp.Answer,
		"results":     resp.Results,
		"provider":    websearch.ProviderTavily,
		"coverage":    websearch.CoverageWeb,
		"instruction": "When presenting these search findings to the user, cite your sources with original markdown links [Title](URL) from the results.",
	}

	respBytes, err := json.Marshal(payload)
	if err != nil {
		return "", ClassifyWebSearchError(fmt.Errorf("failed to format search response: %w", err))
	}

	return string(respBytes), nil
}

func sanitizeTavilyToolError(toolName, prefix string, err error) error {
	var apiErr *tavily.APIError
	if errors.As(err, &apiErr) {
		return NewToolError(toolName, fmt.Errorf("%s: upstream status %d", prefix, apiErr.StatusCode), apiErr.IsRetryable())
	}
	if toolName == "web_fetch" {
		return ClassifyWebFetchError(fmt.Errorf("%s: %w", prefix, err))
	}
	return ClassifyWebSearchError(fmt.Errorf("%s: %w", prefix, err))
}

func (r *Registry) executeWebFetch(ctx context.Context, argsJSON string) (string, error) {
	var args WebFetchArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", ClassifyWebFetchError(fmt.Errorf("failed to parse arguments: %w", err))
	}

	args.URL = strings.TrimSpace(args.URL)
	if args.URL == "" {
		return "", ClassifyWebFetchError(errors.New("url cannot be empty"))
	}

	mode := strings.ToLower(strings.TrimSpace(args.Mode))
	if mode == "" {
		mode = "auto"
	}

	switch mode {
	case "extract":
		return r.executeFetchExtractMode(ctx, args.URL)
	case "raw":
		return r.executeFetchRawMode(ctx, args.URL)
	case "auto":
		return r.executeFetchAutoMode(ctx, args.URL)
	default:
		return "", ClassifyWebFetchError(fmt.Errorf("invalid mode %q: supported modes are 'auto', 'raw', and 'extract'", mode))
	}
}

// marshalWebFetchPayload fits the complete JSON result inside the tool context budget.
func marshalWebFetchPayload(payload map[string]any) ([]byte, error) {
	encoded, err := json.Marshal(payload)
	if err != nil || len(encoded) <= webfetch.MaxContentSize {
		return encoded, err
	}
	content, ok := payload["content"].(string)
	if !ok {
		return nil, errors.New("oversized web fetch result without text content")
	}
	content = strings.TrimSuffix(content, webfetch.TruncationNotice)
	payload["content"] = webfetch.TruncationNotice
	best, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	if len(best) > webfetch.MaxContentSize {
		return nil, errors.New("oversized web fetch metadata")
	}
	lo, hi := 0, min(len(content), webfetch.MaxContentSize-len(best))
	for lo <= hi {
		mid := lo + (hi-lo)/2
		payload["content"] = webfetch.TruncateUTF8Bytes(content, mid) + webfetch.TruncationNotice
		candidate, err := json.Marshal(payload)
		if err != nil {
			return nil, err
		}
		if len(candidate) <= webfetch.MaxContentSize {
			best = candidate
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return best, nil
}

func (r *Registry) executeFetchExtractMode(ctx context.Context, targetURL string) (string, error) {
	if r.tavilyClient == nil {
		return "", ClassifyWebFetchError(errors.New("tavily client is not configured for extract mode"))
	}

	resp, err := r.tavilyClient.Extract(ctx, targetURL)
	if err != nil {
		return "", sanitizeTavilyToolError("web_fetch", "extract error", err)
	}

	if len(resp.Results) == 0 {
		if len(resp.FailedResults) > 0 {
			return "", ClassifyWebFetchError(errors.New("extract failed for requested url"))
		}
		return "", ClassifyWebFetchError(fmt.Errorf("no content extracted from %s", targetURL))
	}

	res := resp.Results[0]
	truncatedContent := webfetch.TruncateText(res.RawContent, len(res.RawContent) > webfetch.MaxContentSize)

	payload := map[string]interface{}{
		"url":     res.URL,
		"mode":    "extract",
		"content": truncatedContent,
	}

	respBytes, err := marshalWebFetchPayload(payload)
	if err != nil {
		return "", ClassifyWebFetchError(fmt.Errorf("failed to format extract response: %w", err))
	}
	return string(respBytes), nil
}

func (r *Registry) executeFetchRawMode(ctx context.Context, targetURL string) (string, error) {
	fetchRes, err := webfetch.Fetch(ctx, targetURL, nil)
	if err != nil {
		return "", ClassifyWebFetchError(fmt.Errorf("fetch error: %w", err))
	}

	truncatedContent := webfetch.TruncateText(string(fetchRes.RawBody), fetchRes.Truncated || len(fetchRes.RawBody) > webfetch.MaxContentSize)

	payload := map[string]interface{}{
		"url":          fetchRes.URL,
		"mode":         "raw",
		"content_type": fetchRes.ContentType,
		"status_code":  fetchRes.StatusCode,
		"content":      truncatedContent,
	}

	respBytes, err := marshalWebFetchPayload(payload)
	if err != nil {
		return "", ClassifyWebFetchError(fmt.Errorf("failed to format raw fetch response: %w", err))
	}
	return string(respBytes), nil
}

func (r *Registry) executeFetchAutoMode(ctx context.Context, targetURL string) (string, error) {
	fetchRes, fetchErr := webfetch.Fetch(ctx, targetURL, nil)
	if fetchErr != nil {
		// If direct fetch fails and Tavily is available, try dynamic extraction
		if r.tavilyClient != nil {
			extractPayload, extractErr := r.executeFetchExtractMode(ctx, targetURL)
			if extractErr == nil {
				return extractPayload, nil
			}
		}
		return "", ClassifyWebFetchError(fmt.Errorf("fetch error: %w", fetchErr))
	}

	if webfetch.IsBinary(fetchRes.ContentType) {
		payload := map[string]interface{}{
			"url":          fetchRes.URL,
			"mode":         "auto",
			"content_type": fetchRes.ContentType,
			"status_code":  fetchRes.StatusCode,
			"content":      fmt.Sprintf("[Binary file of type %s (%d bytes). Direct display not supported; file download support will be added in a future update.]", fetchRes.ContentType, len(fetchRes.RawBody)),
		}
		respBytes, err := marshalWebFetchPayload(payload)
		if err != nil {
			return "", fmt.Errorf("failed to format response: %w", err)
		}
		return string(respBytes), nil
	}

	if !webfetch.IsHTML(fetchRes.ContentType) {
		truncatedContent := webfetch.TruncateText(string(fetchRes.RawBody), fetchRes.Truncated || len(fetchRes.RawBody) > webfetch.MaxContentSize)
		payload := map[string]interface{}{
			"url":          fetchRes.URL,
			"mode":         "auto",
			"content_type": fetchRes.ContentType,
			"status_code":  fetchRes.StatusCode,
			"content":      truncatedContent,
		}
		respBytes, err := marshalWebFetchPayload(payload)
		if err != nil {
			return "", fmt.Errorf("failed to format response: %w", err)
		}
		return string(respBytes), nil
	}

	// HTML handling with readability and heuristics
	rResult, rErr := webfetch.ParseReadability(fetchRes.RawBody, fetchRes.URL)
	needsFallback, fallbackReason := webfetch.NeedsDynamicFallback(rResult, rErr, string(fetchRes.RawBody))

	if needsFallback {
		if r.tavilyClient != nil {
			extractResp, extractErr := r.tavilyClient.Extract(ctx, targetURL)
			if extractErr == nil && len(extractResp.Results) > 0 && strings.TrimSpace(extractResp.Results[0].RawContent) != "" {
				res := extractResp.Results[0]
				payload := map[string]interface{}{
					"url":             res.URL,
					"mode":            "auto",
					"source":          "tavily_extract",
					"fallback_reason": fallbackReason,
					"content":         webfetch.TruncateText(res.RawContent, len(res.RawContent) > webfetch.MaxContentSize),
				}
				respBytes, err := marshalWebFetchPayload(payload)
				if err != nil {
					return "", fmt.Errorf("failed to format extract response: %w", err)
				}
				return string(respBytes), nil
			}
		}

		// If Tavily is unconfigured or failed, return best-effort direct content with note
		var content string
		if rResult != nil && strings.TrimSpace(rResult.TextContent) != "" {
			content = rResult.TextContent + "\n\n[Note: Dynamic rendering fallback could not be executed: " + fallbackReason + "]"
		} else {
			content = string(fetchRes.RawBody) + "\n\n[Note: Dynamic rendering fallback could not be executed: " + fallbackReason + "]"
		}

		payload := map[string]interface{}{
			"url":             fetchRes.URL,
			"mode":            "auto",
			"source":          "direct_html_fallback",
			"fallback_reason": fallbackReason,
			"content":         webfetch.TruncateText(content, fetchRes.Truncated || len(content) > webfetch.MaxContentSize),
		}
		respBytes, err := marshalWebFetchPayload(payload)
		if err != nil {
			return "", fmt.Errorf("failed to format response: %w", err)
		}
		return string(respBytes), nil
	}

	// Direct Readability Succeeded
	payload := map[string]interface{}{
		"url":     fetchRes.URL,
		"mode":    "auto",
		"title":   webfetch.TruncateUTF8Bytes(rResult.Title, 512),
		"byline":  webfetch.TruncateUTF8Bytes(rResult.Byline, 512),
		"excerpt": webfetch.TruncateUTF8Bytes(rResult.Excerpt, 1024),
		"content": webfetch.TruncateText(rResult.TextContent, fetchRes.Truncated || len(rResult.TextContent) > webfetch.MaxContentSize),
	}

	respBytes, err := marshalWebFetchPayload(payload)
	if err != nil {
		return "", fmt.Errorf("failed to format readability response: %w", err)
	}
	return string(respBytes), nil
}

// SandboxRequestArgs defines arguments for the sandbox_request tool.
type SandboxRequestArgs struct {
	Driver  string   `json:"driver"`
	Image   string   `json:"image,omitempty"`
	Network string   `json:"network,omitempty"`
	Domains []string `json:"domains,omitempty"`
	Mounts  []struct {
		Path     string `json:"path"`
		ReadOnly bool   `json:"read_only,omitempty"`
	} `json:"mounts,omitempty"`
	LifetimeMinutes int    `json:"lifetime_minutes,omitempty"`
	Reason          string `json:"reason"`
}

// SandboxExecArgs defines arguments for the sandbox_exec tool.
type SandboxExecArgs struct {
	Command        string `json:"command"`
	Description    string `json:"description,omitempty"`
	TimeoutSeconds int    `json:"timeout_seconds,omitempty"`
}

func (r *Registry) executeSandboxRequest(ctx context.Context, argsJSON string) (string, error) {
	if r.sandboxManager == nil {
		return "", errors.New("sandbox execution is not configured on this server")
	}
	session, ok := ChatSessionFromContext(ctx)
	if !ok || !session.IsDM {
		return "", errors.New("sandbox tools are strictly available in 1-on-1 direct messages")
	}
	if session.UserID == "" {
		return "", errors.New("cannot determine user ID from chat session")
	}

	var args SandboxRequestArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", fmt.Errorf("failed to parse sandbox_request arguments: %w", err)
	}

	var mounts []sandbox.UserMount
	for _, m := range args.Mounts {
		mounts = append(mounts, sandbox.UserMount{
			RelativePath: m.Path,
			ReadOnly:     m.ReadOnly,
		})
	}

	netMode := sandbox.NetworkMode(strings.ToLower(strings.TrimSpace(args.Network)))
	if netMode == "" {
		netMode = sandbox.NetworkNone
	}

	params := sandbox.RequestParams{
		Driver:          sandbox.DriverType(strings.ToLower(strings.TrimSpace(args.Driver))),
		DockerImage:     strings.TrimSpace(args.Image),
		NetworkMode:     netMode,
		AllowedDomains:  args.Domains,
		Mounts:          mounts,
		LifetimeMinutes: args.LifetimeMinutes,
		Reason:          strings.TrimSpace(args.Reason),
	}

	sbx, err := r.sandboxManager.RequestSandbox(ctx, session.UserID, session.ChatID, params)
	if err != nil {
		return "", fmt.Errorf("sandbox request rejected: %w", err)
	}

	var card strings.Builder
	card.WriteString("🔒 **Sandbox Approval Requested**\n")
	fmt.Fprintf(&card, "• **Driver:** `%s`\n", sbx.Driver)
	if sbx.Driver == sandbox.DriverDocker && sbx.DockerImage != "" {
		fmt.Fprintf(&card, "• **Docker Image:** `%s`\n", sbx.DockerImage)
	}
	fmt.Fprintf(&card, "• **Network:** `%s`\n", sbx.Network.Mode)
	if len(sbx.Network.AllowedHosts) > 0 {
		fmt.Fprintf(&card, "• **Allowed Domains:** `%s`\n", strings.Join(sbx.Network.AllowedHosts, ", "))
	}
	if len(sbx.Mounts) > 0 {
		card.WriteString("• **Mounts:**\n")
		for _, m := range sbx.Mounts {
			ro := "read-write"
			if m.ReadOnly {
				ro = "read-only"
			}
			fmt.Fprintf(&card, "  - `%s` (%s)\n", m.RelativePath, ro)
		}
	} else {
		card.WriteString("• **Workspace Mount:** none (isolated scratch space)\n")
	}
	cleanReason := strings.ReplaceAll(strings.ReplaceAll(sbx.Reason, "\r", ""), "\n", " ")
	cleanReason = strings.TrimSpace(cleanReason)
	if cleanReason == "" {
		cleanReason = "No reason provided"
	}
	fmt.Fprintf(&card, "• **Reason:** %s\n\n", cleanReason)
	card.WriteString("Use the buttons below or reply `/sandbox approve` to approve or `/sandbox deny` to reject.")

	ui := models.NewSandboxApprovalUI(sbx.ID)
	var sendErr error
	if session.UINotifier != nil {
		sendErr = session.UINotifier(session.ChatID, card.String(), ui)
	} else if session.Notifier != nil {
		sendErr = session.Notifier(session.ChatID, card.String())
	}
	if sendErr != nil {
		_ = r.sandboxManager.DenySandboxForID(session.UserID, sbx.ID)
		return "", fmt.Errorf("failed to send approval card: %w", sendErr)
	}
	if session.SandboxRequestCreated != nil {
		*session.SandboxRequestCreated = true
	}

	var b strings.Builder
	b.WriteString("Sandbox request created and approval card has already been sent to the user in chat.\n")
	b.WriteString("DO NOT generate any conversational message or ask for approval again, as it duplicates the card already displayed.\n")
	b.WriteString("Conclude your turn now.")
	return b.String(), nil
}

func (r *Registry) executeSandboxExec(ctx context.Context, argsJSON string) (string, error) {
	if r.sandboxManager == nil {
		return "", errors.New("sandbox execution is not configured on this server")
	}
	session, ok := ChatSessionFromContext(ctx)
	if !ok || !session.IsDM {
		return "", errors.New("sandbox tools are strictly available in 1-on-1 direct messages")
	}
	if session.UserID == "" {
		return "", errors.New("cannot determine user ID from chat session")
	}

	var args SandboxExecArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", fmt.Errorf("failed to parse sandbox_exec arguments: %w", err)
	}

	cmdStr := strings.TrimSpace(args.Command)
	if cmdStr == "" {
		return "", errors.New("command cannot be empty")
	}

	var timeout time.Duration
	if args.TimeoutSeconds > 0 {
		secs := args.TimeoutSeconds
		if secs > 1800 {
			secs = 1800
		}
		timeout = time.Duration(secs) * time.Second
	}

	ctx = sandbox.WithRunContext(ctx, sandbox.RunContext{
		RunID:  session.FSMRunID,
		ChatID: session.ChatID,
		IsDM:   session.IsDM,
	})

	res, err := r.sandboxManager.Exec(ctx, session.UserID, []string{"sh", "-c", cmdStr}, timeout)
	if err != nil {
		return "", fmt.Errorf("execution failed: %w", err)
	}

	return FormatExecResult(res), nil
}

func (r *Registry) executeSandboxDestroy(ctx context.Context, argsJSON string) (string, error) {
	if r.sandboxManager == nil {
		return "", errors.New("sandbox execution is not configured on this server")
	}
	session, ok := ChatSessionFromContext(ctx)
	if !ok || !session.IsDM {
		return "", errors.New("sandbox tools are strictly available in 1-on-1 direct messages")
	}
	if session.UserID == "" {
		return "", errors.New("cannot determine user ID from chat session")
	}

	if err := r.sandboxManager.Destroy(ctx, session.UserID); err != nil {
		return "", fmt.Errorf("failed to destroy sandbox: %w", err)
	}

	return "Sandbox successfully destroyed and resources released.", nil
}
