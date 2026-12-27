package prompt

import (
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"bob/internal/agentapi"
)

const (
	// MaxCLISkillCatalogItems bounds how many active skills appear in the CLI prompt catalog.
	MaxCLISkillCatalogItems = 20
	maxCLISkillCatalogBytes = 3072
	maxCLISkillDescRunes    = 160
	maxCLISkillTriggerItems = 8
	maxCLISkillTrigRunes    = 240
)

// CLISandboxInfo holds sandbox execution environment details for prompt rendering.
type CLISandboxInfo struct {
	HostWorkspace     string
	WorkspaceReadOnly bool
	Driver            string
	Network           string
}

// CLISkillSummary holds compact active-skill metadata rendered into the CLI Knowledge Base catalog.
type CLISkillSummary struct {
	ItemID      string
	Name        string
	Description string
	Triggers    []string
}

// CLIKnowledgeInfo holds counts and compact active-skill summaries for CLI prompt rendering.
type CLIKnowledgeInfo struct {
	MemoryCount int
	SkillCount  int
	Skills      []CLISkillSummary
}

// CLIEvalSkill holds a validated approved skill version injected deterministically for evaluation.
type CLIEvalSkill struct {
	VersionID            string
	ItemID               string
	Revision             int
	Name                 string
	Description          string
	ContentHash          string
	InstructionsMarkdown string
}

// CLIPromptContext specifies the environment and available capabilities for the CLI runner.
type CLIPromptContext struct {
	Now       time.Time
	TZ        string
	OS        string
	Tools     []agentapi.ToolDefinition
	Sandbox   *CLISandboxInfo
	Knowledge *CLIKnowledgeInfo
	EvalSkill *CLIEvalSkill
}

// RenderCLIWithoutEvalSkill renders the canonical skill-free CLI system prompt structurally,
// removing both the injected skill body and its catalog entry/count from Knowledge Base.
func RenderCLIWithoutEvalSkill(ctx CLIPromptContext) string {
	targetItemID := ""
	if ctx.EvalSkill != nil {
		targetItemID = strings.TrimSpace(ctx.EvalSkill.ItemID)
	}
	ctx.EvalSkill = nil
	if targetItemID != "" && ctx.Knowledge != nil {
		ctx.Knowledge = filterKnowledgeItem(ctx.Knowledge, targetItemID)
	}
	return RenderCLI(ctx)
}

// RenderCLI renders the system prompt for the CLI runner.
func RenderCLI(ctx CLIPromptContext) string {
	var b strings.Builder

	b.WriteString("You are Bob, an AI assistant operating in command-line mode.\n\n")

	// Environment & Date/Time
	tz := ctx.TZ
	if tz == "" && !ctx.Now.IsZero() {
		tz = ctx.Now.Location().String()
	}
	if tz == "" {
		tz = "UTC"
	}
	osName := ctx.OS
	if osName == "" {
		osName = "linux"
	}

	nowStr := "unknown"
	if !ctx.Now.IsZero() {
		nowStr = ctx.Now.Format("2006-01-02 15:04:05 MST")
	}

	fmt.Fprintf(&b, "Current date and time: %s (%s)\n", nowStr, tz)
	fmt.Fprintf(&b, "Operating system: %s\n\n", osName)

	b.WriteString("Provide direct, helpful, and concise answers using clean Markdown formatting suitable for a terminal output. Do not include conversational filler, preamble, or sign-offs.\n\n")

	// Capabilities and Tools
	if len(ctx.Tools) > 0 {
		b.WriteString("Available tools:\n")
		for _, tool := range ctx.Tools {
			if tool.Schema.Function != nil && tool.Schema.Function.Name != "" {
				name := tool.Schema.Function.Name
				desc := tool.Schema.Function.Description
				if desc != "" {
					fmt.Fprintf(&b, "- %s: %s\n", name, desc)
				} else {
					fmt.Fprintf(&b, "- %s\n", name)
				}
			}
		}
		b.WriteString("\n")
	}

	// Filesystem / Sandbox access
	if ctx.Sandbox != nil {
		modeStr := "read-write"
		if ctx.Sandbox.WorkspaceReadOnly {
			modeStr = "read-only"
		}
		driver := ctx.Sandbox.Driver
		if driver == "" {
			driver = "bwrap"
		}
		net := ctx.Sandbox.Network
		if net == "" {
			net = "none"
		}

		b.WriteString("Sandbox Environment:\n")
		fmt.Fprintf(&b, "You have access to an isolated execution sandbox (driver: %s, network: %s).\n", driver, net)
		fmt.Fprintf(&b, "The host directory %q is mounted at '/workspace' in %s mode.\n", ctx.Sandbox.HostWorkspace, modeStr)
		b.WriteString("The 'execute' tool runs shell commands via 'sh -c' inside this sandbox with '/workspace' as the working directory.\n")
		if ctx.Sandbox.WorkspaceReadOnly {
			b.WriteString("Note: The workspace is read-only. Commands cannot modify files in /workspace.\n")
		} else if net != "none" {
			b.WriteString("If web_fetch omits needed content or reports truncation, use execute to download the page into /workspace when sandbox network policy permits, then extract the relevant text or table locally.\n")
		}
	} else {
		b.WriteString("Local Filesystem:\n")
		b.WriteString("You do NOT have access to local files on the user's filesystem. There are no tools available to read, write, or inspect local files or directories.\n")
	}

	// Knowledge Base
	knowledge := ctx.Knowledge
	if ctx.EvalSkill != nil && strings.TrimSpace(ctx.EvalSkill.ItemID) != "" && knowledge != nil {
		// Omit the deterministically injected EvalSkill from the catalog so the model does not
		// redundantly call load_skill for instructions already present below.
		knowledge = filterKnowledgeItem(knowledge, strings.TrimSpace(ctx.EvalSkill.ItemID))
	}
	if knowledge != nil {
		b.WriteString("\nKnowledge Base:\n")
		if knowledge.MemoryCount == 0 && knowledge.SkillCount == 0 && len(knowledge.Skills) == 0 {
			b.WriteString("Currently empty (0 memories, 0 skills stored). Use knowledge tools if they become available during the run.\n")
		} else {
			switch {
			case knowledge.MemoryCount > 0 && knowledge.SkillCount > 0:
				fmt.Fprintf(&b, "Available: %d memories, %d skills stored. Use discover_memories or discover_skills to query when relevant.\n",
					knowledge.MemoryCount, knowledge.SkillCount)
			case knowledge.MemoryCount == 0:
				fmt.Fprintf(&b, "Available: %d skills stored (0 memories). Use load_skill or discover_skills to query when relevant.\n",
					knowledge.SkillCount)
			default:
				fmt.Fprintf(&b, "Available: %d memories stored (0 skills). Use discover_memories to query when relevant.\n",
					knowledge.MemoryCount)
			}
			renderCLISkillCatalog(&b, knowledge)
		}
	}

	if ctx.EvalSkill != nil && strings.TrimSpace(ctx.EvalSkill.InstructionsMarkdown) != "" {
		label := fmt.Sprintf("[%s]", ctx.EvalSkill.VersionID)
		if name := strings.TrimSpace(ctx.EvalSkill.Name); name != "" {
			label = fmt.Sprintf("%s [%s]", name, ctx.EvalSkill.VersionID)
		}
		fmt.Fprintf(&b, "\nActive Skill Instructions (%s):\n%s\n", label, ctx.EvalSkill.InstructionsMarkdown)
	}

	return strings.TrimSpace(b.String())
}

func filterKnowledgeItem(info *CLIKnowledgeInfo, itemID string) *CLIKnowledgeInfo {
	clean := *info
	filtered := make([]CLISkillSummary, 0, len(info.Skills))
	removed := 0
	for _, s := range info.Skills {
		if strings.TrimSpace(s.ItemID) == itemID {
			removed++
			continue
		}
		filtered = append(filtered, s)
	}
	clean.Skills = filtered
	if removed > 0 {
		clean.SkillCount -= removed
		if clean.SkillCount < 0 {
			clean.SkillCount = 0
		}
	}
	return &clean
}

func renderCLISkillCatalog(b *strings.Builder, info *CLIKnowledgeInfo) {
	if info == nil || len(info.Skills) == 0 {
		return
	}

	b.WriteString("Active Skills Catalog (check before your first action. Load a matching skill with load_skill even for short tasks. Use discover_skills when the catalog lacks enough detail):\n")

	usedBytes := 0
	shown := 0
	for _, skill := range info.Skills {
		if shown >= MaxCLISkillCatalogItems {
			break
		}
		line := formatCLISkillCatalogLine(skill)
		if line == "" {
			continue
		}
		if shown > 0 && usedBytes+len(line) > maxCLISkillCatalogBytes {
			break
		}
		b.WriteString(line)
		usedBytes += len(line)
		shown++
	}

	totalSkills := info.SkillCount
	if len(info.Skills) > totalSkills {
		totalSkills = len(info.Skills)
	}
	if remaining := totalSkills - shown; remaining > 0 {
		fmt.Fprintf(b, "... and %d more active skill(s); use discover_skills to search.\n", remaining)
	}
}

func formatCLISkillCatalogLine(skill CLISkillSummary) string {
	name := collapseAndTruncateRunes(skill.Name, 64)
	itemID := collapseAndTruncateRunes(skill.ItemID, 64)
	desc := collapseAndTruncateRunes(skill.Description, maxCLISkillDescRunes)
	if name == "" && itemID == "" {
		return ""
	}

	var label string
	switch {
	case name != "" && itemID != "":
		label = fmt.Sprintf("%s [%s]", name, itemID)
	case name != "":
		label = name
	default:
		label = itemID
	}

	var triggers []string
	for _, raw := range skill.Triggers {
		if len(triggers) >= maxCLISkillTriggerItems {
			break
		}
		cleaned := collapseAndTruncateRunes(raw, 48)
		if cleaned != "" {
			triggers = append(triggers, cleaned)
		}
	}

	var sb strings.Builder
	sb.WriteString("- ")
	sb.WriteString(label)
	if desc != "" {
		sb.WriteString(": ")
		sb.WriteString(desc)
	}
	if len(triggers) > 0 {
		joined := collapseAndTruncateRunes(strings.Join(triggers, ", "), maxCLISkillTrigRunes)
		if joined != "" {
			sb.WriteString(" (triggers: ")
			sb.WriteString(joined)
			sb.WriteByte(')')
		}
	}
	sb.WriteByte('\n')
	return sb.String()
}

func collapseAndTruncateRunes(s string, maxRunes int) string {
	collapsed := strings.Join(strings.Fields(s), " ")
	if maxRunes <= 0 || utf8.RuneCountInString(collapsed) <= maxRunes {
		return collapsed
	}
	if maxRunes <= 3 {
		runes := []rune(collapsed)
		return string(runes[:maxRunes])
	}
	runes := []rune(collapsed)
	return strings.TrimSpace(string(runes[:maxRunes-3])) + "..."
}
