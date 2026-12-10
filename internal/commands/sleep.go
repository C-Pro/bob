package commands

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// SleepStatusReport holds command-facing status metrics for a DM sleep scope.
type SleepStatusReport struct {
	ChatID                 string
	ActorID                string
	UnconsolidatedCount    int
	FailedCount            int
	PendingSkillProposals  int
	LastRunID              string
	LastRunStatus          string
	LastRunStartedAt       int64
	LastRunFinishedAt      int64
	LastRunSkillsProposed  int
	LastRunRevisionsProp   int
	LastRunMemoriesExpired int
	LastRunEpisodesPruned  int
	LastRunError           string
	Warnings               []string
}

// SleepRunOptions configures a /sleep run invocation.
type SleepRunOptions struct {
	DryRun      bool
	RetryFailed bool
}

// SleepRunReport holds command-facing execution metrics for a /sleep run invocation.
type SleepRunReport struct {
	RunID                    string
	DryRun                   bool
	SkippedBusy              bool
	Status                   string
	TrajectoriesScanned      int
	TrajectoriesConsolidated int
	TrajectoriesSkipped      int
	SkillsProposed           int
	SkillRevisionsProposed   int
	MemoriesExpired          int
	DuplicatesFlagged        int
	EpisodesPruned           int
	PendingProposalsAfter    int
	Notes                    []string
	Errors                   []string
}

// SleepRunner abstracts per-DM sleep inspection and execution for SleepHandler
// without introducing an import dependency on internal/sleep.
type SleepRunner interface {
	Status(ctx context.Context, chatID, actorID string) (*SleepStatusReport, error)
	Run(ctx context.Context, chatID, actorID string, opts SleepRunOptions) (*SleepRunReport, error)
}

// SleepHandler handles /sleep slash commands strictly inside authorized DMs.
type SleepHandler struct {
	Runner     SleepRunner
	Authorizer Authorizer
	BotID      string
}

// NewSleepHandler creates a new SleepHandler.
func NewSleepHandler(runner SleepRunner, auth Authorizer, botID string) *SleepHandler {
	return &SleepHandler{
		Runner:     runner,
		Authorizer: auth,
		BotID:      botID,
	}
}

// Handle executes the /sleep command specified by req.
func (h *SleepHandler) Handle(ctx context.Context, req Request) (Result, error) {
	if h.BotID != "" && req.Actor.ID == h.BotID {
		return Result{IsIgnored: true}, nil
	}
	if h.Authorizer == nil {
		return Result{Reply: "⚠️ Authorization failed: authorizer not configured."}, nil
	}
	if err := h.Authorizer.Authorize(ctx, req.Session, req.Actor, "sleep", req.Subcommand); err != nil {
		return Result{Reply: fmt.Sprintf("⚠️ %v", err)}, nil
	}
	if !req.IsDirect {
		return Result{Reply: "⚠️ `/sleep` commands are only available in private Direct Messages."}, nil
	}
	if h.Runner == nil {
		return Result{Reply: "⚠️ Sleep engine is unavailable."}, nil
	}

	subcmd := strings.ToLower(strings.TrimSpace(req.Subcommand))
	switch subcmd {
	case "status":
		return h.handleStatus(ctx, req)
	case "run":
		return h.handleRun(ctx, req)
	default:
		helpText := "🌙 **Sleep Commands:**\n" +
			"• `/sleep status` — Inspect unconsolidated trajectories, pending skill proposals, and last sleep run\n" +
			"• `/sleep run [--dry-run] [--retry-failed]` — Run consolidation and maintenance for this DM"
		return Result{Reply: helpText}, nil
	}
}

func (h *SleepHandler) handleStatus(ctx context.Context, req Request) (Result, error) {
	if len(req.Args) > 0 {
		return Result{Reply: "⚠️ Unexpected argument for `/sleep status`. Usage: `/sleep status`"}, nil
	}

	rep, err := h.Runner.Status(ctx, req.Session.ScopeID, req.Actor.ID)
	if err != nil {
		return Result{Reply: fmt.Sprintf("⚠️ Failed to inspect sleep status: %v", err)}, nil
	}
	if rep == nil {
		return Result{Reply: "ℹ️ No sleep status recorded yet."}, nil
	}

	var b strings.Builder
	b.WriteString("🌙 **Sleep Status**\n\n")
	fmt.Fprintf(&b, "• **Chat:** `%s`\n", rep.ChatID)
	fmt.Fprintf(&b, "• **Owner Actor:** `%s`\n", rep.ActorID)
	fmt.Fprintf(&b, "• **Unconsolidated Trajectories:** %d\n", rep.UnconsolidatedCount)
	if rep.FailedCount > 0 {
		fmt.Fprintf(&b, "• **Failed Trajectories:** %d (retry with `/sleep run --retry-failed`)\n", rep.FailedCount)
	}
	fmt.Fprintf(&b, "• **Pending Skill Proposals:** %d\n", rep.PendingSkillProposals)
	if rep.LastRunID != "" {
		fmt.Fprintf(&b, "• **Last Run:** `%s` (%s)\n", rep.LastRunID, rep.LastRunStatus)
		if rep.LastRunFinishedAt > 0 {
			fmt.Fprintf(&b, "• **Finished At:** %s\n", time.Unix(rep.LastRunFinishedAt, 0).UTC().Format(time.RFC3339))
		} else if rep.LastRunStartedAt > 0 {
			fmt.Fprintf(&b, "• **Started At:** %s\n", time.Unix(rep.LastRunStartedAt, 0).UTC().Format(time.RFC3339))
		}
		fmt.Fprintf(&b, "• **Last Outcomes:** %d new skill(s), %d revision(s), %d memory(ies) expired, %d episode(s) pruned\n",
			rep.LastRunSkillsProposed, rep.LastRunRevisionsProp, rep.LastRunMemoriesExpired, rep.LastRunEpisodesPruned)
		if rep.LastRunError != "" {
			fmt.Fprintf(&b, "• **Last Error:** %s\n", rep.LastRunError)
		}
	} else {
		b.WriteString("• **Last Run:** *(none recorded)*\n")
	}
	if len(rep.Warnings) > 0 {
		b.WriteString("\n**Warnings:**\n")
		for _, w := range rep.Warnings {
			fmt.Fprintf(&b, "• %s\n", w)
		}
	}

	return Result{Reply: b.String()}, nil
}

func (h *SleepHandler) handleRun(ctx context.Context, req Request) (Result, error) {
	var opts SleepRunOptions
	for _, arg := range req.Args {
		trimmed := strings.TrimSpace(arg)
		switch trimmed {
		case "":
		case "--dry-run", "-dry-run":
			opts.DryRun = true
		case "--retry-failed", "-retry-failed":
			opts.RetryFailed = true
		default:
			return Result{Reply: fmt.Sprintf("⚠️ Unknown option %q for `/sleep run`. Usage: `/sleep run [--dry-run] [--retry-failed]`", trimmed)}, nil
		}
	}

	rep, err := h.Runner.Run(ctx, req.Session.ScopeID, req.Actor.ID, opts)
	if err != nil {
		return Result{Reply: fmt.Sprintf("⚠️ Sleep run failed: %v", err)}, nil
	}
	if rep == nil {
		return Result{Reply: "ℹ️ Sleep pass completed with no report."}, nil
	}
	if rep.SkippedBusy {
		return Result{Reply: "⏳ Another sleep worker already holds the lease for this chat; please try again shortly."}, nil
	}

	var b strings.Builder
	if rep.DryRun {
		b.WriteString("🔍 **Sleep Dry-Run Summary** (read-only)\n\n")
	} else {
		b.WriteString("🌙 **Sleep Run Summary**\n\n")
	}
	if rep.RunID != "" {
		fmt.Fprintf(&b, "• **Run ID:** `%s`\n", rep.RunID)
	}
	fmt.Fprintf(&b, "• **Status:** %s\n", rep.Status)
	fmt.Fprintf(&b, "• **Trajectories:** scanned %d, consolidated %d, skipped %d\n",
		rep.TrajectoriesScanned, rep.TrajectoriesConsolidated, rep.TrajectoriesSkipped)
	fmt.Fprintf(&b, "• **Skills Staged:** %d new, %d revision(s) (pending proposals: %d)\n",
		rep.SkillsProposed, rep.SkillRevisionsProposed, rep.PendingProposalsAfter)
	fmt.Fprintf(&b, "• **Maintenance:** %d memory(ies) expired, %d duplicate hint(s), %d episode(s) pruned\n",
		rep.MemoriesExpired, rep.DuplicatesFlagged, rep.EpisodesPruned)

	if len(rep.Notes) > 0 {
		b.WriteString("\n**Notes:**\n")
		for _, note := range rep.Notes {
			fmt.Fprintf(&b, "• %s\n", note)
		}
	}
	if len(rep.Errors) > 0 {
		b.WriteString("\n**Warnings/Errors:**\n")
		for _, e := range rep.Errors {
			fmt.Fprintf(&b, "• %s\n", e)
		}
	}
	if !rep.DryRun && (rep.SkillsProposed > 0 || rep.SkillRevisionsProposed > 0) {
		b.WriteString("\nReview staged proposals with `/skill list pending`, `/skill show <id>`, and `/skill approve <id>`.")
	}

	return Result{Reply: b.String()}, nil
}
