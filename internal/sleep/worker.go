package sleep

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"bob/internal/agent"
	"bob/internal/agentapi"
	"bob/internal/config"
	"bob/internal/scheduler"

	"github.com/robfig/cron/v3"
)

// SessionLockChecker defines the non-blocking session lock check used as a courtesy
// check to avoid starting sleep runs while an interactive turn is active.
type SessionLockChecker interface {
	TryAcquire(ctx context.Context, sessionKey string, timeout time.Duration) (func(), error)
}

// WorkerPassReport captures summary metrics from a single Worker.RunOnce sweep across discovered chats.
type WorkerPassReport struct {
	Targets            int          `json:"targets"`
	Reports            []*RunReport `json:"reports,omitempty"`
	SkippedInteractive int          `json:"skipped_interactive"`
	Errors             int          `json:"errors"`
}

// Worker executes periodic Phase 2 non-parametric sleep passes on a configured cron schedule.
type Worker struct {
	cfg      *config.Config
	engine   *Engine
	provider TargetProvider
	notifier DMNotifier
	locker   SessionLockChecker
	sched    cron.Schedule
	now      func() time.Time

	mu      sync.Mutex
	running bool
	cancel  context.CancelFunc
	wg      sync.WaitGroup
}

// NewWorker validates sleep cron configuration and constructs a scheduled sleep Worker.
func NewWorker(cfg *config.Config, engine *Engine, provider TargetProvider, notifier DMNotifier, locker SessionLockChecker) (*Worker, error) {
	if cfg == nil {
		return nil, errors.New("config cannot be nil")
	}
	if engine == nil {
		return nil, errors.New("sleep engine cannot be nil")
	}
	if provider == nil {
		return nil, errors.New("sleep target provider cannot be nil")
	}
	sched, err := scheduler.ParseCronSchedule(cfg.SleepCron)
	if err != nil {
		return nil, fmt.Errorf("parse sleep cron schedule: %w", err)
	}
	if sched.Next(time.Now()).IsZero() {
		return nil, fmt.Errorf("sleep cron schedule %q has no future occurrences", cfg.SleepCron)
	}
	if cfg.SleepCrossOriginPrivateBlocked() {
		slog.Warn("sleep proposer uses a distinct origin without sleep.proposer_allow_cross_origin_private; DM reflection groups will be denied by privacy policy",
			"proposer_origin", cfg.SleepProposerOrigin(),
		)
	}
	return &Worker{
		cfg:      cfg,
		engine:   engine,
		provider: provider,
		notifier: notifier,
		locker:   locker,
		sched:    sched,
		now:      time.Now,
	}, nil
}

// SetNow overrides the worker clock for deterministic testing.
func (w *Worker) SetNow(fn func() time.Time) {
	if w != nil && fn != nil {
		w.now = fn
	}
}

// NextTick returns the next scheduled run time strictly after the current local clock time,
// skipping any overdue/missed occurrences.
func (w *Worker) NextTick() time.Time {
	now := w.now()
	next := w.sched.Next(now)
	if !next.IsZero() && !next.After(now) {
		next = w.sched.Next(now.Add(time.Second))
	}
	return next
}

// Start launches the background cron loop if not already running.
func (w *Worker) Start(ctx context.Context) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.running {
		return
	}
	workerCtx, cancel := context.WithCancel(ctx)
	w.cancel = cancel
	w.running = true
	w.wg.Add(1)
	go w.loop(workerCtx)
}

// Stop cancels the background worker and blocks until its goroutine exits cleanly.
func (w *Worker) Stop() {
	w.mu.Lock()
	if !w.running {
		w.mu.Unlock()
		return
	}
	cancel := w.cancel
	w.cancel = nil
	w.running = false
	w.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	w.wg.Wait()
}

func (w *Worker) loop(ctx context.Context) {
	defer w.wg.Done()
	slog.Info("sleep worker started", "cron", w.cfg.SleepCron)
	defer slog.Info("sleep worker stopped")

	for {
		now := w.now()
		next := w.sched.Next(now)
		if !next.IsZero() && !next.After(now) {
			next = w.sched.Next(now.Add(time.Second))
		}
		if next.IsZero() {
			slog.Warn("sleep cron schedule has no future occurrences; stopping worker", "cron", w.cfg.SleepCron)
			return
		}
		delay := next.Sub(now)
		if delay < time.Millisecond {
			delay = time.Millisecond
		}

		timer := time.NewTimer(delay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-timer.C:
		}

		if ctx.Err() != nil {
			return
		}
		passReport, err := w.RunOnce(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			slog.Warn("scheduled sleep pass failed", "error", err)
			continue
		}
		slog.Info("scheduled sleep pass completed",
			"targets", passReport.Targets,
			"skipped_interactive", passReport.SkippedInteractive,
			"errors", passReport.Errors,
		)
	}
}

// RunOnce discovers active chat targets and executes a single bounded sleep pass across them.
func (w *Worker) RunOnce(ctx context.Context) (*WorkerPassReport, error) {
	targets, err := w.provider.DiscoverSleepTargets(ctx)
	if err != nil {
		return nil, fmt.Errorf("discover sleep targets: %w", err)
	}

	out := &WorkerPassReport{
		Targets: len(targets),
		Reports: make([]*RunReport, 0, len(targets)),
	}

	chatTimeout := 3 * time.Minute
	if w.cfg != nil && w.cfg.SleepChatTimeout > 0 {
		chatTimeout = w.cfg.SleepChatTimeout
	}

	for _, target := range targets {
		if err := ctx.Err(); err != nil {
			return out, err
		}

		if w.locker != nil && target.ChatID != "" {
			sessionKey := agent.NormalizeSessionKey(agentapi.SessionRef{
				FrontendID: target.FrontendID,
				SessionID:  target.ChatID,
			})
			release, lockErr := w.locker.TryAcquire(ctx, sessionKey, 0)
			if lockErr != nil {
				if ctx.Err() != nil {
					return out, ctx.Err()
				}
				out.SkippedInteractive++
				slog.Debug("skipping sleep for busy interactive session", "frontend_id", target.FrontendID, "chat_id", target.ChatID)
				continue
			}
			// Release immediately before any LLM/network or long DB call.
			release()
		}

		chatCtx, cancel := context.WithTimeout(ctx, chatTimeout)
		rep, runErr := w.engine.RunChat(chatCtx, target, RunOptions{
			Trigger: TriggerScheduled,
		})
		cancel()

		if runErr != nil {
			out.Errors++
			slog.Warn("sleep consolidation failed for chat", "frontend_id", target.FrontendID, "chat_id", target.ChatID, "error", runErr)
			continue
		}

		out.Reports = append(out.Reports, rep)

		if w.shouldNotifyDM(target, rep) {
			notifyCtx, notifyCancel := context.WithTimeout(ctx, 15*time.Second)
			msg := formatDMNotification(rep)
			if notifyErr := w.notifier.NotifyDM(notifyCtx, target.ChatID, msg); notifyErr != nil {
				slog.Warn("failed to send sleep DM notification", "chat_id", target.ChatID, "error", notifyErr)
			}
			notifyCancel()
		}
	}

	return out, nil
}

func (w *Worker) shouldNotifyDM(target ChatTarget, rep *RunReport) bool {
	if w.notifier == nil || w.cfg == nil || !w.cfg.SleepNotifyDM || rep == nil || rep.SkippedBusy {
		return false
	}
	if !target.IsDM || target.MaintenanceOnly {
		return false
	}
	if target.FrontendID == "cli" || target.ChatID == "cli" {
		return false
	}
	return rep.SkillsProposed > 0 || rep.SkillRevisionsProposed > 0
}

func formatDMNotification(rep *RunReport) string {
	total := rep.SkillsProposed + rep.SkillRevisionsProposed
	return fmt.Sprintf(
		"Sleep consolidation staged %d skill proposal(s) (%d new, %d revision(s)). Review with `/skill list pending`, `/skill show <id>`, and `/skill approve <id>`.",
		total, rep.SkillsProposed, rep.SkillRevisionsProposed,
	)
}
