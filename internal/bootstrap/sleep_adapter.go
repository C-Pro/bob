package bootstrap

import (
	"context"
	"database/sql"
	"errors"
	"time"

	"bob/internal/agentstore"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/sleep"
	"bob/internal/trajectory"
)

// SleepTargetAdapter bridges MemoryStoreProvider to sleep.TargetProvider without
// introducing an import dependency from internal/agentstore to internal/sleep.
type SleepTargetAdapter struct {
	provider *agentstore.MemoryStoreProvider
}

// NewSleepTargetAdapter wraps a MemoryStoreProvider as a sleep.TargetProvider.
func NewSleepTargetAdapter(provider *agentstore.MemoryStoreProvider) *SleepTargetAdapter {
	return &SleepTargetAdapter{provider: provider}
}

// DiscoverSleepTargets enumerates per-chat databases with canonical identity resolution.
func (a *SleepTargetAdapter) DiscoverSleepTargets(ctx context.Context) ([]sleep.ChatTarget, error) {
	if a == nil || a.provider == nil {
		return nil, errors.New("store provider is nil")
	}
	infos, err := a.provider.DiscoverSleepTargets(ctx)
	if err != nil {
		return nil, err
	}
	targets := make([]sleep.ChatTarget, 0, len(infos))
	for _, info := range infos {
		targets = append(targets, sleep.ChatTarget{
			FrontendID:      info.FrontendID,
			ChatID:          info.ChatID,
			IsDM:            info.IsDM,
			DBPath:          info.DBPath,
			MaintenanceOnly: info.MaintenanceOnly,
			KnownActors:     info.KnownActors,
		})
	}
	return targets, nil
}

// GetRawDB returns the underlying SQLite DB handle for a chat.
func (a *SleepTargetAdapter) GetRawDB(ctx context.Context, chatID string, isDM bool) (*sql.DB, error) {
	if a == nil || a.provider == nil {
		return nil, errors.New("store provider is nil")
	}
	return a.provider.GetRawDB(ctx, chatID, isDM)
}

// GetTrajectoryStore returns the per-chat trajectory SQLite store.
func (a *SleepTargetAdapter) GetTrajectoryStore(ctx context.Context, chatID string, isDM bool) (*trajectory.SQLiteStore, error) {
	if a == nil || a.provider == nil {
		return nil, errors.New("store provider is nil")
	}
	return a.provider.GetTrajectoryStore(ctx, chatID, isDM)
}

// GetKnowledgeStore returns the per-chat knowledge store (DM chats only).
func (a *SleepTargetAdapter) GetKnowledgeStore(ctx context.Context, chatID string, isDM bool) (*knowledge.Store, error) {
	if a == nil || a.provider == nil {
		return nil, errors.New("store provider is nil")
	}
	return a.provider.GetKnowledgeStore(ctx, chatID, isDM)
}

// MaintainKnowledgeChat runs bounded orphan cleanup and pending reconciliation under a single gate.
func (a *SleepTargetAdapter) MaintainKnowledgeChat(ctx context.Context, chatID string, isDM bool, afterID string, limit int) (*sleep.KnowledgeMaintenanceResult, error) {
	if a == nil || a.provider == nil {
		return nil, errors.New("store provider is nil")
	}
	res, err := a.provider.MaintainKnowledgeChat(ctx, chatID, isDM, afterID, limit)
	if err != nil {
		return nil, err
	}
	if res == nil {
		return nil, nil
	}
	return &sleep.KnowledgeMaintenanceResult{
		EnqueuedOrphans: res.EnqueuedOrphans,
		Reconciled:      res.Reconciled,
		NextCursor:      res.NextCursor,
		EOF:             res.EOF,
	}, nil
}

// PruneStaleEpisodes executes atomic episodic deduplication and retention pruning.
func (a *SleepTargetAdapter) PruneStaleEpisodes(ctx context.Context, chatID string, isDM bool, opts sleep.EpisodePruneOptions) (*sleep.EpisodePruneReport, error) {
	if a == nil || a.provider == nil {
		return nil, errors.New("store provider is nil")
	}
	now := opts.Now
	if now.IsZero() {
		now = time.Now()
	}
	rep, err := a.provider.PruneStaleEpisodes(ctx, chatID, isDM, memory.EpisodePruneOptions{
		RetentionDays: opts.RetentionDays,
		Now:           now,
	})
	if err != nil {
		return nil, err
	}
	if rep == nil {
		return nil, nil
	}
	return &sleep.EpisodePruneReport{
		DuplicatesPruned: rep.DuplicatesPruned,
		ExpiredPruned:    rep.ExpiredPruned,
	}, nil
}
