package agentstore

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"bob/internal/fsm"
	"bob/internal/knowledge"
	"bob/internal/memory"
	"bob/internal/scheduler"
	"bob/internal/tools"
	"bob/internal/trajectory"

	"github.com/liliang-cn/cortexdb/v2/pkg/cortexdb"
)

type storeEntry struct {
	mu     sync.Mutex
	store  *fsm.Store
	sStore *scheduler.Store
	tStore *trajectory.SQLiteStore
}

type knowledgeEntry struct {
	chatID        string
	initMu        sync.Mutex
	reconcileGate chan struct{}
	store         *knowledge.Store
	indexer       *knowledge.Indexer
}

// MemoryStoreProvider implements fsm.StoreProvider backed by memory.Manager and per-chat SQLite databases.
type MemoryStoreProvider struct {
	memMgr               *memory.Manager
	dataDir              string
	mu                   sync.RWMutex
	storeEntries         map[string]*storeEntry
	knowledgeEntries     map[string]*knowledgeEntry
	maxDiscoveryLimit    int
	trajectoryFlushDelay time.Duration
	initOnce             sync.Once
}

// NewMemoryStoreProvider creates a new MemoryStoreProvider.
func NewMemoryStoreProvider(memMgr *memory.Manager, dataDir string) *MemoryStoreProvider {
	return &MemoryStoreProvider{
		memMgr:            memMgr,
		dataDir:           dataDir,
		storeEntries:      make(map[string]*storeEntry),
		knowledgeEntries:  make(map[string]*knowledgeEntry),
		maxDiscoveryLimit: 10,
	}
}

// SetMaxDiscoveryLimit configures the maximum discovery limit for knowledge searchers.
func (p *MemoryStoreProvider) SetMaxDiscoveryLimit(limit int) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if limit > 0 {
		p.maxDiscoveryLimit = limit
	}
}

// SetTrajectoryFlushDelay configures the staging delay applied to new trajectory stores.
func (p *MemoryStoreProvider) SetTrajectoryFlushDelay(d time.Duration) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.trajectoryFlushDelay = d
}

func (p *MemoryStoreProvider) storeKey(chatID string, isDM bool) string {
	if !isDM || chatID == "townhall" {
		return "townhall"
	}
	return "dm_" + memory.SanitizeChatID(chatID)
}

// DBPath returns the expected SQLite database file path for a given chat.
func (p *MemoryStoreProvider) DBPath(chatID string, isDM bool) string {
	if p == nil || p.dataDir == "" {
		return ""
	}
	if !isDM || chatID == "townhall" {
		return filepath.Join(p.dataDir, "townhall.db")
	}
	return filepath.Join(p.dataDir, fmt.Sprintf("dm_%s.db", memory.SanitizeChatID(chatID)))
}

// LookupRunStatus queries the read-only status of an FSM run directly from the chat SQLite database.
func (p *MemoryStoreProvider) LookupRunStatus(ctx context.Context, chatID string, isDM bool, runID string) (fsm.RunStatus, bool, error) {
	if p == nil || p.dataDir == "" || runID == "" {
		return "", false, nil
	}
	dbPath := p.DBPath(chatID, isDM)
	fi, err := os.Stat(dbPath)
	if err != nil {
		if os.IsNotExist(err) {
			return "", false, nil
		}
		return "", false, err
	}
	if fi.Size() == 0 {
		return "", false, nil
	}

	dsn := fmt.Sprintf("file:%s?mode=ro", dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return "", false, err
	}
	defer func() { _ = db.Close() }()

	var status string
	err = db.QueryRowContext(ctx, "SELECT status FROM fsm_runs WHERE id = ?", runID).Scan(&status)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", false, nil
		}
		return "", false, err
	}
	return fsm.RunStatus(status), true, nil
}

func (p *MemoryStoreProvider) getOrCreateStoreEntry(chatID string, isDM bool) *storeEntry {
	key := p.storeKey(chatID, isDM)
	p.mu.Lock()
	defer p.mu.Unlock()
	entry, ok := p.storeEntries[key]
	if !ok {
		entry = &storeEntry{}
		p.storeEntries[key] = entry
	}
	return entry
}

func (p *MemoryStoreProvider) getOrCreateKnowledgeEntry(chatID string, isDM bool) *knowledgeEntry {
	key := p.storeKey(chatID, isDM)
	p.mu.Lock()
	defer p.mu.Unlock()
	entry, ok := p.knowledgeEntries[key]
	if !ok {
		entry = &knowledgeEntry{
			chatID:        chatID,
			reconcileGate: make(chan struct{}, 1),
		}
		p.knowledgeEntries[key] = entry
	}
	return entry
}

// GetStore retrieves or initializes the durable FSM store for the given chat context.
func (p *MemoryStoreProvider) GetStore(ctx context.Context, chatID string, isDM bool) (*fsm.Store, error) {
	if p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}

	entry := p.getOrCreateStoreEntry(chatID, isDM)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	if entry.store != nil {
		return entry.store, nil
	}

	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, fmt.Errorf("failed to get database for chat %s: %w", chatID, err)
	}

	rawDB := cortexDB.SQL()
	if err := fsm.EnsureDBSchema(ctx, rawDB); err != nil {
		return nil, fmt.Errorf("failed to ensure fsm schema for chat %s: %w", chatID, err)
	}
	if err := scheduler.EnsureScheduleSchema(ctx, rawDB); err != nil {
		return nil, fmt.Errorf("failed to ensure scheduler schema for chat %s: %w", chatID, err)
	}
	if isDM && chatID != "townhall" {
		if err := knowledge.EnsureKnowledgeSchema(ctx, rawDB); err != nil {
			return nil, fmt.Errorf("failed to ensure knowledge schema for chat %s: %w", chatID, err)
		}
	}

	entry.store = fsm.NewStore(rawDB)
	return entry.store, nil
}

// GetTaskHistoryStore implements tools.TaskHistoryProvider backed by the chat's isolated FSM store.
func (p *MemoryStoreProvider) GetTaskHistoryStore(ctx context.Context, chatID string, isDM bool) (tools.TaskHistoryStore, error) {
	return p.GetStore(ctx, chatID, isDM)
}

// GetSchedulerStore retrieves or initializes the isolated scheduler store for the given chat context.
func (p *MemoryStoreProvider) GetSchedulerStore(ctx context.Context, chatID string, isDM bool) (*scheduler.Store, error) {
	if p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}

	entry := p.getOrCreateStoreEntry(chatID, isDM)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	if entry.sStore != nil {
		return entry.sStore, nil
	}

	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, fmt.Errorf("failed to get database for chat %s: %w", chatID, err)
	}

	rawDB := cortexDB.SQL()
	if err := scheduler.EnsureScheduleSchema(ctx, rawDB); err != nil {
		return nil, fmt.Errorf("failed to ensure scheduler schema for chat %s: %w", chatID, err)
	}

	entry.sStore = scheduler.NewStore(rawDB)
	return entry.sStore, nil
}

// GetTrajectoryStore retrieves or initializes the isolated trajectory store for the given chat context.
func (p *MemoryStoreProvider) GetTrajectoryStore(ctx context.Context, chatID string, isDM bool) (*trajectory.SQLiteStore, error) {
	if p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}

	entry := p.getOrCreateStoreEntry(chatID, isDM)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	if entry.tStore != nil {
		return entry.tStore, nil
	}

	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, fmt.Errorf("failed to get database for chat %s: %w", chatID, err)
	}

	rawDB := cortexDB.SQL()
	if err := trajectory.EnsureSchema(ctx, rawDB); err != nil {
		return nil, fmt.Errorf("failed to ensure trajectory schema for chat %s: %w", chatID, err)
	}

	tStore, err := trajectory.NewStore(rawDB)
	if err != nil {
		return nil, fmt.Errorf("failed to create trajectory store for chat %s: %w", chatID, err)
	}
	p.mu.RLock()
	delay := p.trajectoryFlushDelay
	p.mu.RUnlock()
	if delay > 0 {
		tStore.SetStagingDelay(delay)
	}
	entry.tStore = tStore
	return entry.tStore, nil
}

// GetKnowledgeStore retrieves or initializes the isolated knowledge store for the given chat context.
func (p *MemoryStoreProvider) GetKnowledgeStore(ctx context.Context, chatID string, isDM bool) (*knowledge.Store, error) {
	if !isDM || chatID == "townhall" {
		return nil, fmt.Errorf("knowledge storage is only available in direct messages")
	}
	if p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}

	entry := p.getOrCreateKnowledgeEntry(chatID, isDM)
	entry.initMu.Lock()
	defer entry.initMu.Unlock()

	if entry.store != nil {
		return entry.store, nil
	}

	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, fmt.Errorf("failed to get database for chat %s: %w", chatID, err)
	}

	rawDB := cortexDB.SQL()
	if err := knowledge.EnsureKnowledgeSchema(ctx, rawDB); err != nil {
		return nil, fmt.Errorf("failed to ensure knowledge schema for chat %s: %w", chatID, err)
	}

	entry.store = knowledge.NewStore(rawDB)
	return entry.store, nil
}

// GetKnowledgeIndexer retrieves or initializes the knowledge indexer for the given chat context.
func (p *MemoryStoreProvider) GetKnowledgeIndexer(ctx context.Context, chatID string, isDM bool) (*knowledge.Indexer, error) {
	if !isDM || chatID == "townhall" {
		return nil, fmt.Errorf("knowledge indexer is only available in direct messages")
	}
	if p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}

	entry := p.getOrCreateKnowledgeEntry(chatID, isDM)
	entry.initMu.Lock()
	defer entry.initMu.Unlock()

	if entry.indexer != nil {
		return entry.indexer, nil
	}

	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, fmt.Errorf("failed to get database for chat %s: %w", chatID, err)
	}

	if entry.store == nil {
		rawDB := cortexDB.SQL()
		if err := knowledge.EnsureKnowledgeSchema(ctx, rawDB); err != nil {
			return nil, fmt.Errorf("failed to ensure knowledge schema for chat %s: %w", chatID, err)
		}
		entry.store = knowledge.NewStore(rawDB)
	}

	entry.indexer = knowledge.NewIndexer(entry.store, cortexDB)
	if p.memMgr != nil {
		entry.indexer.SetVectorSaveFunc(func(saveCtx context.Context, req cortexdb.MemorySaveRequest) error {
			return p.memMgr.SaveMemoryWithGuard(saveCtx, cortexDB, req)
		})
	}
	return entry.indexer, nil
}

// ReconcileChat serializes reconciliation per chat, ensuring search-triggered, background,
// and startup passes for the same chat do not overlap while allowing different chats to proceed concurrently.
func (p *MemoryStoreProvider) ReconcileChat(ctx context.Context, chatID string, isDM bool, limit int) (int, error) {
	if !isDM || chatID == "townhall" {
		return 0, nil
	}

	entry := p.getOrCreateKnowledgeEntry(chatID, isDM)
	select {
	case entry.reconcileGate <- struct{}{}:
		defer func() { <-entry.reconcileGate }()
	case <-ctx.Done():
		return 0, ctx.Err()
	}

	idx, err := p.GetKnowledgeIndexer(ctx, chatID, isDM)
	if err != nil {
		return 0, err
	}

	return idx.ReconcilePending(ctx, limit)
}

// KnowledgeMaintenanceResult summarizes one bounded orphan-sweep and index-reconciliation pass.
type KnowledgeMaintenanceResult struct {
	EnqueuedOrphans int
	Reconciled      int
	NextCursor      string
	EOF             bool
}

// MaintainKnowledgeChat runs orphan detection and pending index reconciliation for a DM chat
// inside a single entry.reconcileGate acquisition without recursive locking.
func (p *MemoryStoreProvider) MaintainKnowledgeChat(ctx context.Context, chatID string, isDM bool, afterID string, limit int) (*KnowledgeMaintenanceResult, error) {
	if !isDM || chatID == "townhall" {
		return &KnowledgeMaintenanceResult{EOF: true}, nil
	}

	entry := p.getOrCreateKnowledgeEntry(chatID, isDM)
	select {
	case entry.reconcileGate <- struct{}{}:
		defer func() { <-entry.reconcileGate }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	idx, err := p.GetKnowledgeIndexer(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}

	enqueued, nextCursor, eof, err := idx.EnqueueOrphanedIndexDeletions(ctx, afterID, limit)
	if err != nil {
		return nil, err
	}

	reconciled, recErr := idx.ReconcilePending(ctx, limit)
	return &KnowledgeMaintenanceResult{
		EnqueuedOrphans: enqueued,
		Reconciled:      reconciled,
		NextCursor:      nextCursor,
		EOF:             eof,
	}, recErr
}

// GetKnowledgeSearcher resolves a knowledge.Searcher for a chat context and user.
func (p *MemoryStoreProvider) GetKnowledgeSearcher(ctx context.Context, chatID string, isDM bool, userID string) (*knowledge.Searcher, error) {
	if !isDM || chatID == "townhall" {
		return nil, fmt.Errorf("knowledge search is only available in direct messages")
	}
	if p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}

	// Trigger bounded index reconciliation serialized per chat via ReconcileChat
	if _, recErr := p.ReconcileChat(ctx, chatID, isDM, 100); recErr != nil {
		slog.Warn("failed to reconcile pending knowledge index records before search", "chat_id", chatID, "error", recErr)
	}

	kStore, err := p.GetKnowledgeStore(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}

	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, fmt.Errorf("failed to get database for chat %s: %w", chatID, err)
	}

	p.mu.RLock()
	maxLimit := p.maxDiscoveryLimit
	p.mu.RUnlock()
	if maxLimit <= 0 {
		maxLimit = 10
	}

	searcher, err := knowledge.NewSearcher(kStore, cortexDB, knowledge.SessionIdentity{
		ChatID: chatID,
		UserID: userID,
	}, maxLimit)
	if err != nil {
		return nil, err
	}
	if p.memMgr != nil {
		searcher.SetVectorSearchPreparer(func(searchCtx context.Context) (context.Context, func() error, bool, error) {
			return p.memMgr.PrepareVectorSearch(searchCtx, cortexDB)
		}, p.memMgr.FallbackOnError())
	}
	return searcher, nil
}

func hasActiveRuns(dbPath string) (bool, error) {
	fi, err := os.Stat(dbPath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	if fi.Size() == 0 {
		return false, nil
	}

	dsn := fmt.Sprintf("file:%s?mode=ro", dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return false, err
	}
	defer func() { _ = db.Close() }()

	var tableExists int
	err = db.QueryRow("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fsm_runs'").Scan(&tableExists)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return false, nil
		}
		return false, err
	}

	var hasActive int
	err = db.QueryRow("SELECT 1 FROM fsm_runs WHERE status IN ('RUNNING', 'WAITING', 'PENDING') LIMIT 1").Scan(&hasActive)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

func hasActiveSchedules(dbPath string) (bool, error) {
	fi, err := os.Stat(dbPath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	if fi.Size() == 0 {
		return false, nil
	}

	dsn := fmt.Sprintf("file:%s?mode=ro", dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return false, err
	}
	defer func() { _ = db.Close() }()

	var tableExists int
	err = db.QueryRow("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schedules'").Scan(&tableExists)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return false, nil
		}
		return false, err
	}

	var hasActive int
	err = db.QueryRow("SELECT 1 FROM schedules WHERE status = 'ACTIVE' LIMIT 1").Scan(&hasActive)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

func hasPendingKnowledgeWork(dbPath string) (bool, error) {
	fi, err := os.Stat(dbPath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	if fi.Size() == 0 {
		return false, nil
	}

	dsn := fmt.Sprintf("file:%s?mode=ro", dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return false, err
	}
	defer func() { _ = db.Close() }()

	var tableExists int
	err = db.QueryRow("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_index_deletions'").Scan(&tableExists)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return false, nil
		}
		return false, err
	}

	// 1. Pending index deletions
	var hasDeletions int
	err = db.QueryRow("SELECT 1 FROM pending_index_deletions LIMIT 1").Scan(&hasDeletions)
	if err == nil {
		return true, nil
	} else if !errors.Is(err, sql.ErrNoRows) {
		return false, err
	}

	// 2. Unindexed active approved memories (excluding already expired memories)
	var hasMemories int
	err = db.QueryRow(`
		SELECT 1 FROM memory_versions mv
		JOIN knowledge_items ki ON ki.id = mv.item_id
		WHERE ki.status = 'active'
		  AND ki.active_version_id = mv.id
		  AND mv.status = 'approved'
		  AND mv.index_status IN ('pending', 'error')
		  AND (mv.expires_at IS NULL OR mv.expires_at > ?)
		LIMIT 1
	`, time.Now().Unix()).Scan(&hasMemories)
	if err == nil {
		return true, nil
	} else if !errors.Is(err, sql.ErrNoRows) {
		return false, err
	}

	// 3. Unindexed active approved skills
	var hasSkills int
	err = db.QueryRow(`
		SELECT 1 FROM skill_versions sv
		JOIN knowledge_items ki ON ki.id = sv.item_id
		WHERE ki.status = 'active'
		  AND ki.active_version_id = sv.id
		  AND sv.status = 'approved'
		  AND sv.index_status IN ('pending', 'error')
		LIMIT 1
	`).Scan(&hasSkills)
	if err == nil {
		return true, nil
	} else if !errors.Is(err, sql.ErrNoRows) {
		return false, err
	}

	return false, nil
}

func hasPendingTrajectories(dbPath string) (bool, error) {
	fi, err := os.Stat(dbPath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	if fi.Size() == 0 {
		return false, nil
	}

	dsn := fmt.Sprintf("file:%s?mode=ro", dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return false, err
	}
	defer func() { _ = db.Close() }()

	var trajTableExists int
	err = db.QueryRow("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_trajectories'").Scan(&trajTableExists)
	if err == nil {
		var hasStaged int
		err = db.QueryRow("SELECT 1 FROM agent_trajectories WHERE status = 'staged' LIMIT 1").Scan(&hasStaged)
		if err == nil {
			return true, nil
		} else if !errors.Is(err, sql.ErrNoRows) {
			return false, err
		}
	} else if !errors.Is(err, sql.ErrNoRows) {
		return false, err
	}

	var eventsTableExists int
	err = db.QueryRow("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_trajectory_events'").Scan(&eventsTableExists)
	if err == nil {
		var hasEvents int
		err = db.QueryRow("SELECT 1 FROM agent_trajectory_events LIMIT 1").Scan(&hasEvents)
		if err == nil {
			return true, nil
		} else if !errors.Is(err, sql.ErrNoRows) {
			return false, err
		}
	} else if !errors.Is(err, sql.ErrNoRows) {
		return false, err
	}

	return false, nil
}

func (p *MemoryStoreProvider) discoverStore(ctx context.Context, filePath, chatID string, isDM bool) {
	hasFSM, err := hasActiveRuns(filePath)
	if err != nil {
		slog.Warn("failed to inspect chat database for active FSM runs; opening for safety", "path", filePath, "error", err)
		hasFSM = true
	}
	if hasFSM {
		if _, err := p.GetStore(ctx, chatID, isDM); err != nil {
			slog.Warn("failed to open chat database for FSM recovery", "path", filePath, "error", err)
		}
	}

	hasSchedules, err := hasActiveSchedules(filePath)
	if err != nil {
		slog.Warn("failed to inspect chat database for active schedules; opening for safety", "path", filePath, "error", err)
		hasSchedules = true
	}
	if hasSchedules {
		if _, err := p.GetSchedulerStore(ctx, chatID, isDM); err != nil {
			slog.Warn("failed to open chat database for scheduler recovery", "path", filePath, "error", err)
		}
	}

	if isDM && chatID != "townhall" {
		hasWork, err := hasPendingKnowledgeWork(filePath)
		if err != nil {
			slog.Warn("failed to inspect chat database for pending knowledge work; opening for safety", "path", filePath, "error", err)
			hasWork = true
		}
		if hasWork {
			if _, err := p.GetKnowledgeIndexer(ctx, chatID, isDM); err != nil {
				slog.Warn("failed to open chat database for knowledge indexer recovery", "path", filePath, "error", err)
			}
		}
	}

	hasTraj, err := hasPendingTrajectories(filePath)
	if err != nil {
		slog.Warn("failed to inspect chat database for pending trajectories; opening for safety", "path", filePath, "error", err)
		hasTraj = true
	}
	if hasTraj {
		if _, err := p.GetTrajectoryStore(ctx, chatID, isDM); err != nil {
			slog.Warn("failed to open chat database for trajectory store recovery", "path", filePath, "error", err)
		}
	}
}

func (p *MemoryStoreProvider) discoverStores(ctx context.Context) {
	if p.dataDir == "" {
		return
	}

	entries, err := os.ReadDir(p.dataDir)
	if err != nil {
		if !os.IsNotExist(err) {
			slog.Warn("failed to read data directory during initial active store discovery", "dataDir", p.dataDir, "error", err)
		}
		return
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		filePath := filepath.Join(p.dataDir, name)

		if name == "townhall.db" {
			p.discoverStore(ctx, filePath, "townhall", false)
		} else if strings.HasPrefix(name, "dm_") && strings.HasSuffix(name, ".db") {
			chatID := strings.TrimSuffix(strings.TrimPrefix(name, "dm_"), ".db")
			p.discoverStore(ctx, filePath, chatID, true)
		}
	}
}

// DiscoverKnowledgeTargets returns all DM chat IDs that currently have active knowledge indexers
// or unopened databases with pending index deletions or unindexed active versions.
func (p *MemoryStoreProvider) DiscoverKnowledgeTargets(ctx context.Context) []string {
	if p == nil {
		return nil
	}

	p.mu.RLock()
	knownTargets := make(map[string]struct{}, len(p.knowledgeEntries))
	for _, entry := range p.knowledgeEntries {
		if entry.chatID != "" && entry.chatID != "townhall" {
			knownTargets[entry.chatID] = struct{}{}
		}
	}
	dataDir := p.dataDir
	p.mu.RUnlock()

	if dataDir != "" {
		entries, err := os.ReadDir(dataDir)
		if err == nil {
			for _, entry := range entries {
				if entry.IsDir() {
					continue
				}
				name := entry.Name()
				if strings.HasPrefix(name, "dm_") && strings.HasSuffix(name, ".db") {
					rawChatID := strings.TrimSuffix(strings.TrimPrefix(name, "dm_"), ".db")
					if rawChatID == "" {
						continue
					}
					if _, alreadyKnown := knownTargets[rawChatID]; !alreadyKnown {
						filePath := filepath.Join(dataDir, name)
						hasWork, checkErr := hasPendingKnowledgeWork(filePath)
						if checkErr != nil {
							slog.Warn("failed to check pending knowledge work on dm db; targeting for safety", "path", filePath, "error", checkErr)
							hasWork = true
						}
						if hasWork {
							if _, openErr := p.GetKnowledgeIndexer(ctx, rawChatID, true); openErr == nil {
								knownTargets[rawChatID] = struct{}{}
							}
						}
					}
				}
			}
		}
	}

	targets := make([]string, 0, len(knownTargets))
	for cid := range knownTargets {
		targets = append(targets, cid)
	}
	return targets
}

// ActiveStores discovers and returns durable FSM stores for all existing or active chat databases.
func (p *MemoryStoreProvider) ActiveStores(ctx context.Context) ([]*fsm.Store, error) {
	if p.memMgr == nil {
		return nil, nil
	}

	p.initOnce.Do(func() {
		p.discoverStores(ctx)
	})

	p.mu.RLock()
	entries := make([]*storeEntry, 0, len(p.storeEntries))
	for _, entry := range p.storeEntries {
		entries = append(entries, entry)
	}
	p.mu.RUnlock()

	stores := make([]*fsm.Store, 0, len(entries))
	for _, entry := range entries {
		entry.mu.Lock()
		st := entry.store
		entry.mu.Unlock()
		if st != nil {
			stores = append(stores, st)
		}
	}

	return stores, nil
}

// ActiveSchedulerStores discovers and returns isolated scheduler stores for all active chat databases.
func (p *MemoryStoreProvider) ActiveSchedulerStores(ctx context.Context) ([]*scheduler.Store, error) {
	if p.memMgr == nil {
		return nil, nil
	}

	p.initOnce.Do(func() {
		p.discoverStores(ctx)
	})

	p.mu.RLock()
	entries := make([]*storeEntry, 0, len(p.storeEntries))
	for _, entry := range p.storeEntries {
		entries = append(entries, entry)
	}
	p.mu.RUnlock()

	stores := make([]*scheduler.Store, 0, len(entries))
	for _, entry := range entries {
		entry.mu.Lock()
		st := entry.sStore
		entry.mu.Unlock()
		if st != nil {
			stores = append(stores, st)
		}
	}

	return stores, nil
}

// ActiveTrajectoryStores discovers and returns isolated trajectory stores for all active chat databases.
func (p *MemoryStoreProvider) ActiveTrajectoryStores(ctx context.Context) ([]trajectory.Store, error) {
	if p.memMgr == nil {
		return nil, nil
	}

	p.initOnce.Do(func() {
		p.discoverStores(ctx)
	})

	p.mu.RLock()
	entries := make([]*storeEntry, 0, len(p.storeEntries))
	for _, entry := range p.storeEntries {
		entries = append(entries, entry)
	}
	p.mu.RUnlock()

	stores := make([]trajectory.Store, 0, len(entries))
	for _, entry := range entries {
		entry.mu.Lock()
		st := entry.tStore
		entry.mu.Unlock()
		if st != nil {
			stores = append(stores, st)
		}
	}

	return stores, nil
}

// SleepTargetInfo describes canonical metadata discovered read-only from a per-chat SQLite database.
type SleepTargetInfo struct {
	FrontendID      string
	ChatID          string
	IsDM            bool
	DBPath          string
	MaintenanceOnly bool
	KnownActors     []string
}

// GetRawDB returns the underlying SQLite connection for a chat database.
func (p *MemoryStoreProvider) GetRawDB(ctx context.Context, chatID string, isDM bool) (*sql.DB, error) {
	if p == nil || p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}
	cortexDB, err := p.memMgr.GetDB(ctx, chatID, isDM)
	if err != nil {
		return nil, err
	}
	if cortexDB == nil || cortexDB.SQL() == nil {
		return nil, fmt.Errorf("raw sql database is nil for chat %s", chatID)
	}
	return cortexDB.SQL(), nil
}

// PruneStaleEpisodes delegates atomic episodic retention pruning to the underlying memory manager.
func (p *MemoryStoreProvider) PruneStaleEpisodes(ctx context.Context, chatID string, isDM bool, opts memory.EpisodePruneOptions) (*memory.EpisodePruneReport, error) {
	if p == nil || p.memMgr == nil {
		return nil, fmt.Errorf("memory manager is nil")
	}
	return p.memMgr.PruneStaleEpisodes(ctx, chatID, isDM, opts)
}

// DiscoverSleepTargets scans per-chat SQLite files read-only to resolve canonical chat identities
// without relying on lossy sanitized filename stems as authoritative IDs.
func (p *MemoryStoreProvider) DiscoverSleepTargets(ctx context.Context) ([]SleepTargetInfo, error) {
	if p == nil || p.dataDir == "" {
		return nil, nil
	}

	entries, err := os.ReadDir(p.dataDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("read data directory %s: %w", p.dataDir, err)
	}

	targets := make([]SleepTargetInfo, 0, len(entries))
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		filePath := filepath.Join(p.dataDir, name)

		if name == "townhall.db" {
			target, err := inspectTownhallSleepTarget(ctx, filePath)
			if err != nil {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				slog.Warn("skipping unreadable townhall sleep target", "path", filePath, "error", err)
				continue
			}
			targets = append(targets, target)
			continue
		}

		if strings.HasPrefix(name, "dm_") && strings.HasSuffix(name, ".db") {
			stem := strings.TrimSuffix(strings.TrimPrefix(name, "dm_"), ".db")
			if stem == "" {
				continue
			}
			dmTargets, err := inspectDMSleepTarget(ctx, filePath, stem)
			if err != nil {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				slog.Warn("skipping unreadable dm sleep target", "path", filePath, "error", err)
				continue
			}
			targets = append(targets, dmTargets...)
		}
	}

	return targets, nil
}

func inspectTownhallSleepTarget(ctx context.Context, dbPath string) (SleepTargetInfo, error) {
	target := SleepTargetInfo{
		FrontendID: "besedka",
		ChatID:     "townhall",
		IsDM:       false,
		DBPath:     dbPath,
	}

	fi, err := os.Stat(dbPath)
	if err != nil || fi.Size() == 0 {
		return target, err
	}

	db, err := sql.Open("sqlite", fmt.Sprintf("file:%s?mode=ro", dbPath))
	if err != nil {
		return SleepTargetInfo{}, err
	}
	defer func() { _ = db.Close() }()

	if exists, err := tableExistsSQLite(ctx, db, "agent_trajectories"); err != nil {
		return SleepTargetInfo{}, err
	} else if exists {
		frontends, err := queryDistinctStrings(ctx, db, "SELECT DISTINCT frontend_id FROM agent_trajectories WHERE frontend_id != ''")
		if err != nil {
			return SleepTargetInfo{}, err
		}
		if len(frontends) == 1 {
			target.FrontendID = frontends[0]
		}
	}
	return target, nil
}

func inspectDMSleepTarget(ctx context.Context, dbPath, stem string) ([]SleepTargetInfo, error) {
	fallbackTarget := SleepTargetInfo{
		ChatID:          stem,
		IsDM:            true,
		DBPath:          dbPath,
		MaintenanceOnly: true,
	}

	fi, err := os.Stat(dbPath)
	if err != nil {
		return nil, err
	}
	if fi.Size() == 0 {
		return []SleepTargetInfo{fallbackTarget}, nil
	}

	db, err := sql.Open("sqlite", fmt.Sprintf("file:%s?mode=ro", dbPath))
	if err != nil {
		return nil, err
	}
	defer func() { _ = db.Close() }()

	chatIDs := make(map[string]struct{})
	frontendIDs := make(map[string]struct{})
	actorIDs := make(map[string]struct{})

	if exists, err := tableExistsSQLite(ctx, db, "agent_trajectories"); err != nil {
		return nil, err
	} else if exists {
		rows, err := db.QueryContext(ctx, "SELECT DISTINCT frontend_id, session_id FROM agent_trajectories WHERE session_id != '' AND session_id != 'townhall'")
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var fe, sid string
			if scanErr := rows.Scan(&fe, &sid); scanErr != nil {
				_ = rows.Close()
				return nil, scanErr
			}
			if fe != "" {
				frontendIDs[fe] = struct{}{}
			}
			if sid != "" {
				chatIDs[sid] = struct{}{}
			}
		}
		if rowsErr := rows.Err(); rowsErr != nil {
			_ = rows.Close()
			return nil, rowsErr
		}
		_ = rows.Close()

		actors, err := queryDistinctStrings(ctx, db, "SELECT DISTINCT actor_id FROM agent_trajectories WHERE actor_id != ''")
		if err != nil {
			return nil, err
		}
		for _, a := range actors {
			actorIDs[a] = struct{}{}
		}
	}

	if exists, err := tableExistsSQLite(ctx, db, "knowledge_items"); err != nil {
		return nil, err
	} else if exists {
		cids, err := queryDistinctStrings(ctx, db, "SELECT DISTINCT chat_id FROM knowledge_items WHERE chat_id != '' AND chat_id != 'townhall'")
		if err != nil {
			return nil, err
		}
		for _, c := range cids {
			chatIDs[c] = struct{}{}
		}

		users, err := queryDistinctStrings(ctx, db, "SELECT DISTINCT user_id FROM knowledge_items WHERE user_id != ''")
		if err != nil {
			return nil, err
		}
		for _, u := range users {
			actorIDs[u] = struct{}{}
		}
	}

	if exists, err := tableExistsSQLite(ctx, db, "memory_episodes"); err != nil {
		return nil, err
	} else if exists {
		cids, err := queryDistinctStrings(ctx, db, "SELECT DISTINCT chat_id FROM memory_episodes WHERE chat_id != '' AND chat_id != 'townhall'")
		if err != nil {
			return nil, err
		}
		for _, c := range cids {
			chatIDs[c] = struct{}{}
		}
	}

	knownActors := sortedKeys(actorIDs)
	fallbackTarget.KnownActors = knownActors

	sortedChats := sortedKeys(chatIDs)
	if len(sortedChats) == 0 {
		return []SleepTargetInfo{fallbackTarget}, nil
	}

	if len(sortedChats) == 1 && len(frontendIDs) <= 1 && memory.SanitizeChatID(sortedChats[0]) == stem {
		canonicalChatID := sortedChats[0]
		canonicalFrontend := "besedka"
		if len(frontendIDs) == 1 {
			canonicalFrontend = sortedKeys(frontendIDs)[0]
		} else if canonicalChatID == "cli" {
			canonicalFrontend = "cli"
		}
		return []SleepTargetInfo{{
			FrontendID:      canonicalFrontend,
			ChatID:          canonicalChatID,
			IsDM:            true,
			DBPath:          dbPath,
			MaintenanceOnly: false,
			KnownActors:     knownActors,
		}}, nil
	}

	// Ambiguous or colliding database: preserve canonical chat_ids for MaintenanceOnly pruning
	// without enabling skill reflection or DM notifications.
	var maintTargets []SleepTargetInfo
	for _, cid := range sortedChats {
		if memory.SanitizeChatID(cid) == stem {
			maintTargets = append(maintTargets, SleepTargetInfo{
				ChatID:          cid,
				IsDM:            true,
				DBPath:          dbPath,
				MaintenanceOnly: true,
				KnownActors:     knownActors,
			})
		}
	}
	if len(maintTargets) == 0 {
		maintTargets = append(maintTargets, fallbackTarget)
	}
	return maintTargets, nil
}

func tableExistsSQLite(ctx context.Context, db *sql.DB, tableName string) (bool, error) {
	var exists int
	err := db.QueryRowContext(ctx, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", tableName).Scan(&exists)
	if err == nil {
		return true, nil
	}
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	return false, err
}

func queryDistinctStrings(ctx context.Context, db *sql.DB, query string) ([]string, error) {
	rows, err := db.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var out []string
	for rows.Next() {
		var val string
		if err := rows.Scan(&val); err != nil {
			return nil, err
		}
		out = append(out, val)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

func sortedKeys(m map[string]struct{}) []string {
	if len(m) == 0 {
		return nil
	}
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
