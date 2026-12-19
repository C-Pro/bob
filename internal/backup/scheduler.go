package backup

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/google/uuid"
)

const initPendingFile = ".bob-backup-init-pending.json"

type initPendingRecord struct {
	Endpoint    string   `json:"endpoint"`
	Bucket      string   `json:"bucket"`
	Prefix      string   `json:"prefix"`
	Generations []string `json:"generations"`
}

// Scheduler manages scheduled and on-demand BOBB v2 database backups to object storage.
type Scheduler struct {
	cfg       *config.Config
	obj       *objectstore.Client
	activeDBs func() map[string]*sql.DB
	interval  time.Duration
	keep      int
	prefix    string
	now       func() time.Time
	newTicker func(time.Duration) (<-chan time.Time, func())
	sem       chan struct{}
}

// NewScheduler creates an initialized Scheduler.
func NewScheduler(cfg *config.Config, obj *objectstore.Client, activeDBs func() map[string]*sql.DB) *Scheduler {
	prefix := cfg.S3BackupPrefix
	if prefix == "" {
		prefix = "bob_agent/"
	}
	keep := cfg.S3BackupKeep
	if keep < 1 {
		keep = 7
	}
	interval := cfg.S3BackupInterval
	if interval <= 0 {
		interval = time.Hour
	}

	return &Scheduler{
		cfg:       cfg,
		obj:       obj,
		activeDBs: activeDBs,
		interval:  interval,
		keep:      keep,
		prefix:    prefix,
		now:       time.Now,
		newTicker: func(d time.Duration) (<-chan time.Time, func()) {
			t := time.NewTicker(d)
			return t.C, t.Stop
		},
		sem: make(chan struct{}, 1),
	}
}

// Run executes periodic backups on every tick of the configured interval until ctx is canceled.
func (s *Scheduler) Run(ctx context.Context) error {
	tickCh, stop := s.newTicker(s.interval)
	defer stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-tickCh:
			if err := s.DoBackup(ctx); err != nil {
				slog.Error("scheduled database backup failed", "error", err)
			}
		}
	}
}

// DoBackup takes a full BOBB v2 snapshot of all databases, publishes manifest.bobb conditionally,
// prunes expired generations, and runs conservative orphan GC.
func (s *Scheduler) DoBackup(ctx context.Context) error {
	return s.DoBackupWithOptions(ctx, true)
}

// DoShutdownBackup executes a final backup during graceful shutdown without running orphan GC.
func (s *Scheduler) DoShutdownBackup(ctx context.Context) error {
	return s.DoBackupWithOptions(ctx, false)
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	syncErr := d.Sync()
	closeErr := d.Close()
	return errors.Join(syncErr, closeErr)
}

func loadInitPending(dataDir string) (*initPendingRecord, error) {
	p := filepath.Join(dataDir, initPendingFile)
	f, err := os.Open(p)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("failed to open %s: %w", initPendingFile, err)
	}
	defer func() { _ = f.Close() }()

	const maxPendingBytes = 1 << 20
	data, err := io.ReadAll(io.LimitReader(f, maxPendingBytes+1))
	if err != nil {
		return nil, fmt.Errorf("failed to read %s: %w", initPendingFile, err)
	}
	if int64(len(data)) > maxPendingBytes {
		return nil, fmt.Errorf("%s exceeds %d byte limit", initPendingFile, maxPendingBytes)
	}

	var rec initPendingRecord
	if err := json.Unmarshal(data, &rec); err != nil {
		return nil, fmt.Errorf("failed to parse %s: %w", initPendingFile, err)
	}
	return &rec, nil
}

func saveInitPending(dataDir string, rec *initPendingRecord) error {
	p := filepath.Join(dataDir, initPendingFile)
	data, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dataDir, ".init-pending-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}()
	if _, err := tmp.Write(data); err != nil {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, p); err != nil {
		return err
	}
	return syncDir(dataDir)
}

func clearInitPending(dataDir string) error {
	p := filepath.Join(dataDir, initPendingFile)
	err := os.Remove(p)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("failed to remove %s: %w", initPendingFile, err)
	}
	return syncDir(dataDir)
}

// DoBackupWithOptions executes a full backup generation and conditionally enables orphan GC.
func (s *Scheduler) DoBackupWithOptions(ctx context.Context, runOrphanGC bool) error {
	if s.obj == nil {
		return fmt.Errorf("object storage is not configured")
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	select {
	case s.sem <- struct{}{}:
		defer func() { <-s.sem }()
	case <-ctx.Done():
		return ctx.Err()
	}

	unlock, err := AcquireBackupLock(ctx, s.cfg.DataDir)
	if err != nil {
		return fmt.Errorf("failed to acquire backup lock: %w", err)
	}
	defer func() {
		if unErr := unlock(); unErr != nil {
			slog.Warn("failed to release backup lock", "error", unErr)
		}
	}()

	if err := CheckNoPendingRestoreJournal(s.cfg.DataDir); err != nil {
		return fmt.Errorf("backup refused: %w", err)
	}

	keyring := s.cfg.BackupKeyring
	if keyring == nil {
		keyring, err = s.cfg.LoadBackupKeyring()
		if err != nil {
			return fmt.Errorf("failed to load backup keyring: %w", err)
		}
	}
	if keyring == nil || !keyring.HasActive {
		return fmt.Errorf("BACKUP_ENCRYPTION_KEY is required for backups")
	}

	var dbs map[string]*sql.DB
	if s.activeDBs != nil {
		dbs = s.activeDBs()
	}

	targets, err := DiscoverDBTargets(s.cfg.DataDir, dbs)
	if err != nil {
		return fmt.Errorf("failed to discover databases: %w", err)
	}
	if len(targets) == 0 {
		slog.Info("no databases found to backup")
		return nil
	}

	if err := os.MkdirAll(s.cfg.DataDir, 0755); err != nil {
		return fmt.Errorf("failed to create data directory: %w", err)
	}

	tmpDir, err := os.MkdirTemp(s.cfg.DataDir, "bob-backup-*")
	if err != nil {
		return fmt.Errorf("failed to create temporary backup directory: %w", err)
	}
	_ = os.Chmod(tmpDir, 0700)
	defer func() { _ = os.RemoveAll(tmpDir) }()

	fetched, err := FetchManifestV2(ctx, s.obj, s.prefix, keyring)
	if err != nil {
		return fmt.Errorf("failed to fetch backup manifest: %w", err)
	}
	if fetched.Found && !isStrongQuotedETag(fetched.ETag) {
		return fmt.Errorf("backup: manifest GET returned missing or weak ETag %q; refusing unsafe update", fetched.ETag)
	}

	genID := uuid.New()
	var pendingRec *initPendingRecord
	if fetched.Found {
		if err := clearInitPending(s.cfg.DataDir); err != nil {
			return fmt.Errorf("failed to clear stale initial publication record: %w", err)
		}
	} else {
		existingV2, listErr := s.obj.List(ctx, s.prefix+"v2/")
		if listErr != nil {
			return fmt.Errorf("failed to verify v2 prefix when manifest.bobb is absent: %w", listErr)
		}
		pendingRec, err = loadInitPending(s.cfg.DataDir)
		if err != nil {
			return fmt.Errorf("failed to inspect initial publication record: %w", err)
		}
		sameRepo := pendingRec != nil &&
			pendingRec.Endpoint == s.cfg.S3Endpoint &&
			pendingRec.Bucket == s.cfg.S3Bucket &&
			pendingRec.Prefix == s.prefix
		allowedPending := make(map[string]struct{})
		if sameRepo {
			for _, g := range pendingRec.Generations {
				allowedPending[g] = struct{}{}
			}
		}
		for _, o := range existingV2 {
			g, _, ok := parseV2ObjectKey(s.prefix, o.Key)
			if !ok {
				return fmt.Errorf("backup: refusing to initialize manifest while unknown object %q exists under v2/", o.Key)
			}
			if _, known := allowedPending[g]; !known {
				return fmt.Errorf("backup: refusing to initialize manifest while unrecorded v2 generation %s exists (manifest.bobb may have been deleted)", g)
			}
		}
		if !sameRepo {
			pendingRec = &initPendingRecord{
				Endpoint: s.cfg.S3Endpoint,
				Bucket:   s.cfg.S3Bucket,
				Prefix:   s.prefix,
			}
		}
		pendingRec.Generations = append(pendingRec.Generations, genID.String())
		if err := saveInitPending(s.cfg.DataDir, pendingRec); err != nil {
			return fmt.Errorf("failed to persist initial publication record: %w", err)
		}
	}

	rawSaltSlice, err := genSalt()
	if err != nil {
		return fmt.Errorf("failed to generate generation salt: %w", err)
	}
	var genSaltBytes [16]byte
	copy(genSaltBytes[:], rawSaltSlice)

	var uploadedKeys []string
	cleanupUploaded := func() {
		if ctx.Err() != nil {
			return
		}
		for _, k := range uploadedKeys {
			_ = s.obj.Delete(ctx, k)
		}
	}

	newDBs := make([]DBArtifactV2, 0, len(targets))
	for _, target := range targets {
		snapFile, err := SnapshotDatabase(ctx, target, tmpDir)
		if err != nil {
			cleanupUploaded()
			return fmt.Errorf("failed to snapshot %s: %w", target.Name, err)
		}

		objID := uuid.New()
		hdr, err := NewHeaderV2(ArtifactSnapshot, keyring.Active.ID, genSaltBytes, genID, objID)
		if err != nil {
			_ = os.Remove(snapFile)
			cleanupUploaded()
			return err
		}

		artifactFile := filepath.Join(tmpDir, fmt.Sprintf("%s.artifact.bk", objID.String()))
		artF, err := os.OpenFile(artifactFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0600)
		if err != nil {
			_ = os.Remove(snapFile)
			cleanupUploaded()
			return fmt.Errorf("failed to create artifact file: %w", err)
		}

		artInfo, encErr := EncodeSnapshotV2(ctx, snapFile, keyring.Active, hdr, target.Name, artF)
		closeErr := artF.Close()
		_ = os.Remove(snapFile)
		if encErr != nil {
			_ = os.Remove(artifactFile)
			cleanupUploaded()
			return fmt.Errorf("failed to encode snapshot for %s: %w", target.Name, encErr)
		}
		if closeErr != nil {
			_ = os.Remove(artifactFile)
			cleanupUploaded()
			return fmt.Errorf("failed to close encoded artifact for %s: %w", target.Name, closeErr)
		}

		uploadF, err := os.Open(artifactFile)
		if err != nil {
			_ = os.Remove(artifactFile)
			cleanupUploaded()
			return fmt.Errorf("failed to open artifact file for upload: %w", err)
		}

		objKey := ObjectKeyV2(s.prefix, genID.String(), objID.String())
		putErr := s.obj.Put(ctx, objKey, uploadF, artInfo.CiphertextSize)
		_ = uploadF.Close()
		_ = os.Remove(artifactFile)
		if putErr != nil {
			cleanupUploaded()
			return fmt.Errorf("failed to upload backup for %s: %w", target.Name, putErr)
		}
		uploadedKeys = append(uploadedKeys, objKey)
		slog.Info("database backup uploaded", "db", target.Name, "generation", genID.String(), "bytes", artInfo.CiphertextSize)

		newDBs = append(newDBs, DBArtifactV2{
			Name:           target.Name,
			ObjectID:       objID.String(),
			PlaintextSize:  artInfo.PlaintextSize,
			CiphertextSize: artInfo.CiphertextSize,
			SHA256:         artInfo.SHA256,
		})
	}

	createdAt := s.now().UTC()
	var revision uint64 = 1
	var priorGens []GenerationV2
	if fetched.Found && fetched.Manifest != nil {
		revision = fetched.Manifest.Revision + 1
		priorGens = fetched.Manifest.Generations
		if len(priorGens) > 0 && createdAt.Before(priorGens[0].CreatedAt) {
			createdAt = priorGens[0].CreatedAt
		}
	}

	generations := make([]GenerationV2, 0, 1+len(priorGens))
	generations = append(generations, GenerationV2{
		GenerationID: genID.String(),
		CreatedAt:    createdAt,
		KID:          keyring.Active.IDHex(),
		Databases:    newDBs,
	})
	generations = append(generations, priorGens...)
	if len(generations) > s.keep {
		generations = generations[:s.keep]
	}

	newManifest := &ManifestV2{
		Version:           ManifestVersion2,
		Revision:          revision,
		UpdatedAt:         createdAt,
		CurrentGeneration: genID.String(),
		Generations:       generations,
	}

	manifestObjID := uuid.New()
	mSaltSlice, err := genSalt()
	if err != nil {
		cleanupUploaded()
		return fmt.Errorf("failed to generate manifest salt: %w", err)
	}
	var mSalt [16]byte
	copy(mSalt[:], mSaltSlice)

	manifestBytes, err := EncodeManifestV2(keyring.Active, newManifest, mSalt, genID, manifestObjID)
	if err != nil {
		cleanupUploaded()
		return fmt.Errorf("failed to encode backup manifest: %w", err)
	}

	pubErr := PutManifestV2Conditional(ctx, s.obj, s.prefix, manifestBytes, fetched.ETag, !fetched.Found)
	if pubErr != nil {
		if isConditionalConflict(pubErr) {
			cleanupUploaded()
			return fmt.Errorf("backup manifest publication conflict (aborting without pruning): %w", pubErr)
		}

		// Ambiguous error (timeout/transport/5xx): re-GET manifest.bobb within ctx's budget to determine whether publication committed.
		if ctx.Err() != nil {
			return fmt.Errorf("failed to publish backup manifest: %w", pubErr)
		}
		verifyCtx, verifyCancel := context.WithTimeout(ctx, 5*time.Second)
		defer verifyCancel()

		confirmed, getErr := FetchManifestV2(verifyCtx, s.obj, s.prefix, keyring)
		if getErr == nil && confirmed.Found && confirmed.Manifest != nil &&
			confirmed.Manifest.CurrentGeneration == genID.String() &&
			uuid.UUID(confirmed.Header.ObjectID) == manifestObjID {
			slog.Warn("backup manifest publication confirmed after ambiguous upload error", "generation", genID.String())
		} else {
			return fmt.Errorf("failed to publish backup manifest: %w", pubErr)
		}
	}

	// Clear any initial pending-publication record once manifest.bobb is confirmed on storage.
	if err := clearInitPending(s.cfg.DataDir); err != nil {
		slog.Warn("failed to remove initial publication record after manifest commit", "error", err)
	}

	if fetched.Found && fetched.Manifest != nil {
		if err := PruneDroppedGenerations(ctx, s.obj, s.prefix, fetched.Manifest, newManifest); err != nil {
			slog.Warn("retention pruning failed after manifest publication", "error", err)
		}
	}

	if runOrphanGC {
		if _, err := GarbageCollectOrphans(ctx, s.obj, s.prefix, keyring, newManifest, s.now().UTC(), defaultOrphanGracePeriod); err != nil {
			slog.Warn("orphan garbage collection skipped/failed", "error", err)
		}
	}

	slog.Info("database backup process completed successfully", "databases", len(targets), "generation", genID.String(), "revision", revision)
	return nil
}

func isConditionalConflict(err error) bool {
	if errors.Is(err, objectstore.ErrPreconditionFailed) {
		return true
	}
	var apiErr *objectstore.APIError
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusConflict
}
