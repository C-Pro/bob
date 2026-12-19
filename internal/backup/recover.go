package backup

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/google/uuid"
	_ "modernc.org/sqlite"
)

const (
	restoreStagingDirName  = ".restore-staging"
	restoreJournalFileName = ".restore-journal.json"
	legacyRestoreGenPrefix = "legacy-v1:"
	maxRestoreJournalBytes = MaxManifestBytes
)

var (
	copyVerifiedFileFn = copyVerifiedFileAtomically
	chmodDirFn         = os.Chmod
)

// RestoreJournalFile records the expected plaintext size and SHA-256 of a staged database.
type RestoreJournalFile struct {
	Name          string `json:"name"`
	PlaintextSize int64  `json:"plaintext_size"`
	PlainSHA256   string `json:"plain_sha256"`
}

// RestoreJournal records a verified staged restore generation prior to atomic promotion.
type RestoreJournal struct {
	Version      int                  `json:"version"`
	GenerationID string               `json:"generation_id"`
	Files        []RestoreJournalFile `json:"files"`
}

func isRecognizedLocalStateFile(name string) (baseDB string, isSidecar bool, ok bool) {
	if ValidateDBName(name) == nil {
		return name, false, true
	}
	if strings.HasSuffix(name, "-wal") {
		base := strings.TrimSuffix(name, "-wal")
		if ValidateDBName(base) == nil {
			return base, true, true
		}
	}
	if strings.HasSuffix(name, "-shm") {
		base := strings.TrimSuffix(name, "-shm")
		if ValidateDBName(base) == nil {
			return base, true, true
		}
	}
	return "", false, false
}

// HasExistingDatabases checks if any recognized Bob SQLite databases (.db, -wal, -shm) exist in dataDir,
// validating that recognized entries are regular non-symlink files (with SQLite magic for .db files).
func HasExistingDatabases(dataDir string) (bool, error) {
	entries, err := os.ReadDir(dataDir)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, fmt.Errorf("failed to read data directory: %w", err)
	}

	var foundAny, foundBob bool
	for _, entry := range entries {
		name := entry.Name()
		_, isSidecar, ok := isRecognizedLocalStateFile(name)
		if !ok {
			continue
		}
		p := filepath.Join(dataDir, name)
		linfo, lerr := os.Lstat(p)
		if lerr != nil {
			return false, fmt.Errorf("failed to stat local database state %s: %w", name, lerr)
		}
		if linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
			return false, fmt.Errorf("backup: refusing symlink or non-regular local database state %s", name)
		}
		if !isSidecar && !HasSQLiteMagic(p) {
			return false, fmt.Errorf("backup: existing local database %s does not have a valid SQLite header", name)
		}
		foundAny = true
		if name == "bob.db" {
			foundBob = true
		}
	}
	if foundAny && !foundBob {
		if _, statErr := os.Lstat(filepath.Join(dataDir, restoreJournalFileName)); os.IsNotExist(statErr) {
			slog.Warn("recognized local database files exist without bob.db; preserving local state and skipping remote restore", "dataDir", dataDir)
		}
	}
	return foundAny, nil
}

// CheckNoPendingRestoreJournal fails closed if an incomplete restore journal exists in dataDir.
func CheckNoPendingRestoreJournal(dataDir string) error {
	j, err := loadRestoreJournal(dataDir)
	if err != nil {
		return err
	}
	if j != nil {
		return fmt.Errorf("backup: incomplete restore journal %s exists for generation %s; complete S3 recovery before continuing", restoreJournalFileName, j.GenerationID)
	}
	return nil
}

func fileSizeAndSHA256(ctx context.Context, path string) (int64, string, error) {
	if err := ctx.Err(); err != nil {
		return 0, "", err
	}
	linfo, err := os.Lstat(path)
	if err != nil {
		return 0, "", err
	}
	if linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
		return 0, "", fmt.Errorf("backup: %s must be a regular non-symlink file", filepath.Base(path))
	}
	f, err := os.Open(path)
	if err != nil {
		return 0, "", err
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil || !os.SameFile(linfo, info) || !info.Mode().IsRegular() {
		return 0, "", fmt.Errorf("backup: %s changed or invalid during hash", filepath.Base(path))
	}
	h := sha256.New()
	n, err := io.Copy(h, &contextReader{ctx: ctx, r: f})
	if err != nil {
		return 0, "", err
	}
	return n, hex.EncodeToString(h.Sum(nil)), nil
}

func verifySQLiteDB(ctx context.Context, path string, fullIntegrity bool) error {
	if !HasSQLiteMagic(path) {
		return fmt.Errorf("backup: %s is not a valid regular SQLite database", filepath.Base(path))
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		return fmt.Errorf("failed to resolve absolute path for %s: %w", filepath.Base(path), err)
	}
	dsn := (&url.URL{
		Scheme:   "file",
		Path:     filepath.ToSlash(absPath),
		RawQuery: "mode=ro",
	}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return fmt.Errorf("failed to open staged database %s: %w", filepath.Base(path), err)
	}
	defer func() { _ = db.Close() }()

	pragma := "PRAGMA quick_check;"
	if fullIntegrity {
		pragma = "PRAGMA integrity_check;"
	}
	rows, err := db.QueryContext(ctx, pragma)
	if err != nil {
		return fmt.Errorf("sqlite integrity check failed for %s: %w", filepath.Base(path), err)
	}
	defer func() { _ = rows.Close() }()

	var results []string
	for rows.Next() {
		var val string
		if err := rows.Scan(&val); err != nil {
			return fmt.Errorf("failed to scan integrity check result for %s: %w", filepath.Base(path), err)
		}
		results = append(results, val)
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("integrity check iteration failed for %s: %w", filepath.Base(path), err)
	}
	if len(results) != 1 || results[0] != "ok" {
		return fmt.Errorf("sqlite integrity check failed for %s: %v", filepath.Base(path), results)
	}
	if err := rows.Close(); err != nil {
		return err
	}
	return db.Close()
}

func ensurePrivateDir(path string) error {
	linfo, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			if mkErr := os.MkdirAll(path, 0700); mkErr != nil {
				return mkErr
			}
			return chmodDirFn(path, 0700)
		}
		return err
	}
	if linfo.Mode()&os.ModeSymlink != 0 || !linfo.IsDir() {
		return fmt.Errorf("backup: %s must be a real directory, not a symlink or file", path)
	}
	return chmodDirFn(path, 0700)
}

// ensureDataDir prepares the runtime DATA_DIR. Pre-existing bind-mounted directories
// owned by another UID may return os.ErrPermission on chmod 0700; host mounts should
// preferably be owned by UID 10001 mode 0700 and must have exclusively trusted local writers.
func ensureDataDir(path string) error {
	linfo, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			if mkErr := os.MkdirAll(path, 0700); mkErr != nil {
				return mkErr
			}
			return chmodDirFn(path, 0700)
		}
		return err
	}
	if linfo.Mode()&os.ModeSymlink != 0 || !linfo.IsDir() {
		return fmt.Errorf("backup: %s must be a real directory, not a symlink or file", path)
	}
	if chErr := chmodDirFn(path, 0700); chErr != nil {
		if errors.Is(chErr, os.ErrPermission) {
			slog.Warn("could not chmod existing data directory to 0700; continuing with existing permissions", "path", path, "error", chErr)
			return nil
		}
		return chErr
	}
	return nil
}

func isValidJournalGenerationID(genID string) bool {
	if strings.HasPrefix(genID, legacyRestoreGenPrefix) {
		return isLowerHex(strings.TrimPrefix(genID, legacyRestoreGenPrefix), 64)
	}
	_, err := isCanonicalUUIDv4(genID)
	return err == nil
}

func loadRestoreJournal(dataDir string) (*RestoreJournal, error) {
	p := filepath.Join(dataDir, restoreJournalFileName)
	linfo, err := os.Lstat(p)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("failed to stat restore journal: %w", err)
	}
	if linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
		return nil, fmt.Errorf("backup: restore journal must be a regular non-symlink file")
	}
	f, err := os.Open(p)
	if err != nil {
		return nil, fmt.Errorf("failed to open restore journal: %w", err)
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil || !os.SameFile(linfo, info) || !info.Mode().IsRegular() {
		return nil, fmt.Errorf("backup: restore journal changed or invalid")
	}

	data, err := io.ReadAll(io.LimitReader(f, maxRestoreJournalBytes+1))
	if err != nil {
		return nil, fmt.Errorf("failed to read restore journal: %w", err)
	}
	if int64(len(data)) > maxRestoreJournalBytes {
		return nil, fmt.Errorf("backup: restore journal exceeds %d byte limit", maxRestoreJournalBytes)
	}

	if err := checkNoDuplicateJSONKeys(data); err != nil {
		return nil, fmt.Errorf("backup: corrupt restore journal: %w", err)
	}
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	var j RestoreJournal
	if err := dec.Decode(&j); err != nil {
		return nil, fmt.Errorf("backup: corrupt restore journal: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, fmt.Errorf("backup: trailing data in restore journal")
	}
	if j.Version != 1 {
		return nil, fmt.Errorf("backup: unsupported restore journal version %d", j.Version)
	}
	if !isValidJournalGenerationID(j.GenerationID) {
		return nil, fmt.Errorf("backup: invalid generation_id in restore journal")
	}
	if len(j.Files) == 0 || len(j.Files) > MaxManifestDBsPerGen {
		return nil, fmt.Errorf("backup: invalid file list in restore journal")
	}
	seen := make(map[string]struct{}, len(j.Files))
	for _, jf := range j.Files {
		if err := ValidateDBName(jf.Name); err != nil {
			return nil, fmt.Errorf("backup: invalid file %q in restore journal: %w", jf.Name, err)
		}
		if _, dup := seen[jf.Name]; dup {
			return nil, fmt.Errorf("backup: duplicate file %q in restore journal", jf.Name)
		}
		seen[jf.Name] = struct{}{}
		if jf.PlaintextSize <= 0 || jf.PlaintextSize > MaxSnapshotBytes {
			return nil, fmt.Errorf("backup: invalid plaintext_size %d for %s in restore journal", jf.PlaintextSize, jf.Name)
		}
		if !isLowerHex(jf.PlainSHA256, 64) {
			return nil, fmt.Errorf("backup: invalid plain_sha256 for %s in restore journal", jf.Name)
		}
	}
	return &j, nil
}

func saveRestoreJournal(dataDir string, j *RestoreJournal) error {
	p := filepath.Join(dataDir, restoreJournalFileName)
	data, err := json.Marshal(j)
	if err != nil {
		return err
	}
	if int64(len(data)) > maxRestoreJournalBytes {
		return fmt.Errorf("backup: restore journal exceeds %d byte limit", maxRestoreJournalBytes)
	}
	tmp, err := os.CreateTemp(dataDir, ".restore-journal-*.tmp")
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

func clearRestoreJournal(dataDir string) error {
	p := filepath.Join(dataDir, restoreJournalFileName)
	err := os.Remove(p)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	return syncDir(dataDir)
}

type countingHashReader struct {
	r io.Reader
	h hash.Hash
	n int64
}

func (chr *countingHashReader) Read(p []byte) (int, error) {
	n, err := chr.r.Read(p)
	if n > 0 {
		chr.n += int64(n)
		_, _ = chr.h.Write(p[:n])
	}
	return n, err
}

func downloadAndStageV2Artifact(
	ctx context.Context,
	obj *objectstore.Client,
	prefix string,
	keyring *config.BackupKeyring,
	gen GenerationV2,
	db DBArtifactV2,
	stagedPath string,
) (int64, string, error) {
	objKey := ObjectKeyV2(prefix, gen.GenerationID, db.ObjectID)
	rc, err := obj.Get(ctx, objKey)
	if err != nil {
		return 0, "", fmt.Errorf("failed to download backup for %s: %w", db.Name, err)
	}
	defer func() { _ = rc.Close() }()

	chr := &countingHashReader{
		r: io.LimitReader(rc, db.CiphertextSize+1),
		h: sha256.New(),
	}
	hdr, plainSize, err := DecodeSnapshotV2(ctx, chr, keyring, db.Name, stagedPath)
	if err != nil {
		return 0, "", fmt.Errorf("failed to decode v2 snapshot %s: %w", db.Name, err)
	}
	if chr.n != db.CiphertextSize {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: ciphertext size mismatch for %s: got %d, want %d", db.Name, chr.n, db.CiphertextSize)
	}
	if gotSHA := hex.EncodeToString(chr.h.Sum(nil)); gotSHA != db.SHA256 {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: sha256 mismatch for %s", db.Name)
	}
	if plainSize != db.PlaintextSize {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: plaintext size mismatch for %s: got %d, want %d", db.Name, plainSize, db.PlaintextSize)
	}
	if hex.EncodeToString(hdr.KeyID[:]) != gen.KID {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: header kid mismatch for %s", db.Name)
	}
	if uuid.UUID(hdr.GenerationID).String() != gen.GenerationID {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: header generation_id mismatch for %s", db.Name)
	}
	if uuid.UUID(hdr.ObjectID).String() != db.ObjectID {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: header object_id mismatch for %s", db.Name)
	}
	gotSize, gotPlainSHA, err := fileSizeAndSHA256(ctx, stagedPath)
	if err != nil {
		_ = os.Remove(stagedPath)
		return 0, "", err
	}
	if gotSize != db.PlaintextSize {
		_ = os.Remove(stagedPath)
		return 0, "", fmt.Errorf("backup: staged file size mismatch for %s: got %d, want %d", db.Name, gotSize, db.PlaintextSize)
	}
	return gotSize, gotPlainSHA, nil
}

func validateResumeDirectories(dataDir, stagingDir string, journal *RestoreJournal) (map[string]RestoreJournalFile, error) {
	expected := make(map[string]RestoreJournalFile, len(journal.Files))
	for _, jf := range journal.Files {
		expected[jf.Name] = jf
	}

	// Reject unexpected recognized DBs or any -wal/-shm sidecars in dataDir
	dataEntries, err := os.ReadDir(dataDir)
	if err != nil {
		return nil, fmt.Errorf("failed to inspect data directory during resume: %w", err)
	}
	for _, entry := range dataEntries {
		name := entry.Name()
		_, isSidecar, ok := isRecognizedLocalStateFile(name)
		if !ok {
			continue
		}
		if isSidecar {
			return nil, fmt.Errorf("backup: unexpected SQLite sidecar %s present during restore resume", name)
		}
		if _, listed := expected[name]; !listed {
			return nil, fmt.Errorf("backup: unexpected local database %s present during restore resume", name)
		}
	}

	// Reject unexpected files, directories, or symlinks inside stagingDir
	stagingEntries, err := os.ReadDir(stagingDir)
	if err != nil {
		return nil, fmt.Errorf("failed to inspect staging directory during resume: %w", err)
	}
	for _, entry := range stagingEntries {
		name := entry.Name()
		sp := filepath.Join(stagingDir, name)
		linfo, lerr := os.Lstat(sp)
		if lerr != nil {
			return nil, fmt.Errorf("failed to stat staged entry %s: %w", name, lerr)
		}
		if linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
			return nil, fmt.Errorf("backup: staged entry %s must be a regular non-symlink file", name)
		}
		if strings.HasPrefix(name, "restore-") && strings.HasSuffix(name, ".tmp") {
			if rmErr := os.Remove(sp); rmErr != nil && !os.IsNotExist(rmErr) {
				return nil, fmt.Errorf("failed to remove incomplete decoder temp file %s: %w", name, rmErr)
			}
			continue
		}
		if _, listed := expected[name]; !listed {
			return nil, fmt.Errorf("backup: unexpected staged file %s during restore resume", name)
		}
	}

	return expected, nil
}

func promoteStagedFiles(dataDir, stagingDir string, names []string) error {
	for _, name := range names {
		destPath := filepath.Join(dataDir, name)
		stagedPath := filepath.Join(stagingDir, name)

		_, sErr := os.Lstat(stagedPath)
		if os.IsNotExist(sErr) {
			if HasSQLiteMagic(destPath) {
				continue
			}
			return fmt.Errorf("backup: staged file %s missing during promotion", name)
		} else if sErr != nil {
			return fmt.Errorf("failed to stat staged file %s: %w", name, sErr)
		}

		// Atomic no-overwrite promotion via hard-link + unlink so existing destinations are never clobbered.
		if err := os.Link(stagedPath, destPath); err != nil {
			return fmt.Errorf("failed to promote %s without overwrite: %w", name, err)
		}
		if err := os.Remove(stagedPath); err != nil {
			return fmt.Errorf("failed to unlink staged file %s after promotion: %w", name, err)
		}
	}
	if err := syncDir(stagingDir); err != nil {
		return err
	}
	return syncDir(dataDir)
}

func validateLegacyEntry(prefix, dbName string, entry DBBackupEntry) error {
	if err := ValidateDBName(dbName); err != nil {
		return err
	}
	if entry.Size <= 0 {
		return fmt.Errorf("backup: legacy entry %s has invalid size %d", dbName, entry.Size)
	}
	expectedPrefix := prefix + dbName + "/"
	if !strings.HasPrefix(entry.Key, expectedPrefix) {
		return fmt.Errorf("backup: legacy key %q escapes prefix %q", entry.Key, expectedPrefix)
	}
	rel := strings.TrimPrefix(entry.Key, expectedPrefix)
	if rel == "" || rel == ".bk" || !strings.HasSuffix(rel, ".bk") {
		return fmt.Errorf("backup: invalid legacy key suffix %q", entry.Key)
	}
	if strings.ContainsAny(rel, `/\`) || strings.Contains(rel, "..") {
		return fmt.Errorf("backup: legacy key %q contains forbidden path characters", entry.Key)
	}
	return nil
}

func fetchLegacyManifestStrict(ctx context.Context, obj *objectstore.Client, prefix string) (*Manifest, string, bool, error) {
	rc, err := obj.Get(ctx, prefix+ManifestFile)
	if err != nil {
		if errors.Is(err, objectstore.ErrNotFound) {
			return nil, "", false, nil
		}
		return nil, "", false, fmt.Errorf("failed to fetch legacy manifest: %w", err)
	}
	defer func() { _ = rc.Close() }()

	data, err := io.ReadAll(io.LimitReader(rc, MaxManifestBytes+1))
	if err != nil {
		return nil, "", false, fmt.Errorf("failed to read legacy manifest payload: %w", err)
	}
	if int64(len(data)) > MaxManifestBytes {
		return nil, "", false, fmt.Errorf("legacy manifest exceeds %d byte limit", MaxManifestBytes)
	}
	if err := checkNoDuplicateJSONKeys(data); err != nil {
		return nil, "", false, fmt.Errorf("legacy manifest JSON error: %w", err)
	}
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	var m Manifest
	if err := dec.Decode(&m); err != nil {
		return nil, "", false, fmt.Errorf("failed to unmarshal legacy manifest JSON: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, "", false, fmt.Errorf("trailing JSON in legacy manifest")
	}
	if m.Version != ManifestVersion {
		return nil, "", false, fmt.Errorf("unsupported legacy manifest version %d", m.Version)
	}
	if len(m.Databases) > MaxManifestDBsPerGen {
		return nil, "", false, fmt.Errorf("legacy manifest exceeds max database count %d", MaxManifestDBsPerGen)
	}
	if m.Databases == nil {
		m.Databases = make(map[string]DBBackupEntry)
	}
	sum := sha256.Sum256(data)
	return &m, hex.EncodeToString(sum[:]), true, nil
}

// RecoverDBsIfMissing performs crash-safe staged recovery from S3 when local recognized DBs are absent
// or when an interrupted-restore journal exists. If initDB is true, recovery is bypassed (unless a
// pending restore journal exists, which fails closed).
func RecoverDBsIfMissing(ctx context.Context, cfg *config.Config, obj *objectstore.Client, initDB bool) (bool, error) {
	if cfg == nil {
		return false, nil
	}
	journal, err := loadRestoreJournal(cfg.DataDir)
	if err != nil {
		return false, err
	}
	if initDB {
		if journal != nil {
			return false, fmt.Errorf("backup: refusing --init-db while incomplete restore journal %s exists for generation %s", restoreJournalFileName, journal.GenerationID)
		}
		slog.Info("database initialization flag set (--init-db); skipping S3 recovery")
		return false, nil
	}
	if obj == nil {
		if journal != nil {
			return false, fmt.Errorf("backup: incomplete restore journal %s exists but S3 is not configured", restoreJournalFileName)
		}
		return false, nil
	}

	if journal == nil {
		exists, err := HasExistingDatabases(cfg.DataDir)
		if err != nil {
			return false, err
		}
		if exists {
			return false, nil
		}
	}

	unlock, err := AcquireBackupLock(ctx, cfg.DataDir)
	if err != nil {
		return false, fmt.Errorf("failed to acquire backup lock for recovery: %w", err)
	}
	defer func() {
		if unErr := unlock(); unErr != nil {
			slog.Warn("failed to release recovery lock", "error", unErr)
		}
	}()

	journal, err = loadRestoreJournal(cfg.DataDir)
	if err != nil {
		return false, err
	}
	if journal == nil {
		exists, err := HasExistingDatabases(cfg.DataDir)
		if err != nil {
			return false, err
		}
		if exists {
			return false, nil
		}
	}

	prefix := cfg.S3BackupPrefix
	if prefix == "" {
		prefix = "bob_agent/"
	}

	keyring := cfg.BackupKeyring
	if keyring == nil {
		keyring, err = cfg.LoadBackupKeyring()
		if err != nil {
			return false, fmt.Errorf("failed to load backup keyring: %w", err)
		}
	}

	var fetched *FetchedManifestV2
	if keyring != nil {
		fetched, err = FetchManifestV2(ctx, obj, prefix, keyring)
		if err != nil {
			return false, fmt.Errorf("failed to fetch manifest.bobb for recovery: %w", err)
		}
	} else {
		if !cfg.BackupAllowLegacyV1 {
			return false, fmt.Errorf("BACKUP_ENCRYPTION_KEY is required for S3 recovery")
		}
		rc, getErr := obj.Get(ctx, prefix+ManifestFileV2)
		if getErr == nil {
			_ = rc.Close()
			return false, fmt.Errorf("manifest.bobb exists in bucket; BACKUP_ENCRYPTION_KEY is required")
		}
		if !errors.Is(getErr, objectstore.ErrNotFound) {
			return false, fmt.Errorf("failed to check manifest.bobb before legacy recovery: %w", getErr)
		}
		fetched = &FetchedManifestV2{Found: false}
	}

	if !fetched.Found {
		v2Objs, listErr := obj.List(ctx, prefix+"v2/")
		if listErr != nil {
			return false, fmt.Errorf("failed to verify empty v2 prefix during recovery: %w", listErr)
		}
		if len(v2Objs) > 0 {
			return false, fmt.Errorf("backup: refusing fresh start or legacy downgrade because %d v2 objects exist while manifest.bobb is missing", len(v2Objs))
		}
		if journal != nil && !strings.HasPrefix(journal.GenerationID, legacyRestoreGenPrefix) {
			return false, fmt.Errorf("backup: restore journal references missing v2 generation %s", journal.GenerationID)
		}
		// Strict mode takes precedence over fresh start and legacy downgrade when manifest.bobb is missing.
		if cfg.BackupRequireExisting {
			return false, fmt.Errorf("backup: BACKUP_REQUIRE_EXISTING is enabled and manifest.bobb was not found")
		}
		if cfg.BackupAllowLegacyV1 {
			return recoverLegacyV1(ctx, cfg, obj, prefix, journal)
		}
		if journal != nil {
			return false, fmt.Errorf("backup: restore journal exists but manifest.bobb is missing")
		}
		slog.Info("no existing backup manifest found in object storage; starting fresh")
		return false, nil
	}

	if err := ensureDataDir(cfg.DataDir); err != nil {
		return false, fmt.Errorf("failed to prepare data directory: %w", err)
	}
	stagingDir := filepath.Join(cfg.DataDir, restoreStagingDirName)
	if journal == nil {
		if linfo, lerr := os.Lstat(stagingDir); lerr == nil && linfo.Mode()&os.ModeSymlink != 0 {
			return false, fmt.Errorf("backup: staging path %s must not be a symlink", stagingDir)
		}
		if err := os.RemoveAll(stagingDir); err != nil {
			return false, fmt.Errorf("failed to clean stale staging directory: %w", err)
		}
	}
	if err := ensurePrivateDir(stagingDir); err != nil {
		return false, fmt.Errorf("failed to prepare restore staging directory: %w", err)
	}

	var targetGen GenerationV2
	var expectedResume map[string]RestoreJournalFile
	if journal != nil {
		if strings.HasPrefix(journal.GenerationID, legacyRestoreGenPrefix) {
			return false, fmt.Errorf("backup: restore journal references legacy-v1 while manifest.bobb exists")
		}
		foundGen := false
		for _, g := range fetched.Manifest.Generations {
			if g.GenerationID == journal.GenerationID {
				targetGen = g
				foundGen = true
				break
			}
		}
		if !foundGen {
			return false, fmt.Errorf("backup: restore journal generation %s not found in manifest.bobb", journal.GenerationID)
		}
		expectedResume, err = validateResumeDirectories(cfg.DataDir, stagingDir, journal)
		if err != nil {
			return false, err
		}
		if len(expectedResume) != len(targetGen.Databases) {
			return false, fmt.Errorf("backup: restore journal file count mismatch for generation %s", targetGen.GenerationID)
		}
		for _, db := range targetGen.Databases {
			if _, ok := expectedResume[db.Name]; !ok {
				return false, fmt.Errorf("backup: restore journal missing database %s for generation %s", db.Name, targetGen.GenerationID)
			}
		}
	} else {
		targetGen = fetched.Manifest.Generations[0]
	}

	dbNames := make([]string, 0, len(targetGen.Databases))
	journalFiles := make([]RestoreJournalFile, 0, len(targetGen.Databases))
	for _, db := range targetGen.Databases {
		dbNames = append(dbNames, db.Name)
		destPath := filepath.Join(cfg.DataDir, db.Name)
		stagedPath := filepath.Join(stagingDir, db.Name)

		dInfo, dErr := os.Lstat(destPath)
		destExists := dErr == nil
		if dErr != nil && !os.IsNotExist(dErr) {
			return false, fmt.Errorf("failed to stat destination %s: %w", db.Name, dErr)
		}
		sInfo, sErr := os.Lstat(stagedPath)
		stagedExists := sErr == nil
		if sErr != nil && !os.IsNotExist(sErr) {
			return false, fmt.Errorf("failed to stat staged %s: %w", db.Name, sErr)
		}

		if journal == nil {
			if destExists {
				return false, fmt.Errorf("backup: destination database %s already exists", db.Name)
			}
			plainSize, plainSHA, err := downloadAndStageV2Artifact(ctx, obj, prefix, keyring, targetGen, db, stagedPath)
			if err != nil {
				return false, err
			}
			if err := verifySQLiteDB(ctx, stagedPath, false); err != nil {
				_ = os.Remove(stagedPath)
				return false, err
			}
			journalFiles = append(journalFiles, RestoreJournalFile{
				Name:          db.Name,
				PlaintextSize: plainSize,
				PlainSHA256:   plainSHA,
			})
			continue
		}

		// Resume verification against exact journaled plaintext size & SHA-256
		jf := expectedResume[db.Name]
		if destExists && stagedExists {
			if dInfo.Mode()&os.ModeSymlink != 0 || !dInfo.Mode().IsRegular() ||
				sInfo.Mode()&os.ModeSymlink != 0 || !sInfo.Mode().IsRegular() ||
				!os.SameFile(dInfo, sInfo) {
				return false, fmt.Errorf("backup: ambiguous dual presence of %s in dataDir and staging during resume", db.Name)
			}
			// Crash occurred between os.Link(staged, dest) and os.Remove(staged): verify inode then unlink staged copy.
			gotSize, gotSHA, err := fileSizeAndSHA256(ctx, destPath)
			if err != nil {
				return false, err
			}
			if gotSize != jf.PlaintextSize || gotSHA != jf.PlainSHA256 {
				return false, fmt.Errorf("backup: promoted database %s digest/size mismatch against restore journal", db.Name)
			}
			if err := verifySQLiteDB(ctx, destPath, false); err != nil {
				return false, err
			}
			if err := os.Remove(stagedPath); err != nil && !os.IsNotExist(err) {
				return false, fmt.Errorf("failed to remove linked staged file %s: %w", db.Name, err)
			}
			if err := syncDir(stagingDir); err != nil {
				return false, err
			}
			continue
		}
		if destExists {
			gotSize, gotSHA, err := fileSizeAndSHA256(ctx, destPath)
			if err != nil {
				return false, err
			}
			if gotSize != jf.PlaintextSize || gotSHA != jf.PlainSHA256 {
				return false, fmt.Errorf("backup: promoted database %s digest/size mismatch against restore journal", db.Name)
			}
			if err := verifySQLiteDB(ctx, destPath, false); err != nil {
				return false, err
			}
			continue
		}
		if stagedExists {
			gotSize, gotSHA, err := fileSizeAndSHA256(ctx, stagedPath)
			if err != nil {
				return false, err
			}
			if gotSize != jf.PlaintextSize || gotSHA != jf.PlainSHA256 {
				return false, fmt.Errorf("backup: staged database %s digest/size mismatch against restore journal", db.Name)
			}
			if err := verifySQLiteDB(ctx, stagedPath, false); err != nil {
				return false, err
			}
			continue
		}
		// Neither dest nor staged exists: re-download from S3 and verify exact match with journal
		plainSize, plainSHA, err := downloadAndStageV2Artifact(ctx, obj, prefix, keyring, targetGen, db, stagedPath)
		if err != nil {
			return false, err
		}
		if plainSize != jf.PlaintextSize || plainSHA != jf.PlainSHA256 {
			_ = os.Remove(stagedPath)
			return false, fmt.Errorf("backup: re-downloaded %s does not match restore journal digest/size", db.Name)
		}
		if err := verifySQLiteDB(ctx, stagedPath, false); err != nil {
			_ = os.Remove(stagedPath)
			return false, err
		}
	}

	sort.Strings(dbNames)
	if err := syncDir(stagingDir); err != nil {
		return false, err
	}
	if journal == nil {
		sort.Slice(journalFiles, func(i, j int) bool { return journalFiles[i].Name < journalFiles[j].Name })
		if err := saveRestoreJournal(cfg.DataDir, &RestoreJournal{
			Version:      1,
			GenerationID: targetGen.GenerationID,
			Files:        journalFiles,
		}); err != nil {
			return false, fmt.Errorf("failed to write restore journal: %w", err)
		}
	}

	if err := promoteStagedFiles(cfg.DataDir, stagingDir, dbNames); err != nil {
		return false, err
	}
	if err := clearRestoreJournal(cfg.DataDir); err != nil {
		return false, fmt.Errorf("failed to clear restore journal: %w", err)
	}
	if err := os.RemoveAll(stagingDir); err != nil {
		return false, fmt.Errorf("failed to clean restore staging directory: %w", err)
	}
	if err := syncDir(cfg.DataDir); err != nil {
		return false, err
	}

	slog.Info("recovered databases from object storage", "generation", targetGen.GenerationID, "count", len(dbNames), "dataDir", cfg.DataDir)
	return true, nil
}

func recoverLegacyV1(ctx context.Context, cfg *config.Config, obj *objectstore.Client, prefix string, journal *RestoreJournal) (bool, error) {
	manifest, manifestSHA, found, err := fetchLegacyManifestStrict(ctx, obj, prefix)
	if err != nil {
		return false, err
	}
	if !found || len(manifest.Databases) == 0 {
		if journal != nil {
			return false, fmt.Errorf("backup: restore journal references legacy-v1 but manifest.json is missing or empty")
		}
		slog.Info("no existing backup manifest found in object storage; starting fresh")
		return false, nil
	}
	if strings.TrimSpace(cfg.Secret) == "" {
		return false, fmt.Errorf("SECRET (or AUTH_SECRET) is required for legacy v1 backup recovery")
	}

	dbNames := make([]string, 0, len(manifest.Databases))
	for dbName, entry := range manifest.Databases {
		if err := validateLegacyEntry(prefix, dbName, entry); err != nil {
			return false, err
		}
		dbNames = append(dbNames, dbName)
	}
	sort.Strings(dbNames)

	expectedLegacyGenID := legacyRestoreGenPrefix + manifestSHA
	if err := ensureDataDir(cfg.DataDir); err != nil {
		return false, fmt.Errorf("failed to prepare data directory: %w", err)
	}
	stagingDir := filepath.Join(cfg.DataDir, restoreStagingDirName)
	if journal == nil {
		if linfo, lerr := os.Lstat(stagingDir); lerr == nil && linfo.Mode()&os.ModeSymlink != 0 {
			return false, fmt.Errorf("backup: staging path %s must not be a symlink", stagingDir)
		}
		if err := os.RemoveAll(stagingDir); err != nil {
			return false, fmt.Errorf("failed to clean stale staging directory: %w", err)
		}
	}
	if err := ensurePrivateDir(stagingDir); err != nil {
		return false, fmt.Errorf("failed to prepare restore staging directory: %w", err)
	}

	var expectedResume map[string]RestoreJournalFile
	if journal != nil {
		if journal.GenerationID != expectedLegacyGenID {
			return false, fmt.Errorf("backup: legacy manifest changed since restore journal was written")
		}
		expectedResume, err = validateResumeDirectories(cfg.DataDir, stagingDir, journal)
		if err != nil {
			return false, err
		}
		if len(expectedResume) != len(dbNames) {
			return false, fmt.Errorf("backup: legacy restore journal file count mismatch")
		}
		for _, dbName := range dbNames {
			if _, ok := expectedResume[dbName]; !ok {
				return false, fmt.Errorf("backup: legacy restore journal missing %s", dbName)
			}
		}
	}

	journalFiles := make([]RestoreJournalFile, 0, len(dbNames))
	for _, dbName := range dbNames {
		entry := manifest.Databases[dbName]
		destPath := filepath.Join(cfg.DataDir, dbName)
		stagedPath := filepath.Join(stagingDir, dbName)

		dInfo, dErr := os.Lstat(destPath)
		destExists := dErr == nil
		if dErr != nil && !os.IsNotExist(dErr) {
			return false, fmt.Errorf("failed to stat destination %s: %w", dbName, dErr)
		}
		sInfo, sErr := os.Lstat(stagedPath)
		stagedExists := sErr == nil
		if sErr != nil && !os.IsNotExist(sErr) {
			return false, fmt.Errorf("failed to stat staged %s: %w", dbName, sErr)
		}

		if journal == nil {
			if destExists {
				return false, fmt.Errorf("backup: destination database %s already exists", dbName)
			}
			rc, err := obj.Get(ctx, entry.Key)
			if err != nil {
				return false, fmt.Errorf("failed to download legacy backup for %s: %w", dbName, err)
			}
			decErr := DecodeSnapshotV1(ctx, rc, cfg.Secret, cfg.BackupAllowLegacyCI, stagedPath)
			_ = rc.Close()
			if decErr != nil {
				return false, fmt.Errorf("failed to decode/restore legacy database %s: %w", dbName, decErr)
			}
			if err := verifySQLiteDB(ctx, stagedPath, false); err != nil {
				_ = os.Remove(stagedPath)
				return false, err
			}
			pSize, pSHA, err := fileSizeAndSHA256(ctx, stagedPath)
			if err != nil {
				_ = os.Remove(stagedPath)
				return false, err
			}
			journalFiles = append(journalFiles, RestoreJournalFile{
				Name:          dbName,
				PlaintextSize: pSize,
				PlainSHA256:   pSHA,
			})
			continue
		}

		jf := expectedResume[dbName]
		if destExists && stagedExists {
			if dInfo.Mode()&os.ModeSymlink != 0 || !dInfo.Mode().IsRegular() ||
				sInfo.Mode()&os.ModeSymlink != 0 || !sInfo.Mode().IsRegular() ||
				!os.SameFile(dInfo, sInfo) {
				return false, fmt.Errorf("backup: ambiguous dual presence of %s during legacy resume", dbName)
			}
			gotSize, gotSHA, err := fileSizeAndSHA256(ctx, destPath)
			if err != nil {
				return false, err
			}
			if gotSize != jf.PlaintextSize || gotSHA != jf.PlainSHA256 {
				return false, fmt.Errorf("backup: promoted legacy database %s digest/size mismatch", dbName)
			}
			if err := verifySQLiteDB(ctx, destPath, false); err != nil {
				return false, err
			}
			if err := os.Remove(stagedPath); err != nil && !os.IsNotExist(err) {
				return false, fmt.Errorf("failed to remove linked staged legacy file %s: %w", dbName, err)
			}
			if err := syncDir(stagingDir); err != nil {
				return false, err
			}
			continue
		}
		if destExists {
			gotSize, gotSHA, err := fileSizeAndSHA256(ctx, destPath)
			if err != nil {
				return false, err
			}
			if gotSize != jf.PlaintextSize || gotSHA != jf.PlainSHA256 {
				return false, fmt.Errorf("backup: promoted legacy database %s digest/size mismatch", dbName)
			}
			if err := verifySQLiteDB(ctx, destPath, false); err != nil {
				return false, err
			}
			continue
		}
		if stagedExists {
			gotSize, gotSHA, err := fileSizeAndSHA256(ctx, stagedPath)
			if err != nil {
				return false, err
			}
			if gotSize != jf.PlaintextSize || gotSHA != jf.PlainSHA256 {
				return false, fmt.Errorf("backup: staged legacy database %s digest/size mismatch", dbName)
			}
			if err := verifySQLiteDB(ctx, stagedPath, false); err != nil {
				return false, err
			}
			continue
		}
		rc, err := obj.Get(ctx, entry.Key)
		if err != nil {
			return false, fmt.Errorf("failed to download legacy backup for %s: %w", dbName, err)
		}
		decErr := DecodeSnapshotV1(ctx, rc, cfg.Secret, cfg.BackupAllowLegacyCI, stagedPath)
		_ = rc.Close()
		if decErr != nil {
			return false, fmt.Errorf("failed to decode/restore legacy database %s: %w", dbName, decErr)
		}
		pSize, pSHA, err := fileSizeAndSHA256(ctx, stagedPath)
		if err != nil {
			_ = os.Remove(stagedPath)
			return false, err
		}
		if pSize != jf.PlaintextSize || pSHA != jf.PlainSHA256 {
			_ = os.Remove(stagedPath)
			return false, fmt.Errorf("backup: re-downloaded legacy %s does not match restore journal", dbName)
		}
		if err := verifySQLiteDB(ctx, stagedPath, false); err != nil {
			_ = os.Remove(stagedPath)
			return false, err
		}
	}

	if err := syncDir(stagingDir); err != nil {
		return false, err
	}
	if journal == nil {
		if err := saveRestoreJournal(cfg.DataDir, &RestoreJournal{
			Version:      1,
			GenerationID: expectedLegacyGenID,
			Files:        journalFiles,
		}); err != nil {
			return false, fmt.Errorf("failed to write legacy restore journal: %w", err)
		}
	}

	if err := promoteStagedFiles(cfg.DataDir, stagingDir, dbNames); err != nil {
		return false, err
	}
	if err := clearRestoreJournal(cfg.DataDir); err != nil {
		return false, fmt.Errorf("failed to clear restore journal: %w", err)
	}
	if err := os.RemoveAll(stagingDir); err != nil {
		return false, fmt.Errorf("failed to clean restore staging directory: %w", err)
	}
	if err := syncDir(cfg.DataDir); err != nil {
		return false, err
	}

	slog.Info("recovered legacy v1 databases from object storage", "count", len(dbNames), "dataDir", cfg.DataDir)
	return true, nil
}

func copyVerifiedFileAtomically(ctx context.Context, srcPath, destPath string) (created bool, err error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	src, err := os.Open(srcPath)
	if err != nil {
		return false, err
	}
	defer func() { _ = src.Close() }()

	destDir := filepath.Dir(destPath)
	tmp, err := os.CreateTemp(destDir, ".verify-promote-*.tmp")
	if err != nil {
		return false, err
	}
	tmpName := tmp.Name()
	defer func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}()

	if _, err := io.Copy(tmp, &contextReader{ctx: ctx, r: src}); err != nil {
		return false, err
	}
	if err := tmp.Sync(); err != nil {
		return false, err
	}
	if err := tmp.Close(); err != nil {
		return false, err
	}
	if err := os.Link(tmpName, destPath); err != nil {
		return false, err
	}
	return true, os.Remove(tmpName)
}

// VerifyBackup downloads and verifies the active v2 backup generation (manifest.bobb, SHA-256,
// sizes, AEAD/AAD, and full PRAGMA integrity_check). If restoreDir is non-empty, the entire generation
// is staged and verified in a private temporary directory before promoting into restoreDir (which must
// be missing or empty); on any failure, any partial files are rolled back so restoreDir stays untouched.
func VerifyBackup(ctx context.Context, cfg *config.Config, obj *objectstore.Client, restoreDir string) (*ManifestV2, error) {
	if obj == nil || cfg == nil {
		return nil, fmt.Errorf("object storage and config are required")
	}
	prefix := cfg.S3BackupPrefix
	if prefix == "" {
		prefix = "bob_agent/"
	}

	keyring := cfg.BackupKeyring
	if keyring == nil {
		var err error
		keyring, err = cfg.LoadBackupKeyring()
		if err != nil {
			return nil, fmt.Errorf("failed to load backup keyring: %w", err)
		}
	}
	if keyring == nil {
		return nil, fmt.Errorf("BACKUP_ENCRYPTION_KEY (or BACKUP_DECRYPTION_KEYS) is required to verify backups")
	}

	fetched, err := FetchManifestV2(ctx, obj, prefix, keyring)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch manifest.bobb: %w", err)
	}
	if !fetched.Found || fetched.Manifest == nil {
		return nil, fmt.Errorf("backup: manifest.bobb not found under prefix %q", prefix)
	}

	targetDir := strings.TrimSpace(restoreDir)
	createdTargetDir := false
	if targetDir != "" {
		linfo, err := os.Lstat(targetDir)
		if err == nil {
			if linfo.Mode()&os.ModeSymlink != 0 || !linfo.IsDir() {
				return nil, fmt.Errorf("backup: restore target %s must be a real directory", targetDir)
			}
			entries, readErr := os.ReadDir(targetDir)
			if readErr != nil {
				return nil, fmt.Errorf("failed to inspect restore target %s: %w", targetDir, readErr)
			}
			if len(entries) > 0 {
				return nil, fmt.Errorf("backup: restore target directory %s must be empty", targetDir)
			}
		} else if os.IsNotExist(err) {
			createdTargetDir = true
		} else {
			return nil, fmt.Errorf("failed to stat restore target %s: %w", targetDir, err)
		}
	}

	stageDir, err := os.MkdirTemp("", "bob-verify-backup-*")
	if err != nil {
		return nil, fmt.Errorf("failed to create temporary verification directory: %w", err)
	}
	_ = os.Chmod(stageDir, 0700)
	defer func() { _ = os.RemoveAll(stageDir) }()

	gen := fetched.Manifest.Generations[0]
	for _, db := range gen.Databases {
		stagedPath := filepath.Join(stageDir, db.Name)
		if _, _, err := downloadAndStageV2Artifact(ctx, obj, prefix, keyring, gen, db, stagedPath); err != nil {
			return nil, err
		}
		if err := verifySQLiteDB(ctx, stagedPath, true); err != nil {
			return nil, err
		}
	}

	if targetDir != "" {
		if err := ensurePrivateDir(targetDir); err != nil {
			return nil, fmt.Errorf("failed to prepare restore target %s: %w", targetDir, err)
		}
		promoted := make([]string, 0, len(gen.Databases))
		rollback := func() error {
			var rbErrs []error
			for _, p := range promoted {
				if rmErr := os.Remove(p); rmErr != nil && !os.IsNotExist(rmErr) {
					rbErrs = append(rbErrs, rmErr)
				}
			}
			if createdTargetDir {
				if rmErr := os.Remove(targetDir); rmErr != nil && !os.IsNotExist(rmErr) {
					rbErrs = append(rbErrs, rmErr)
				}
			} else {
				if syncErr := syncDir(targetDir); syncErr != nil {
					rbErrs = append(rbErrs, syncErr)
				}
			}
			return errors.Join(rbErrs...)
		}
		for _, db := range gen.Databases {
			destPath := filepath.Join(targetDir, db.Name)
			created, copyErr := copyVerifiedFileFn(ctx, filepath.Join(stageDir, db.Name), destPath)
			if created {
				promoted = append(promoted, destPath)
			}
			if copyErr != nil {
				return nil, errors.Join(fmt.Errorf("failed to write verified database %s: %w", db.Name, copyErr), rollback())
			}
		}
		if err := syncDir(targetDir); err != nil {
			return nil, errors.Join(err, rollback())
		}
	}

	return fetched.Manifest, nil
}
