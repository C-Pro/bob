package backup

import (
	"bytes"
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"bob/internal/objectstore"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func createPopulatedSQLite(t *testing.T, path, note string) {
	t.Helper()
	db, err := sql.Open("sqlite", path)
	require.NoError(t, err)
	_, err = db.Exec("CREATE TABLE records (id INTEGER PRIMARY KEY, note TEXT); INSERT INTO records (note) VALUES (?);", note)
	require.NoError(t, err)
	require.NoError(t, db.Close())
}

func TestRecoverDBsIfMissingV2AndGuards(t *testing.T) {
	now := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
	s3 := newMockS3Server(func() time.Time { return now })
	defer s3.close()
	client := s3.client(t)

	// Populate source DBs and run a real v2 backup
	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0755))
	createPopulatedSQLite(t, filepath.Join(srcDir, "bob.db"), "bob-v2")
	createPopulatedSQLite(t, filepath.Join(srcDir, "townhall.db"), "th-v2")
	createPopulatedSQLite(t, filepath.Join(srcDir, "dm_alice.db"), "dm-v2")

	srcCfg := newTestConfig(srcDir, 3)
	s := NewScheduler(srcCfg, client, nil)
	s.now = func() time.Time { return now }
	require.NoError(t, s.DoBackup(context.Background()))

	// 1. Fresh install recovery with an unrelated local .db file still restores recognized DBs
	destDir := filepath.Join(t.TempDir(), "dest")
	require.NoError(t, os.MkdirAll(destDir, 0755))
	require.NoError(t, os.WriteFile(filepath.Join(destDir, "unrelated.db"), []byte("unrelated"), 0600))

	destCfg := newTestConfig(destDir, 3)
	recovered, err := RecoverDBsIfMissing(context.Background(), destCfg, client, false)
	require.NoError(t, err)
	assert.True(t, recovered)

	for name, wantNote := range map[string]string{
		"bob.db":      "bob-v2",
		"townhall.db": "th-v2",
		"dm_alice.db": "dm-v2",
	} {
		p := filepath.Join(destDir, name)
		assert.FileExists(t, p)
		rdb, err := sql.Open("sqlite", p)
		require.NoError(t, err)
		var note string
		require.NoError(t, rdb.QueryRow("SELECT note FROM records WHERE id = 1").Scan(&note))
		assert.Equal(t, wantNote, note)
		_ = rdb.Close()
	}
	assert.NoFileExists(t, filepath.Join(destDir, restoreJournalFileName))
	_, err = os.Stat(filepath.Join(destDir, restoreStagingDirName))
	assert.True(t, os.IsNotExist(err))

	// 2. Second recovery attempt skips when local DBs exist
	recovered2, err := RecoverDBsIfMissing(context.Background(), destCfg, client, false)
	require.NoError(t, err)
	assert.False(t, recovered2)

	// 3. Recognized -wal file without bob.db preserves local state and skips restore
	walDir := filepath.Join(t.TempDir(), "wal")
	require.NoError(t, os.MkdirAll(walDir, 0755))
	require.NoError(t, os.WriteFile(filepath.Join(walDir, "dm_alice.db-wal"), []byte("wal"), 0600))
	walCfg := newTestConfig(walDir, 3)
	recoveredWal, err := RecoverDBsIfMissing(context.Background(), walCfg, client, false)
	require.NoError(t, err)
	assert.False(t, recoveredWal)
	assert.NoFileExists(t, filepath.Join(walDir, "bob.db"))

	// 4. --init-db skips recovery
	emptyDir := filepath.Join(t.TempDir(), "empty")
	initCfg := newTestConfig(emptyDir, 3)
	recoveredInit, err := RecoverDBsIfMissing(context.Background(), initCfg, client, true)
	require.NoError(t, err)
	assert.False(t, recoveredInit)
	assert.NoFileExists(t, filepath.Join(emptyDir, "bob.db"))
}

func TestRecoverDBsCrashResumeViaJournal(t *testing.T) {
	now := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
	s3 := newMockS3Server(func() time.Time { return now })
	defer s3.close()
	client := s3.client(t)

	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0755))
	createPopulatedSQLite(t, filepath.Join(srcDir, "bob.db"), "bob-crash")
	createPopulatedSQLite(t, filepath.Join(srcDir, "townhall.db"), "th-crash")

	srcCfg := newTestConfig(srcDir, 3)
	s := NewScheduler(srcCfg, client, nil)
	s.now = func() time.Time { return now }
	require.NoError(t, s.DoBackup(context.Background()))

	fetched, err := FetchManifestV2(context.Background(), client, "bob_agent/", srcCfg.BackupKeyring)
	require.NoError(t, err)
	genID := fetched.Manifest.CurrentGeneration

	bobBytes, err := os.ReadFile(filepath.Join(srcDir, "bob.db"))
	require.NoError(t, err)
	bobSum := sha256.Sum256(bobBytes)
	thBytes, err := os.ReadFile(filepath.Join(srcDir, "townhall.db"))
	require.NoError(t, err)
	thSum := sha256.Sum256(thBytes)

	validJournal := func() *RestoreJournal {
		return &RestoreJournal{
			Version:      1,
			GenerationID: genID,
			Files: []RestoreJournalFile{
				{Name: "bob.db", PlaintextSize: int64(len(bobBytes)), PlainSHA256: hex.EncodeToString(bobSum[:])},
				{Name: "townhall.db", PlaintextSize: int64(len(thBytes)), PlainSHA256: hex.EncodeToString(thSum[:])},
			},
		}
	}

	// 1. Happy-path interrupted promotion resume
	destDir := filepath.Join(t.TempDir(), "dest")
	stagingDir := filepath.Join(destDir, restoreStagingDirName)
	require.NoError(t, os.MkdirAll(stagingDir, 0700))
	require.NoError(t, os.WriteFile(filepath.Join(destDir, "bob.db"), bobBytes, 0600))
	require.NoError(t, os.WriteFile(filepath.Join(stagingDir, "townhall.db"), thBytes, 0600))
	require.NoError(t, saveRestoreJournal(destDir, validJournal()))

	destCfg := newTestConfig(destDir, 3)
	recovered, err := RecoverDBsIfMissing(context.Background(), destCfg, client, false)
	require.NoError(t, err)
	assert.True(t, recovered)
	assert.FileExists(t, filepath.Join(destDir, "bob.db"))
	assert.FileExists(t, filepath.Join(destDir, "townhall.db"))
	assert.NoFileExists(t, filepath.Join(destDir, restoreJournalFileName))

	// 2. Hardening rejections during journal resume
	otherDB := filepath.Join(t.TempDir(), "other.db")
	createPopulatedSQLite(t, otherDB, "wrong-valid-sqlite")
	otherBytes, err := os.ReadFile(otherDB)
	require.NoError(t, err)

	t.Run("RejectWrongValidSQLiteInDest", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "d")
		sd := filepath.Join(d, restoreStagingDirName)
		require.NoError(t, os.MkdirAll(sd, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(d, "bob.db"), otherBytes, 0600))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "townhall.db"), thBytes, 0600))
		require.NoError(t, saveRestoreJournal(d, validJournal()))

		_, err := RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, false)
		assert.ErrorContains(t, err, "digest/size mismatch")
	})

	t.Run("RejectWrongValidSQLiteInStaging", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "d")
		sd := filepath.Join(d, restoreStagingDirName)
		require.NoError(t, os.MkdirAll(sd, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(d, "bob.db"), bobBytes, 0600))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "townhall.db"), otherBytes, 0600))
		require.NoError(t, saveRestoreJournal(d, validJournal()))

		_, err := RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, false)
		assert.ErrorContains(t, err, "digest/size mismatch")
	})

	t.Run("RejectDualPresence", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "d")
		sd := filepath.Join(d, restoreStagingDirName)
		require.NoError(t, os.MkdirAll(sd, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(d, "bob.db"), bobBytes, 0600))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "bob.db"), bobBytes, 0600))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "townhall.db"), thBytes, 0600))
		require.NoError(t, saveRestoreJournal(d, validJournal()))

		_, err := RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, false)
		assert.ErrorContains(t, err, "ambiguous dual presence")
	})

	t.Run("RejectStagedSymlink", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "d")
		sd := filepath.Join(d, restoreStagingDirName)
		require.NoError(t, os.MkdirAll(sd, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(d, "bob.db"), bobBytes, 0600))
		require.NoError(t, os.Symlink(otherDB, filepath.Join(sd, "townhall.db")))
		require.NoError(t, saveRestoreJournal(d, validJournal()))

		_, err := RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, false)
		assert.ErrorContains(t, err, "regular non-symlink")
	})

	t.Run("ResumeAfterCrashBetweenLinkAndUnlinkSucceeds", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "d")
		sd := filepath.Join(d, restoreStagingDirName)
		require.NoError(t, os.MkdirAll(sd, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "bob.db"), bobBytes, 0600))
		require.NoError(t, os.Link(filepath.Join(sd, "bob.db"), filepath.Join(d, "bob.db")))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "townhall.db"), thBytes, 0600))
		// Also include a leftover restore-*.tmp file from an interrupted decoder write
		require.NoError(t, os.WriteFile(filepath.Join(sd, "restore-12345.tmp"), []byte("partial"), 0600))
		require.NoError(t, saveRestoreJournal(d, validJournal()))

		resumed, err := RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, false)
		require.NoError(t, err)
		assert.True(t, resumed)
		assert.FileExists(t, filepath.Join(d, "bob.db"))
		assert.FileExists(t, filepath.Join(d, "townhall.db"))
		assert.NoFileExists(t, filepath.Join(d, restoreJournalFileName))
	})

	t.Run("RejectUnexpectedSidecarAndInitDBBypassAndNoS3", func(t *testing.T) {
		d := filepath.Join(t.TempDir(), "d")
		sd := filepath.Join(d, restoreStagingDirName)
		require.NoError(t, os.MkdirAll(sd, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(d, "bob.db"), bobBytes, 0600))
		require.NoError(t, os.WriteFile(filepath.Join(d, "bob.db-wal"), []byte("wal"), 0600))
		require.NoError(t, os.WriteFile(filepath.Join(sd, "townhall.db"), thBytes, 0600))
		require.NoError(t, saveRestoreJournal(d, validJournal()))

		_, err := RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, false)
		assert.ErrorContains(t, err, "unexpected SQLite sidecar")

		// --init-db and nil S3 client also refuse pending journal
		_, err = RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), client, true)
		assert.ErrorContains(t, err, "incomplete restore journal")
		_, err = RecoverDBsIfMissing(context.Background(), newTestConfig(d, 3), nil, false)
		assert.ErrorContains(t, err, "incomplete restore journal")
		assert.ErrorContains(t, CheckNoPendingRestoreJournal(d), "incomplete restore journal")
	})
}

func TestRecoverAndVerifyRelativeDataDir(t *testing.T) {
	now := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
	s3 := newMockS3Server(func() time.Time { return now })
	defer s3.close()
	client := s3.client(t)

	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0755))
	createPopulatedSQLite(t, filepath.Join(srcDir, "bob.db"), "rel-ok")
	s := NewScheduler(newTestConfig(srcDir, 2), client, nil)
	s.now = func() time.Time { return now }
	require.NoError(t, s.DoBackup(context.Background()))

	workDir := t.TempDir()
	origWD, err := os.Getwd()
	require.NoError(t, err)
	require.NoError(t, os.Chdir(workDir))
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	relCfg := newTestConfig("./data", 2)
	recovered, err := RecoverDBsIfMissing(context.Background(), relCfg, client, false)
	require.NoError(t, err)
	assert.True(t, recovered)
	assert.FileExists(t, filepath.Join(workDir, "data", "bob.db"))

	_, err = VerifyBackup(context.Background(), relCfg, client, "./verified-rel")
	require.NoError(t, err)
	assert.FileExists(t, filepath.Join(workDir, "verified-rel", "bob.db"))
}

func TestHasExistingDatabasesValidation(t *testing.T) {
	t.Run("RejectSymlinkAndInvalidSQLiteAndSymlinkSidecar", func(t *testing.T) {
		d1 := t.TempDir()
		realFile := filepath.Join(d1, "real.db")
		createPopulatedSQLite(t, realFile, "x")
		require.NoError(t, os.Symlink(realFile, filepath.Join(d1, "bob.db")))
		_, err := HasExistingDatabases(d1)
		assert.ErrorContains(t, err, "symlink")

		d2 := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(d2, "bob.db"), []byte("not-sqlite"), 0600))
		_, err = HasExistingDatabases(d2)
		assert.ErrorContains(t, err, "valid SQLite header")

		d3 := t.TempDir()
		require.NoError(t, os.WriteFile(realFile+"2", []byte("wal"), 0600))
		require.NoError(t, os.Symlink(realFile+"2", filepath.Join(d3, "bob.db-wal")))
		_, err = HasExistingDatabases(d3)
		assert.ErrorContains(t, err, "symlink")
	})
}

func TestRecoverDBsFailureModesAndDowngradeBlocks(t *testing.T) {
	t.Run("NoSuchBucketAndRequireExisting", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`<Error><Code>NoSuchBucket</Code></Error>`))
		}))
		defer srv.Close()

		client, err := objectstore.New(objectstore.Config{
			Endpoint: srv.URL, Region: "us-east-1", Bucket: "testbucket",
			AccessKey: "AK", SecretKey: "SK", PathStyle: true,
		})
		require.NoError(t, err)

		cfg := newTestConfig(t.TempDir(), 3)
		_, err = RecoverDBsIfMissing(context.Background(), cfg, client, false)
		assert.ErrorIs(t, err, objectstore.ErrNoSuchBucket)

		// Empty bucket with BACKUP_REQUIRE_EXISTING=true fails closed even if BACKUP_ALLOW_LEGACY_V1=true
		s3 := newMockS3Server(time.Now)
		defer s3.close()
		cfg.BackupRequireExisting = true
		cfg.BackupAllowLegacyV1 = true
		cfg.Secret = "legacy-secret"
		_, err = RecoverDBsIfMissing(context.Background(), cfg, s3.client(t), false)
		assert.ErrorContains(t, err, "BACKUP_REQUIRE_EXISTING")

		// Strict mode also blocks legacy manifest.json fallback when manifest.bobb is missing
		m := NewManifest()
		m.Databases["bob.db"] = DBBackupEntry{Key: "bob_agent/bob.db/1.bk", Size: 10}
		require.NoError(t, PutManifest(context.Background(), s3.client(t), "bob_agent/", m))
		_, err = RecoverDBsIfMissing(context.Background(), cfg, s3.client(t), false)
		assert.ErrorContains(t, err, "BACKUP_REQUIRE_EXISTING")
	})

	t.Run("V2ObjectsPresentBlocksDowngradeEvenWithLegacyEnabled", func(t *testing.T) {
		withFastArgon2(t)
		now := time.Now().UTC()
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		// Put an orphan v2 object and a legacy manifest.json (no manifest.bobb)
		s3.objects[ObjectKeyV2("bob_agent/", uuid.New().String(), uuid.New().String())] = mockS3Object{data: []byte("v2"), etag: `"1"`, mod: now}
		m := NewManifest()
		m.Databases["bob.db"] = DBBackupEntry{Key: "bob_agent/bob.db/1.bk", Size: 10}
		require.NoError(t, PutManifest(context.Background(), client, "bob_agent/", m))

		cfg := newTestConfig(t.TempDir(), 3)
		cfg.BackupAllowLegacyV1 = true
		cfg.Secret = "legacy-secret"

		_, err := RecoverDBsIfMissing(context.Background(), cfg, client, false)
		require.Error(t, err)
		assert.ErrorContains(t, err, "v2 objects exist while manifest.bobb is missing")
	})

	t.Run("CorruptManifestBobbNeverFallsBackToLegacy", func(t *testing.T) {
		now := time.Now().UTC()
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		s3.objects["bob_agent/manifest.bobb"] = mockS3Object{data: []byte("corrupt-manifest-bobb"), etag: `"1"`, mod: now}
		m := NewManifest()
		m.Databases["bob.db"] = DBBackupEntry{Key: "bob_agent/bob.db/1.bk", Size: 10}
		require.NoError(t, PutManifest(context.Background(), client, "bob_agent/", m))

		cfg := newTestConfig(t.TempDir(), 3)
		cfg.BackupAllowLegacyV1 = true
		cfg.Secret = "legacy-secret"

		_, err := RecoverDBsIfMissing(context.Background(), cfg, client, false)
		require.Error(t, err)
		assert.ErrorContains(t, err, "manifest.bobb")
	})

	t.Run("QuickCheckFailureRejectsCorruptSQLiteInsideValidV2", func(t *testing.T) {
		now := time.Now().UTC()
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		// Create a fake file with SQLite magic header followed by corrupt garbage so PRAGMA quick_check fails
		srcDir := t.TempDir()
		badDB := filepath.Join(srcDir, "bob.db")
		badPayload := append([]byte(sqliteMagicHeader), bytes.Repeat([]byte{0xFF}, 4096)...)
		require.NoError(t, os.WriteFile(badDB, badPayload, 0600))

		cfg := newTestConfig(srcDir, 2)
		genID := uuid.New()
		objID := uuid.New()
		var salt [16]byte
		hdr, err := NewHeaderV2(ArtifactSnapshot, cfg.BackupKeyring.Active.ID, salt, genID, objID)
		require.NoError(t, err)
		var buf bytes.Buffer
		art, err := EncodeSnapshotV2(context.Background(), badDB, cfg.BackupKeyring.Active, hdr, "bob.db", &buf)
		require.NoError(t, err)

		s3.objects[ObjectKeyV2("bob_agent/", genID.String(), objID.String())] = mockS3Object{data: buf.Bytes(), etag: `"b1"`, mod: now}
		m := &ManifestV2{
			Version:           ManifestVersion2,
			Revision:          1,
			UpdatedAt:         now,
			CurrentGeneration: genID.String(),
			Generations: []GenerationV2{{
				GenerationID: genID.String(),
				CreatedAt:    now,
				KID:          cfg.BackupKeyring.Active.IDHex(),
				Databases: []DBArtifactV2{{
					Name:           "bob.db",
					ObjectID:       objID.String(),
					PlaintextSize:  art.PlaintextSize,
					CiphertextSize: art.CiphertextSize,
					SHA256:         art.SHA256,
				}},
			}},
		}
		mBytes, err := EncodeManifestV2(cfg.BackupKeyring.Active, m, salt, genID, uuid.New())
		require.NoError(t, err)
		s3.objects["bob_agent/manifest.bobb"] = mockS3Object{data: mBytes, etag: `"m1"`, mod: now}

		destDir := filepath.Join(t.TempDir(), "dest")
		destCfg := newTestConfig(destDir, 2)
		_, err = RecoverDBsIfMissing(context.Background(), destCfg, client, false)
		require.Error(t, err)
		assert.ErrorContains(t, err, "integrity check")
		assert.NoFileExists(t, filepath.Join(destDir, "bob.db"))
	})
}

func TestRecoverDBsLegacyV1MigrationAndTraversalGuards(t *testing.T) {
	withFastArgon2(t)

	t.Run("LegacyV1MigrationSucceedsWhenExplicitlyAllowed", func(t *testing.T) {
		srcDir := t.TempDir()
		srcDB := filepath.Join(srcDir, "bob.db")
		createPopulatedSQLite(t, srcDB, "legacy-persisted")

		var artBuf bytes.Buffer
		require.NoError(t, EncodeSnapshot(srcDB, "legacy-secret", &artBuf))

		now := time.Now().UTC()
		s3 := newMockS3Server(func() time.Time { return now })
		defer s3.close()
		client := s3.client(t)

		key := "bob_agent/bob.db/20260831T100000Z.bk"
		s3.objects[key] = mockS3Object{data: artBuf.Bytes(), etag: `"v1"`, mod: now}
		m := NewManifest()
		m.Databases["bob.db"] = DBBackupEntry{Key: key, Timestamp: now, Size: int64(artBuf.Len())}
		require.NoError(t, PutManifest(context.Background(), client, "bob_agent/", m))

		// Disabled by default -> no recovery
		destDir := filepath.Join(t.TempDir(), "dest")
		cfgNoLegacy := newTestConfig(destDir, 3)
		cfgNoLegacy.Secret = "legacy-secret"
		rec, err := RecoverDBsIfMissing(context.Background(), cfgNoLegacy, client, false)
		require.NoError(t, err)
		assert.False(t, rec)

		// Enabled -> stages, quick_checks, promotes
		cfgLegacy := newTestConfig(destDir, 3)
		cfgLegacy.BackupAllowLegacyV1 = true
		cfgLegacy.Secret = "legacy-secret"
		rec, err = RecoverDBsIfMissing(context.Background(), cfgLegacy, client, false)
		require.NoError(t, err)
		assert.True(t, rec)

		rdb, err := sql.Open("sqlite", filepath.Join(destDir, "bob.db"))
		require.NoError(t, err)
		defer func() { _ = rdb.Close() }()
		var note string
		require.NoError(t, rdb.QueryRow("SELECT note FROM records WHERE id = 1").Scan(&note))
		assert.Equal(t, "legacy-persisted", note)

		// Changed legacy manifest rejects resume against earlier legacy journal
		dResume := filepath.Join(t.TempDir(), "legacy-resume")
		require.NoError(t, os.MkdirAll(filepath.Join(dResume, restoreStagingDirName), 0700))
		require.NoError(t, saveRestoreJournal(dResume, &RestoreJournal{
			Version:      1,
			GenerationID: legacyRestoreGenPrefix + strings.Repeat("a", 64),
			Files:        []RestoreJournalFile{{Name: "bob.db", PlaintextSize: 4096, PlainSHA256: strings.Repeat("b", 64)}},
		}))
		cfgChanged := newTestConfig(dResume, 3)
		cfgChanged.BackupAllowLegacyV1 = true
		cfgChanged.Secret = "legacy-secret"
		_, err = RecoverDBsIfMissing(context.Background(), cfgChanged, client, false)
		assert.ErrorContains(t, err, "legacy manifest changed")
	})

	t.Run("LegacyPathTraversalAndPrefixEscapeBlocked", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			dbName string
			key    string
		}{
			{"PathTraversalDBName", "../evil.db", "bob_agent/../evil.db/1.bk"},
			{"UnrecognizedDBName", "custom.db", "bob_agent/custom.db/1.bk"},
			{"PrefixEscapeKey", "bob.db", "other_prefix/bob.db/1.bk"},
			{"TraversalInsideKey", "bob.db", "bob_agent/bob.db/../../evil.bk"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var gets int32
				m := NewManifest()
				m.Databases[tc.dbName] = DBBackupEntry{Key: tc.key, Size: 10}
				mBytes, _ := json.Marshal(m)

				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					key := strings.TrimPrefix(r.URL.Path, "/testbucket/")
					if (r.URL.Path == "/testbucket" || r.URL.Path == "/testbucket/") && r.Method == "GET" {
						w.Header().Set("Content-Type", "application/xml")
						_, _ = fmt.Fprint(w, `<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>`)
						return
					}
					if key == "bob_agent/manifest.json" {
						w.WriteHeader(http.StatusOK)
						_, _ = w.Write(mBytes)
						return
					}
					if key == "bob_agent/manifest.bobb" {
						w.WriteHeader(http.StatusNotFound)
						_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code></Error>`))
						return
					}
					atomic.AddInt32(&gets, 1)
					w.WriteHeader(http.StatusOK)
				}))
				defer srv.Close()

				client, err := objectstore.New(objectstore.Config{
					Endpoint: srv.URL, Region: "us-east-1", Bucket: "testbucket",
					AccessKey: "AK", SecretKey: "SK", PathStyle: true,
				})
				require.NoError(t, err)

				cfg := newTestConfig(t.TempDir(), 3)
				cfg.BackupAllowLegacyV1 = true
				cfg.Secret = "legacy-secret"
				_, err = RecoverDBsIfMissing(context.Background(), cfg, client, false)
				require.Error(t, err)
				assert.Equal(t, int32(0), atomic.LoadInt32(&gets), "must reject malicious entry before downloading")
			})
		}
	})
}

func TestVerifyBackup(t *testing.T) {
	now := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
	s3 := newMockS3Server(func() time.Time { return now })
	defer s3.close()
	client := s3.client(t)

	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0755))
	createPopulatedSQLite(t, filepath.Join(srcDir, "bob.db"), "verify-ok")

	cfg := newTestConfig(srcDir, 2)
	s := NewScheduler(cfg, client, nil)
	s.now = func() time.Time { return now }
	require.NoError(t, s.DoBackup(context.Background()))

	// 1. Temp-dir verification succeeds
	m, err := VerifyBackup(context.Background(), cfg, client, "")
	require.NoError(t, err)
	assert.Equal(t, uint64(1), m.Revision)

	// 2. Restore to explicit empty directory succeeds
	restoreDir := filepath.Join(t.TempDir(), "verified-out")
	_, err = VerifyBackup(context.Background(), cfg, client, restoreDir)
	require.NoError(t, err)
	assert.FileExists(t, filepath.Join(restoreDir, "bob.db"))

	// 3. Non-empty restoreDir rejected
	_, err = VerifyBackup(context.Background(), cfg, client, restoreDir)
	assert.ErrorContains(t, err, "must be empty")

	// 4. Valid DB #1 + corrupt DB #2 leaves explicit restoreDir empty/untouched
	corruptTargetDir := filepath.Join(t.TempDir(), "atomic-verify-empty")
	require.NoError(t, os.MkdirAll(corruptTargetDir, 0700))

	fetched, err := FetchManifestV2(context.Background(), client, "bob_agent/", cfg.BackupKeyring)
	require.NoError(t, err)
	badGenID := uuid.New()
	badObjID := uuid.New()
	badFile := filepath.Join(t.TempDir(), "townhall.db")
	require.NoError(t, os.WriteFile(badFile, append([]byte(sqliteMagicHeader), bytes.Repeat([]byte{0xFF}, 4096)...), 0600))
	var salt [16]byte
	hdrBad, err := NewHeaderV2(ArtifactSnapshot, cfg.BackupKeyring.Active.ID, salt, badGenID, badObjID)
	require.NoError(t, err)
	var badBuf bytes.Buffer
	badArt, err := EncodeSnapshotV2(context.Background(), badFile, cfg.BackupKeyring.Active, hdrBad, "townhall.db", &badBuf)
	require.NoError(t, err)

	// Re-upload bob.db under badGenID + corrupt townhall.db under badGenID
	bobGood, err := os.ReadFile(filepath.Join(srcDir, "bob.db"))
	require.NoError(t, err)
	goodSrc := filepath.Join(t.TempDir(), "bob.db")
	require.NoError(t, os.WriteFile(goodSrc, bobGood, 0600))
	bobObjID := uuid.New()
	hdrGood, err := NewHeaderV2(ArtifactSnapshot, cfg.BackupKeyring.Active.ID, salt, badGenID, bobObjID)
	require.NoError(t, err)
	var goodBuf bytes.Buffer
	goodArt, err := EncodeSnapshotV2(context.Background(), goodSrc, cfg.BackupKeyring.Active, hdrGood, "bob.db", &goodBuf)
	require.NoError(t, err)

	s3.objects[ObjectKeyV2("bob_agent/", badGenID.String(), bobObjID.String())] = mockS3Object{data: goodBuf.Bytes(), etag: `"g1"`, mod: now}
	s3.objects[ObjectKeyV2("bob_agent/", badGenID.String(), badObjID.String())] = mockS3Object{data: badBuf.Bytes(), etag: `"g2"`, mod: now}
	m2 := &ManifestV2{
		Version:           ManifestVersion2,
		Revision:          fetched.Manifest.Revision + 1,
		UpdatedAt:         now,
		CurrentGeneration: badGenID.String(),
		Generations: []GenerationV2{{
			GenerationID: badGenID.String(),
			CreatedAt:    now,
			KID:          cfg.BackupKeyring.Active.IDHex(),
			Databases: []DBArtifactV2{
				{Name: "bob.db", ObjectID: bobObjID.String(), PlaintextSize: goodArt.PlaintextSize, CiphertextSize: goodArt.CiphertextSize, SHA256: goodArt.SHA256},
				{Name: "townhall.db", ObjectID: badObjID.String(), PlaintextSize: badArt.PlaintextSize, CiphertextSize: badArt.CiphertextSize, SHA256: badArt.SHA256},
			},
		}},
	}
	m2Bytes, err := EncodeManifestV2(cfg.BackupKeyring.Active, m2, salt, badGenID, uuid.New())
	require.NoError(t, err)
	s3.objects["bob_agent/manifest.bobb"] = mockS3Object{data: m2Bytes, etag: `"m2"`, mod: now}

	_, err = VerifyBackup(context.Background(), cfg, client, corruptTargetDir)
	require.Error(t, err)
	entries, readErr := os.ReadDir(corruptTargetDir)
	require.NoError(t, readErr)
	assert.Empty(t, entries, "failed VerifyBackup must leave explicit restoreDir empty")

	// 5. Promotion-time failure on DB #2 rolls back DB #1 cleanly
	multiSrc := filepath.Join(t.TempDir(), "multi")
	require.NoError(t, os.MkdirAll(multiSrc, 0755))
	createPopulatedSQLite(t, filepath.Join(multiSrc, "bob.db"), "b1")
	createPopulatedSQLite(t, filepath.Join(multiSrc, "townhall.db"), "t1")
	multiCfg := newTestConfig(multiSrc, 2)
	sMulti := NewScheduler(multiCfg, client, nil)
	sMulti.now = func() time.Time { return now.Add(2 * time.Hour) }
	require.NoError(t, sMulti.DoBackup(context.Background()))

	rollbackDir := filepath.Join(t.TempDir(), "rollback-empty")
	require.NoError(t, os.MkdirAll(rollbackDir, 0700))

	prevCopyFn := copyVerifiedFileFn
	var copyCalls int32
	copyVerifiedFileFn = func(ctx context.Context, srcPath, destPath string) (bool, error) {
		if atomic.AddInt32(&copyCalls, 1) == 2 {
			return false, fmt.Errorf("simulated disk full on second database")
		}
		return prevCopyFn(ctx, srcPath, destPath)
	}
	t.Cleanup(func() { copyVerifiedFileFn = prevCopyFn })

	_, err = VerifyBackup(context.Background(), multiCfg, client, rollbackDir)
	require.Error(t, err)
	assert.ErrorContains(t, err, "simulated disk full")
	entries2, readErr2 := os.ReadDir(rollbackDir)
	require.NoError(t, readErr2)
	assert.Empty(t, entries2, "promotion failure must roll back earlier files from restoreDir")

	// 6. Post-link cleanup failure still rolls back the linked destination itself
	partialLinkDir := filepath.Join(t.TempDir(), "rollback-partial-link")
	copyVerifiedFileFn = func(ctx context.Context, srcPath, destPath string) (bool, error) {
		created, copyErr := prevCopyFn(ctx, srcPath, destPath)
		require.NoError(t, copyErr)
		return created, fmt.Errorf("simulated post-link unlink failure")
	}
	_, err = VerifyBackup(context.Background(), multiCfg, client, partialLinkDir)
	require.Error(t, err)
	assert.ErrorContains(t, err, "simulated post-link unlink failure")
	_, statErr := os.Stat(partialLinkDir)
	assert.True(t, os.IsNotExist(statErr), "created restoreDir must be removed when post-link error triggers rollback")
}

func TestEnsureDataDirChmodPermissionHandling(t *testing.T) {
	prevChmod := chmodDirFn
	t.Cleanup(func() { chmodDirFn = prevChmod })

	dir := t.TempDir()

	// 1. Existing real dir succeeds when chmod returns wrapped *os.PathError{Err: syscall.EPERM}
	chmodDirFn = func(name string, mode os.FileMode) error {
		return &os.PathError{Op: "chmod", Path: name, Err: syscall.EPERM}
	}
	require.NoError(t, ensureDataDir(dir))

	// 2. ensurePrivateDir still fails strictly on os.ErrPermission
	err := ensurePrivateDir(dir)
	require.Error(t, err)
	assert.True(t, errors.Is(err, os.ErrPermission))

	// 3. Existing real dir still fails on non-permission chmod errors
	chmodDirFn = func(name string, mode os.FileMode) error {
		return errors.New("read-only filesystem")
	}
	err = ensureDataDir(dir)
	require.Error(t, err)
	assert.ErrorContains(t, err, "read-only filesystem")

	// 4. Missing directory creation enforces mode 0700 and propagates chmod EPERM
	chmodDirFn = prevChmod
	missingOK := filepath.Join(t.TempDir(), "new-private")
	require.NoError(t, ensureDataDir(missingOK))
	info, statErr := os.Stat(missingOK)
	require.NoError(t, statErr)
	assert.Equal(t, os.FileMode(0700), info.Mode().Perm())

	missingFail := filepath.Join(t.TempDir(), "new-fail")
	chmodDirFn = func(name string, mode os.FileMode) error {
		return &os.PathError{Op: "chmod", Path: name, Err: syscall.EPERM}
	}
	err = ensureDataDir(missingFail)
	require.Error(t, err)
	assert.True(t, errors.Is(err, os.ErrPermission))

	// 5. Symlink and regular file are still rejected
	chmodDirFn = prevChmod
	symlinkPath := filepath.Join(t.TempDir(), "link")
	require.NoError(t, os.Symlink(dir, symlinkPath))
	assert.ErrorContains(t, ensureDataDir(symlinkPath), "must be a real directory")

	filePath := filepath.Join(t.TempDir(), "regular")
	require.NoError(t, os.WriteFile(filePath, []byte("x"), 0600))
	assert.ErrorContains(t, ensureDataDir(filePath), "must be a real directory")

	// 6. Recovery succeeds when chmod fails with EPERM only on cfg.DataDir while staging stays strict 0700
	now := time.Date(2026, 12, 19, 10, 0, 0, 0, time.UTC)
	s3 := newMockS3Server(func() time.Time { return now })
	defer s3.close()
	client := s3.client(t)

	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0700))
	createPopulatedSQLite(t, filepath.Join(srcDir, "bob.db"), "perm-check")
	srcCfg := newTestConfig(srcDir, 2)
	sched := NewScheduler(srcCfg, client, nil)
	sched.now = func() time.Time { return now }
	require.NoError(t, sched.DoBackup(context.Background()))

	destDir := filepath.Join(t.TempDir(), "mounted-data")
	require.NoError(t, os.MkdirAll(destDir, 0777))
	stagingPath := filepath.Join(destDir, restoreStagingDirName)
	var stagingChmodMode os.FileMode
	chmodDirFn = func(name string, mode os.FileMode) error {
		if filepath.Clean(name) == filepath.Clean(destDir) {
			return &os.PathError{Op: "chmod", Path: name, Err: syscall.EPERM}
		}
		if filepath.Clean(name) == filepath.Clean(stagingPath) {
			stagingChmodMode = mode
		}
		return prevChmod(name, mode)
	}
	destCfg := newTestConfig(destDir, 2)
	recovered, recErr := RecoverDBsIfMissing(context.Background(), destCfg, client, false)
	require.NoError(t, recErr)
	assert.True(t, recovered)
	assert.Equal(t, os.FileMode(0700), stagingChmodMode)
	assert.FileExists(t, filepath.Join(destDir, "bob.db"))
}
