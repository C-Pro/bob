//go:build integration

package backup

import (
	"bytes"
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

var opaqueV2KeyPattern = regexp.MustCompile(`^v2/[0-9a-f-]{36}/[0-9a-f-]{36}\.bk$`)

func newIntegrationKeyB64(fill byte) string {
	raw := make([]byte, config.BackupKeyLen)
	for i := range raw {
		raw[i] = fill
	}
	return base64.StdEncoding.EncodeToString(raw)
}

func newIntegrationClient(t *testing.T) (*objectstore.Client, *config.Config) {
	t.Helper()
	endpoint := os.Getenv("S3_ENDPOINT")
	bucket := os.Getenv("S3_BUCKET")
	if endpoint == "" || bucket == "" {
		t.Skip("set S3_ENDPOINT and S3_BUCKET to run integration tests")
	}

	accessKey := os.Getenv("S3_ACCESS_KEY")
	secretKey := os.Getenv("S3_SECRET_KEY")
	region := os.Getenv("S3_REGION")
	if region == "" {
		region = "us-east-1"
	}

	c, err := objectstore.New(objectstore.Config{
		Endpoint:  endpoint,
		Region:    region,
		Bucket:    bucket,
		AccessKey: accessKey,
		SecretKey: secretKey,
		PathStyle: true,
	})
	require.NoError(t, err)

	cfg := &config.Config{
		S3Endpoint:          endpoint,
		S3Region:            region,
		S3Bucket:            bucket,
		S3AccessKey:         accessKey,
		S3SecretKey:         secretKey,
		S3PathStyle:         true,
		S3BackupPrefix:      fmt.Sprintf("it-bob-%d/", time.Now().UnixNano()),
		S3BackupKeep:        3,
		S3BackupInterval:    time.Hour,
		BackupEncryptionKey: newIntegrationKeyB64(0x41),
	}
	kr, err := cfg.LoadBackupKeyring()
	require.NoError(t, err)
	cfg.BackupKeyring = kr

	return c, cfg
}

func cleanupPrefix(t *testing.T, client *objectstore.Client, prefix string) {
	t.Helper()
	ctx := context.Background()
	objs, err := client.List(ctx, prefix)
	if err != nil {
		t.Errorf("cleanupPrefix: list %q: %v", prefix, err)
		return
	}
	for _, o := range objs {
		if !strings.HasPrefix(o.Key, prefix) {
			t.Errorf("cleanupPrefix: unexpected object key %q outside prefix %q", o.Key, prefix)
			continue
		}
		if delErr := client.Delete(ctx, o.Key); delErr != nil {
			t.Errorf("cleanupPrefix: delete %q: %v", o.Key, delErr)
		}
	}
}

func createIntegrationSQLiteDB(t *testing.T, path, table, col, val string) {
	t.Helper()
	db, err := sql.Open("sqlite", path)
	require.NoError(t, err)
	_, err = db.Exec(fmt.Sprintf("CREATE TABLE %s (id INTEGER PRIMARY KEY, %s TEXT); INSERT INTO %s (%s) VALUES (?);", table, col, table, col), val)
	require.NoError(t, err)
	require.NoError(t, db.Close())
}

func fileSHA256AndSize(t *testing.T, path string) (int64, string) {
	t.Helper()
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	sum := sha256.Sum256(data)
	return int64(len(data)), hex.EncodeToString(sum[:])
}

func TestIntegrationBackupAndRecovery(t *testing.T) {
	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	tempDir := t.TempDir()
	dataDir := filepath.Join(tempDir, "data")
	require.NoError(t, os.MkdirAll(dataDir, 0700))
	cfg.DataDir = dataDir

	bobDBPath := filepath.Join(dataDir, "bob.db")
	db1, err := sql.Open("sqlite", bobDBPath)
	require.NoError(t, err)
	_, err = db1.Exec("CREATE TABLE records (id INTEGER PRIMARY KEY, title TEXT); INSERT INTO records (title) VALUES ('bob live data');")
	require.NoError(t, err)

	dmDBPath := filepath.Join(dataDir, "dm_123.db")
	db2, err := sql.Open("sqlite", dmDBPath)
	require.NoError(t, err)
	_, err = db2.Exec("CREATE TABLE messages (id INTEGER PRIMARY KEY, body TEXT); INSERT INTO messages (body) VALUES ('private dm memory');")
	require.NoError(t, err)

	thDBPath := filepath.Join(dataDir, "townhall.db")
	db3, err := sql.Open("sqlite", thDBPath)
	require.NoError(t, err)
	_, err = db3.Exec("CREATE TABLE memory (id INTEGER PRIMARY KEY, content TEXT); INSERT INTO memory (content) VALUES ('townhall history');")
	require.NoError(t, err)

	activeDBs := func() map[string]*sql.DB {
		return map[string]*sql.DB{
			"bob.db":      db1,
			"dm_123.db":   db2,
			"townhall.db": db3,
		}
	}

	scheduler := NewScheduler(cfg, client, activeDBs)
	ctx := context.Background()

	// 1. Run encrypted v2 backup
	require.NoError(t, scheduler.DoBackup(ctx))

	require.NoError(t, db1.Close())
	require.NoError(t, db2.Close())
	require.NoError(t, db3.Close())

	// 2. Verify objects exist in bucket using opaque v2 keys (no DB names or .db suffixes)
	objs, err := client.List(ctx, cfg.S3BackupPrefix)
	require.NoError(t, err)
	require.Len(t, objs, 4) // manifest.bobb + 3 opaque .bk artifacts

	var sawManifest bool
	artifactCount := 0
	for _, obj := range objs {
		rel := strings.TrimPrefix(obj.Key, cfg.S3BackupPrefix)
		assert.NotContains(t, rel, "bob.db")
		assert.NotContains(t, rel, "dm_123")
		assert.NotContains(t, rel, "townhall")
		assert.NotContains(t, rel, ".db")
		if rel == ManifestFileV2 {
			sawManifest = true
		} else {
			assert.Regexp(t, opaqueV2KeyPattern, rel, "expected opaque v2 artifact key")
			artifactCount++
		}
	}
	assert.True(t, sawManifest, "expected manifest.bobb in object listing")
	assert.Equal(t, 3, artifactCount)

	fetched, err := FetchManifestV2(ctx, client, cfg.S3BackupPrefix, cfg.BackupKeyring)
	require.NoError(t, err)
	require.True(t, fetched.Found)
	require.Len(t, fetched.Manifest.Generations, 1)
	assert.Len(t, fetched.Manifest.Generations[0].Databases, 3)

	// 3. Offline verification into a separate clean directory succeeds
	verifyOutDir := filepath.Join(tempDir, "verified-restore")
	verifiedManifest, err := VerifyBackup(ctx, cfg, client, verifyOutDir)
	require.NoError(t, err)
	assert.Equal(t, fetched.Manifest.CurrentGeneration, verifiedManifest.CurrentGeneration)
	assert.FileExists(t, filepath.Join(verifyOutDir, "dm_123.db"))

	// 4. Simulate total local disk loss and recover via RecoverDBsIfMissing
	require.NoError(t, os.RemoveAll(dataDir))
	recovered, err := RecoverDBsIfMissing(ctx, cfg, client, false)
	require.NoError(t, err)
	assert.True(t, recovered)

	// 5. Verify restored data integrity
	assert.FileExists(t, bobDBPath)
	assert.FileExists(t, dmDBPath)
	assert.FileExists(t, thDBPath)

	rdb1, err := sql.Open("sqlite", bobDBPath)
	require.NoError(t, err)
	defer func() { _ = rdb1.Close() }()
	var title string
	require.NoError(t, rdb1.QueryRow("SELECT title FROM records WHERE id = 1;").Scan(&title))
	assert.Equal(t, "bob live data", title)

	rdb2, err := sql.Open("sqlite", dmDBPath)
	require.NoError(t, err)
	defer func() { _ = rdb2.Close() }()
	var dmBody string
	require.NoError(t, rdb2.QueryRow("SELECT body FROM messages WHERE id = 1;").Scan(&dmBody))
	assert.Equal(t, "private dm memory", dmBody)

	rdb3, err := sql.Open("sqlite", thDBPath)
	require.NoError(t, err)
	defer func() { _ = rdb3.Close() }()
	var content string
	require.NoError(t, rdb3.QueryRow("SELECT content FROM memory WHERE id = 1;").Scan(&content))
	assert.Equal(t, "townhall history", content)
}

func TestIntegrationWrongKeyFailsRecovery(t *testing.T) {
	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	dataDir := filepath.Join(t.TempDir(), "data")
	require.NoError(t, os.MkdirAll(dataDir, 0700))
	cfg.DataDir = dataDir

	dbPath := filepath.Join(dataDir, "bob.db")
	createIntegrationSQLiteDB(t, dbPath, "records", "val", "secret-val")

	scheduler := NewScheduler(cfg, client, nil)
	ctx := context.Background()
	require.NoError(t, scheduler.DoBackup(ctx))

	require.NoError(t, os.Remove(dbPath))

	cfgWrong := *cfg
	cfgWrong.BackupEncryptionKey = newIntegrationKeyB64(0x99)
	krWrong, err := cfgWrong.LoadBackupKeyring()
	require.NoError(t, err)
	cfgWrong.BackupKeyring = krWrong

	_, err = RecoverDBsIfMissing(ctx, &cfgWrong, client, false)
	assert.Error(t, err)
	assert.NoFileExists(t, dbPath)
}

func TestIntegrationRetentionPruning(t *testing.T) {
	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	dataDir := filepath.Join(t.TempDir(), "data")
	require.NoError(t, os.MkdirAll(dataDir, 0700))
	cfg.DataDir = dataDir
	cfg.S3BackupKeep = 2

	dbPath := filepath.Join(dataDir, "bob.db")
	createIntegrationSQLiteDB(t, dbPath, "records", "val", "prune-test")

	scheduler := NewScheduler(cfg, client, nil)
	ctx := context.Background()

	baseTime := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
	for i := 0; i < 4; i++ {
		ts := baseTime.Add(time.Duration(i) * time.Hour)
		scheduler.now = func() time.Time { return ts }
		require.NoError(t, scheduler.DoBackup(ctx))
	}

	fetched, err := FetchManifestV2(ctx, client, cfg.S3BackupPrefix, cfg.BackupKeyring)
	require.NoError(t, err)
	assert.Len(t, fetched.Manifest.Generations, 2)

	objs, err := client.List(ctx, cfg.S3BackupPrefix)
	require.NoError(t, err)
	assert.Len(t, objs, 3, "expected manifest.bobb + 2 retained generation objects after pruning")
}

func TestIntegrationConditionalPutConflict(t *testing.T) {
	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	ctx := context.Background()
	key := cfg.S3BackupPrefix + "cond-test.bin"
	payload1 := []byte("first-version")
	payload2 := []byte("second-version")

	// Missing key with If-None-Match: "*" succeeds
	err := client.PutConditional(ctx, key, bytes.NewReader(payload1), int64(len(payload1)), objectstore.PutOptions{
		IfNoneMatch: "*",
	})
	require.NoError(t, err)

	// Existing key with If-None-Match: "*" fails with ErrPreconditionFailed
	err = client.PutConditional(ctx, key, bytes.NewReader(payload2), int64(len(payload2)), objectstore.PutOptions{
		IfNoneMatch: "*",
	})
	require.Error(t, err)
	assert.True(t, errors.Is(err, objectstore.ErrPreconditionFailed), "expected ErrPreconditionFailed on duplicate If-None-Match *, got: %v", err)

	// Fetch current ETag
	got, err := client.GetWithETag(ctx, key)
	require.NoError(t, err)
	_, _ = io.Copy(io.Discard, got.Body)
	require.NoError(t, got.Body.Close())
	require.NotEmpty(t, got.ETag)

	// Stale If-Match fails with ErrPreconditionFailed
	err = client.PutConditional(ctx, key, bytes.NewReader(payload2), int64(len(payload2)), objectstore.PutOptions{
		IfMatch: `"00000000000000000000000000000000"`,
	})
	require.Error(t, err)
	assert.True(t, errors.Is(err, objectstore.ErrPreconditionFailed), "expected ErrPreconditionFailed on stale If-Match, got: %v", err)

	// Matching If-Match succeeds
	err = client.PutConditional(ctx, key, bytes.NewReader(payload2), int64(len(payload2)), objectstore.PutOptions{
		IfMatch: got.ETag,
	})
	require.NoError(t, err)

	got2, err := client.Get(ctx, key)
	require.NoError(t, err)
	defer func() { _ = got2.Close() }()
	readBack, err := io.ReadAll(got2)
	require.NoError(t, err)
	assert.Equal(t, payload2, readBack)
}

func TestIntegrationKeyRotationAndRetirement(t *testing.T) {
	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	key1B64 := cfg.BackupEncryptionKey
	key2B64 := newIntegrationKeyB64(0x72)

	dataDir := filepath.Join(t.TempDir(), "data")
	require.NoError(t, os.MkdirAll(dataDir, 0700))
	cfg.DataDir = dataDir
	cfg.S3BackupKeep = 2

	bobDBPath := filepath.Join(dataDir, "bob.db")
	createIntegrationSQLiteDB(t, bobDBPath, "records", "val", "gen-under-key1")

	ctx := context.Background()
	scheduler1 := NewScheduler(cfg, client, nil)
	baseTime := time.Date(2026, 12, 17, 11, 0, 0, 0, time.UTC)
	scheduler1.now = func() time.Time { return baseTime }
	require.NoError(t, scheduler1.DoBackup(ctx))

	// Rotate to active=key2 while keeping key1 in BACKUP_DECRYPTION_KEYS
	cfgRotated := *cfg
	cfgRotated.BackupEncryptionKey = key2B64
	cfgRotated.BackupDecryptionKeys = fmt.Sprintf("[%q]", key1B64)
	krRotated, err := cfgRotated.LoadBackupKeyring()
	require.NoError(t, err)
	cfgRotated.BackupKeyring = krRotated

	// Can recover key1 backup using rotated keyring
	require.NoError(t, os.Remove(bobDBPath))
	recovered, err := RecoverDBsIfMissing(ctx, &cfgRotated, client, false)
	require.NoError(t, err)
	assert.True(t, recovered)

	// Run 2 backups under rotated keyring so key1's generation ages out of S3BackupKeep=2
	scheduler2 := NewScheduler(&cfgRotated, client, nil)
	scheduler2.now = func() time.Time { return baseTime.Add(time.Hour) }
	require.NoError(t, scheduler2.DoBackup(ctx))
	scheduler2.now = func() time.Time { return baseTime.Add(2 * time.Hour) }
	require.NoError(t, scheduler2.DoBackup(ctx))

	// Retire key1 completely -> key2 alone recovers and verifies all retained generations use key2
	cfgRetired := *cfg
	cfgRetired.BackupEncryptionKey = key2B64
	cfgRetired.BackupDecryptionKeys = ""
	krRetired, err := cfgRetired.LoadBackupKeyring()
	require.NoError(t, err)
	cfgRetired.BackupKeyring = krRetired

	fetched, err := FetchManifestV2(ctx, client, cfg.S3BackupPrefix, krRetired)
	require.NoError(t, err)
	require.Len(t, fetched.Manifest.Generations, 2)
	for _, g := range fetched.Manifest.Generations {
		assert.Equal(t, krRetired.Active.IDHex(), g.KID)
	}

	require.NoError(t, os.Remove(bobDBPath))
	recovered, err = RecoverDBsIfMissing(ctx, &cfgRetired, client, false)
	require.NoError(t, err)
	assert.True(t, recovered)

	// Key1 alone can no longer read the key2-encrypted manifest
	require.NoError(t, os.Remove(bobDBPath))
	_, err = RecoverDBsIfMissing(ctx, cfg, client, false)
	assert.Error(t, err)
	assert.NoFileExists(t, bobDBPath)
}

func TestIntegrationLegacyV1Migration(t *testing.T) {
	withFastArgon2(t)

	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0700))
	srcDB := filepath.Join(srcDir, "bob.db")
	createIntegrationSQLiteDB(t, srcDB, "records", "val", "from-legacy-v1")

	var artBuf bytes.Buffer
	require.NoError(t, EncodeSnapshot(srcDB, "legacy-secret", &artBuf))

	ctx := context.Background()
	v1Key := cfg.S3BackupPrefix + "bob.db/20260831T100000Z.bk"
	require.NoError(t, client.Put(ctx, v1Key, bytes.NewReader(artBuf.Bytes()), int64(artBuf.Len())))

	m := NewManifest()
	m.Databases["bob.db"] = DBBackupEntry{
		Key:       v1Key,
		Timestamp: time.Now().UTC(),
		Size:      int64(artBuf.Len()),
	}
	require.NoError(t, PutManifest(ctx, client, cfg.S3BackupPrefix, m))

	// Default recovery ignores legacy v1 when BACKUP_ALLOW_LEGACY_V1=false
	destDir := filepath.Join(t.TempDir(), "dest")
	cfgDenied := *cfg
	cfgDenied.DataDir = destDir
	cfgDenied.Secret = "legacy-secret"
	cfgDenied.BackupAllowLegacyV1 = false
	rec, err := RecoverDBsIfMissing(ctx, &cfgDenied, client, false)
	require.NoError(t, err)
	assert.False(t, rec)
	assert.NoFileExists(t, filepath.Join(destDir, "bob.db"))

	// Explicit opt-in migrates legacy v1 cleanly, then subsequent backup writes manifest.bobb
	cfgAllowed := *cfg
	cfgAllowed.DataDir = destDir
	cfgAllowed.Secret = "legacy-secret"
	cfgAllowed.BackupAllowLegacyV1 = true
	rec, err = RecoverDBsIfMissing(ctx, &cfgAllowed, client, false)
	require.NoError(t, err)
	assert.True(t, rec)
	assert.FileExists(t, filepath.Join(destDir, "bob.db"))

	scheduler := NewScheduler(&cfgAllowed, client, nil)
	require.NoError(t, scheduler.DoBackup(ctx))

	fetched, err := FetchManifestV2(ctx, client, cfg.S3BackupPrefix, cfgAllowed.BackupKeyring)
	require.NoError(t, err)
	assert.True(t, fetched.Found)
	assert.Equal(t, uint64(1), fetched.Manifest.Revision)
}

func TestIntegrationInterruptedRestoreRestart(t *testing.T) {
	client, cfg := newIntegrationClient(t)
	t.Cleanup(func() { cleanupPrefix(t, client, cfg.S3BackupPrefix) })

	srcDir := filepath.Join(t.TempDir(), "src")
	require.NoError(t, os.MkdirAll(srcDir, 0700))
	cfg.DataDir = srcDir

	createIntegrationSQLiteDB(t, filepath.Join(srcDir, "bob.db"), "records", "val", "crash-safe-bob")
	createIntegrationSQLiteDB(t, filepath.Join(srcDir, "dm_42.db"), "messages", "body", "crash-safe-dm")

	ctx := context.Background()
	scheduler := NewScheduler(cfg, client, nil)
	require.NoError(t, scheduler.DoBackup(ctx))

	// Stage verified backup into a separate dir first to capture exact plaintext digests/sizes,
	// then simulate a mid-promotion crash where bob.db was promoted and dm_42.db remains staged.
	verifiedDir := filepath.Join(t.TempDir(), "verified")
	manifest, err := VerifyBackup(ctx, cfg, client, verifiedDir)
	require.NoError(t, err)

	bobSize, bobSHA := fileSHA256AndSize(t, filepath.Join(verifiedDir, "bob.db"))
	dmSize, dmSHA := fileSHA256AndSize(t, filepath.Join(verifiedDir, "dm_42.db"))

	crashDir := filepath.Join(t.TempDir(), "crashed-data")
	stageDir := filepath.Join(crashDir, restoreStagingDirName)
	require.NoError(t, os.MkdirAll(stageDir, 0700))

	bobBytes, err := os.ReadFile(filepath.Join(verifiedDir, "bob.db"))
	require.NoError(t, err)
	dmBytes, err := os.ReadFile(filepath.Join(verifiedDir, "dm_42.db"))
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(crashDir, "bob.db"), bobBytes, 0600))
	require.NoError(t, os.WriteFile(filepath.Join(stageDir, "dm_42.db"), dmBytes, 0600))

	require.NoError(t, saveRestoreJournal(crashDir, &RestoreJournal{
		Version:      1,
		GenerationID: manifest.CurrentGeneration,
		Files: []RestoreJournalFile{
			{Name: "bob.db", PlaintextSize: bobSize, PlainSHA256: bobSHA},
			{Name: "dm_42.db", PlaintextSize: dmSize, PlainSHA256: dmSHA},
		},
	}))

	cfgResume := *cfg
	cfgResume.DataDir = crashDir
	resumed, err := RecoverDBsIfMissing(ctx, &cfgResume, client, false)
	require.NoError(t, err)
	assert.True(t, resumed)
	assert.FileExists(t, filepath.Join(crashDir, "bob.db"))
	assert.FileExists(t, filepath.Join(crashDir, "dm_42.db"))
	assert.NoFileExists(t, filepath.Join(crashDir, restoreJournalFileName))
	_, err = os.Stat(stageDir)
	assert.True(t, os.IsNotExist(err), "restore staging dir should be removed after resume")

	rdb, err := sql.Open("sqlite", filepath.Join(crashDir, "dm_42.db"))
	require.NoError(t, err)
	defer func() { _ = rdb.Close() }()
	var dmBody string
	require.NoError(t, rdb.QueryRow("SELECT body FROM messages WHERE id = 1;").Scan(&dmBody))
	assert.Equal(t, "crash-safe-dm", dmBody)
}
