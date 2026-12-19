package backup

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"
)

func createTestSQLiteFile(t *testing.T, path string) {
	t.Helper()
	db, err := sql.Open("sqlite", path)
	require.NoError(t, err)
	_, err = db.Exec("CREATE TABLE t (id INT);")
	require.NoError(t, err)
	_ = db.Close()
}

func TestDiscoverDBTargets(t *testing.T) {
	tempDir := t.TempDir()

	createTestSQLiteFile(t, filepath.Join(tempDir, "bob.db"))
	createTestSQLiteFile(t, filepath.Join(tempDir, "townhall.db"))
	createTestSQLiteFile(t, filepath.Join(tempDir, "dm_user-123_a.db"))

	// Unrelated .db files (even if valid SQLite) and non-db files must be ignored
	createTestSQLiteFile(t, filepath.Join(tempDir, "unrelated.db"))
	require.NoError(t, os.WriteFile(filepath.Join(tempDir, "besedka.db"), []byte("non-sqlite-boltdb-content"), 0644))
	require.NoError(t, os.WriteFile(filepath.Join(tempDir, "ignore.txt"), []byte("txt"), 0644))

	targets, err := DiscoverDBTargets(tempDir, nil)
	require.NoError(t, err)
	require.Len(t, targets, 3)
	assert.Equal(t, "bob.db", targets[0].Name)
	assert.Equal(t, "dm_user-123_a.db", targets[1].Name)
	assert.Equal(t, "townhall.db", targets[2].Name)
}

func TestDiscoverDBTargetsSecurityAndErrors(t *testing.T) {
	t.Run("RejectSymlinkRecognizedDB", func(t *testing.T) {
		dir := t.TempDir()
		realFile := filepath.Join(dir, "real.db")
		createTestSQLiteFile(t, realFile)
		require.NoError(t, os.Symlink(realFile, filepath.Join(dir, "bob.db")))

		_, err := DiscoverDBTargets(dir, nil)
		assert.ErrorContains(t, err, "symlink")
	})

	t.Run("RejectDirectoryRecognizedDB", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "townhall.db"), 0755))

		_, err := DiscoverDBTargets(dir, nil)
		assert.ErrorContains(t, err, "non-regular")
	})

	t.Run("RejectNonSQLiteRecognizedDB", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "bob.db"), []byte("not-sqlite"), 0600))

		_, err := DiscoverDBTargets(dir, nil)
		assert.ErrorContains(t, err, "valid SQLite header")
	})

	t.Run("PropagateReadDirError", func(t *testing.T) {
		dir := t.TempDir()
		notADir := filepath.Join(dir, "file")
		require.NoError(t, os.WriteFile(notADir, []byte("x"), 0600))

		_, err := DiscoverDBTargets(notADir, nil)
		assert.Error(t, err)
	})

	t.Run("RejectNonSQLiteActiveDB", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "bob.db")
		require.NoError(t, os.WriteFile(p, []byte("not-sqlite"), 0600))
		memDB, err := sql.Open("sqlite", ":memory:")
		require.NoError(t, err)
		defer func() { _ = memDB.Close() }()

		_, err = DiscoverDBTargets(dir, map[string]*sql.DB{"bob.db": memDB})
		assert.ErrorContains(t, err, "valid SQLite header")
	})

	t.Run("RejectActiveSymlink", func(t *testing.T) {
		dir := t.TempDir()
		realFile := filepath.Join(dir, "real.db")
		createTestSQLiteFile(t, realFile)
		require.NoError(t, os.Symlink(realFile, filepath.Join(dir, "bob.db")))
		memDB, err := sql.Open("sqlite", ":memory:")
		require.NoError(t, err)
		defer func() { _ = memDB.Close() }()

		_, err = DiscoverDBTargets(dir, map[string]*sql.DB{"bob.db": memDB})
		assert.ErrorContains(t, err, "symlink")
	})

	t.Run("RejectMissingActivePath", func(t *testing.T) {
		dir := t.TempDir()
		memDB, err := sql.Open("sqlite", ":memory:")
		require.NoError(t, err)
		defer func() { _ = memDB.Close() }()

		_, err = DiscoverDBTargets(dir, map[string]*sql.DB{"bob.db": memDB})
		assert.ErrorContains(t, err, "missing or invalid on disk")
	})

	t.Run("NonExistentDataDirReturnsEmpty", func(t *testing.T) {
		targets, err := DiscoverDBTargets(filepath.Join(t.TempDir(), "missing"), nil)
		require.NoError(t, err)
		assert.Empty(t, targets)
	})
}

func TestSnapshotDatabase(t *testing.T) {
	tempDir := t.TempDir()
	dbPath := filepath.Join(tempDir, "bob.db")

	db, err := sql.Open("sqlite", dbPath)
	require.NoError(t, err)
	defer func() { _ = db.Close() }()

	_, err = db.Exec("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);")
	require.NoError(t, err)
	_, err = db.Exec("INSERT INTO users (name) VALUES ('Alice'), ('Bob');")
	require.NoError(t, err)

	destDir := filepath.Join(tempDir, "snapshots")
	target := DBTarget{Name: "bob.db", Path: dbPath, DB: db}

	// Cancelled context rejected
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = SnapshotDatabase(cctx, target, destDir)
	assert.ErrorIs(t, err, context.Canceled)

	snapFile, err := SnapshotDatabase(context.Background(), target, destDir)
	require.NoError(t, err)
	defer func() { _ = os.Remove(snapFile) }()

	info, err := os.Stat(snapFile)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0600), info.Mode().Perm())

	snapDB, err := sql.Open("sqlite", snapFile)
	require.NoError(t, err)
	defer func() { _ = snapDB.Close() }()

	var count int
	err = snapDB.QueryRow("SELECT COUNT(*) FROM users;").Scan(&count)
	require.NoError(t, err)
	assert.Equal(t, 2, count)
}
