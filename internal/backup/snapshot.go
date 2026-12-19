package backup

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

const sqliteMagicHeader = "SQLite format 3\x00"

// DBTarget represents a database target to snapshot.
type DBTarget struct {
	Name string // e.g. "bob.db", "townhall.db", "dm_user1.db"
	Path string // full file path
	DB   *sql.DB
}

// HasSQLiteMagic checks that path is a regular non-symlink file beginning with the 16-byte SQLite header.
func HasSQLiteMagic(path string) bool {
	linfo, err := os.Lstat(path)
	if err != nil || linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil || !os.SameFile(linfo, info) || !info.Mode().IsRegular() {
		return false
	}

	var header [16]byte
	n, err := f.Read(header[:])
	if err != nil || n < len(header) {
		return false
	}
	return string(header[:]) == sqliteMagicHeader
}

// DiscoverDBTargets lists all recognized SQLite databases in dataDir and activeDBs.
func DiscoverDBTargets(dataDir string, activeDBs map[string]*sql.DB) ([]DBTarget, error) {
	if activeDBs == nil {
		activeDBs = make(map[string]*sql.DB)
	}

	targetsMap := make(map[string]DBTarget)

	entries, err := os.ReadDir(dataDir)
	if err != nil && !os.IsNotExist(err) {
		return nil, fmt.Errorf("failed to read data directory %s: %w", dataDir, err)
	}

	if err == nil {
		for _, entry := range entries {
			name := entry.Name()
			if ValidateDBName(name) != nil {
				continue
			}

			p := filepath.Join(dataDir, name)
			linfo, lerr := os.Lstat(p)
			if lerr != nil {
				return nil, fmt.Errorf("failed to stat database %s: %w", name, lerr)
			}
			if linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
				return nil, fmt.Errorf("backup: refusing symlink or non-regular database file %s", name)
			}

			db, isActive := activeDBs[name]
			if !HasSQLiteMagic(p) {
				return nil, fmt.Errorf("backup: file %s does not have a valid SQLite header", name)
			}

			target := DBTarget{Name: name, Path: p}
			if isActive {
				if db == nil {
					return nil, fmt.Errorf("backup: active database handle for %s is nil", name)
				}
				target.DB = db
			}
			targetsMap[name] = target
		}
	}

	for name, db := range activeDBs {
		if err := ValidateDBName(name); err != nil {
			return nil, err
		}
		if db == nil {
			return nil, fmt.Errorf("backup: active database handle for %s is nil", name)
		}
		if _, exists := targetsMap[name]; !exists {
			p := filepath.Join(dataDir, name)
			if !HasSQLiteMagic(p) {
				return nil, fmt.Errorf("backup: active database %s is missing or invalid on disk", name)
			}
			targetsMap[name] = DBTarget{
				Name: name,
				Path: p,
				DB:   db,
			}
		}
	}

	targets := make([]DBTarget, 0, len(targetsMap))
	for _, t := range targetsMap {
		targets = append(targets, t)
	}
	sort.Slice(targets, func(i, j int) bool {
		return targets[i].Name < targets[j].Name
	})

	return targets, nil
}

// SnapshotDatabase takes a consistent snapshot of the target database into destDir using VACUUM INTO.
// Returns the absolute path of the created snapshot file.
func SnapshotDatabase(ctx context.Context, target DBTarget, destDir string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err := os.MkdirAll(destDir, 0700); err != nil {
		return "", fmt.Errorf("failed to create snapshot dest dir: %w", err)
	}

	tmpFile := filepath.Join(destDir, fmt.Sprintf("%s.%d.tmp", target.Name, time.Now().UnixNano()))

	db := target.DB
	shouldClose := false
	if db == nil {
		if !HasSQLiteMagic(target.Path) {
			return "", fmt.Errorf("backup: %s is not a valid regular SQLite database file", target.Path)
		}
		dsn := fmt.Sprintf("file:%s?mode=ro", target.Path)
		opened, err := sql.Open("sqlite", dsn)
		if err != nil {
			return "", fmt.Errorf("failed to open database %s: %w", target.Path, err)
		}
		db = opened
		shouldClose = true
	}
	if shouldClose {
		defer func() { _ = db.Close() }()
	}

	escapedPath := strings.ReplaceAll(tmpFile, "'", "''")
	query := fmt.Sprintf("VACUUM INTO '%s';", escapedPath) // nosemgrep: go.lang.security.audit.database.string-formatted-query.string-formatted-query
	if _, err := db.ExecContext(ctx, query); err != nil {
		_ = os.Remove(tmpFile)
		return "", fmt.Errorf("VACUUM INTO failed for %s: %w", target.Name, err)
	}
	if err := os.Chmod(tmpFile, 0600); err != nil {
		_ = os.Remove(tmpFile)
		return "", fmt.Errorf("failed to set permissions on snapshot %s: %w", target.Name, err)
	}
	if !HasSQLiteMagic(tmpFile) {
		_ = os.Remove(tmpFile)
		return "", fmt.Errorf("backup: snapshot %s failed SQLite magic verification", target.Name)
	}

	return tmpFile, nil
}
