//go:build unix

package backup

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

const backupLockFile = ".bob-backup.lock"

// AcquireBackupLock acquires a context-aware exclusive advisory file lock under dataDir.
// Callers must invoke the returned unlock function when finished; the lock file itself is kept on disk.
func AcquireBackupLock(ctx context.Context, dataDir string) (func() error, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dataDir, 0755); err != nil {
		return nil, fmt.Errorf("failed to create lock directory %s: %w", dataDir, err)
	}

	lockPath := filepath.Join(dataDir, backupLockFile)
	if linfo, err := os.Lstat(lockPath); err == nil {
		if linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
			return nil, fmt.Errorf("backup: lock path %s must be a regular file", lockPath)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("failed to stat backup lock %s: %w", lockPath, err)
	}

	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW, 0600)
	if err != nil {
		return nil, fmt.Errorf("failed to open backup lock %s: %w", lockPath, err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("failed to stat backup lock %s: %w", lockPath, err)
	}
	if !info.Mode().IsRegular() {
		_ = f.Close()
		return nil, fmt.Errorf("backup: lock path %s must be a regular file", lockPath)
	}

	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() error {
				unErr := syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				closeErr := f.Close()
				return errors.Join(unErr, closeErr)
			}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, fmt.Errorf("failed to lock %s: %w", lockPath, err)
		}

		t := time.NewTimer(25 * time.Millisecond)
		select {
		case <-ctx.Done():
			t.Stop()
			_ = f.Close()
			return nil, ctx.Err()
		case <-t.C:
		}
	}
}
