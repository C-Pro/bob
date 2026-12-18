//go:build !unix

package backup

import (
	"context"
	"errors"
)

// AcquireBackupLock requires Unix flock for cross-process daemon/CLI coordination.
func AcquireBackupLock(_ context.Context, _ string) (func() error, error) {
	return nil, errors.New("backup: cross-process advisory file lock is only supported on Unix platforms")
}
