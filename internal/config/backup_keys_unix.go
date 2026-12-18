//go:build unix

package config

import (
	"fmt"
	"os"
	"syscall"
)

func readPrivateKeyFile(path, envName string) (string, error) {
	linfo, err := os.Lstat(path)
	if err != nil {
		return "", fmt.Errorf("failed to stat %s file %q: %w", envName, path, err)
	}
	if linfo.Mode()&os.ModeSymlink != 0 {
		return "", fmt.Errorf("%s file %q must not be a symlink", envName, path)
	}
	if !linfo.Mode().IsRegular() {
		return "", fmt.Errorf("%s file %q must be a regular file", envName, path)
	}
	if perm := linfo.Mode().Perm(); perm&0o077 != 0 {
		return "", fmt.Errorf("%s file %q has insecure permissions %04o (must not be group/world-accessible)", envName, path, perm)
	}

	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return "", fmt.Errorf("failed to open %s file %q: %w", envName, path, err)
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return "", fmt.Errorf("failed to stat open %s file %q: %w", envName, path, err)
	}
	if !os.SameFile(linfo, info) {
		return "", fmt.Errorf("%s file %q changed during open", envName, path)
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%s file %q must be a regular file", envName, path)
	}
	if perm := info.Mode().Perm(); perm&0o077 != 0 {
		return "", fmt.Errorf("%s file %q has insecure permissions %04o (must not be group/world-accessible)", envName, path, perm)
	}

	return readKeyFileContents(f, path, envName)
}
