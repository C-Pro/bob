package adapters

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStagingStore_StageVerifyPermsAndGC(t *testing.T) {
	ctx := context.Background()
	dataDir := t.TempDir()
	store, err := NewStagingStore(dataDir)
	require.NoError(t, err)

	info, err := os.Lstat(store.Root())
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o700), info.Mode().Perm())

	src := filepath.Join(parityFixturesDir(t), "valid_v2_continual_pass")
	bundleDir := filepath.Join(t.TempDir(), "bundle")
	copyDir(t, src, bundleDir)
	origManifest, err := os.ReadFile(filepath.Join(bundleDir, "adapter_manifest.json"))
	require.NoError(t, err)

	bundle, err := VerifyBundle(filepath.Join(bundleDir, "adapter_manifest.json"), VerifyOptions{})
	require.NoError(t, err)

	staged, err := store.StageVerifiedBundle(ctx, bundle)
	require.NoError(t, err)

	// Manifest bytes MUST remain identical (never rewritten during staging).
	stagedManifest, err := os.ReadFile(staged.ManifestPath)
	require.NoError(t, err)
	assert.Equal(t, origManifest, stagedManifest)

	// Strict 0700 dir / 0600 file permissions.
	dInfo, err := os.Lstat(staged.RootDir)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o700), dInfo.Mode().Perm())
	fInfo, err := os.Lstat(staged.GGUFPath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), fInfo.Mode().Perm())

	// Idempotent re-staging succeeds when intact.
	staged2, err := store.StageVerifiedBundle(ctx, bundle)
	require.NoError(t, err)
	assert.Equal(t, staged.ManifestSHA256, staged2.ManifestSHA256)

	// Protected SHA is never garbage-collected.
	removed, err := store.GarbageCollect(ctx, map[string]struct{}{staged.ManifestSHA256: {}})
	require.NoError(t, err)
	assert.Empty(t, removed)
	_, err = os.Lstat(staged.RootDir)
	require.NoError(t, err)

	// Tampered existing staged artifact is rejected on re-stage.
	require.NoError(t, os.WriteFile(staged.GGUFPath, []byte("corrupted"), 0o600))
	_, err = store.StageVerifiedBundle(ctx, bundle)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "integrity check")

	// Unprotected SHA IS removed by GC.
	removed, err = store.GarbageCollect(ctx, map[string]struct{}{})
	require.NoError(t, err)
	assert.Equal(t, []string{staged.ManifestSHA256}, removed)
	_, err = os.Lstat(staged.RootDir)
	assert.True(t, os.IsNotExist(err))
}

func TestStagingStore_RejectsSymlinkSwapOnCopy(t *testing.T) {
	ctx := context.Background()
	dataDir := t.TempDir()
	store, err := NewStagingStore(dataDir)
	require.NoError(t, err)

	src := filepath.Join(parityFixturesDir(t), "valid_v2_continual_pass")
	work := t.TempDir()
	bundleDir := filepath.Join(work, "bundle")
	copyDir(t, src, bundleDir)
	bundle, err := VerifyBundle(filepath.Join(bundleDir, "adapter_manifest.json"), VerifyOptions{})
	require.NoError(t, err)

	// Simulate TOCTOU symlink swap AFTER VerifyBundle before StageVerifiedBundle.
	ggufPath := filepath.Join(bundleDir, "gguf", "adapter.gguf")
	data, err := os.ReadFile(ggufPath)
	require.NoError(t, err)
	outside := filepath.Join(work, "outside.gguf")
	require.NoError(t, os.WriteFile(outside, data, 0o600))
	require.NoError(t, os.Remove(ggufPath))
	require.NoError(t, os.Symlink(outside, ggufPath))

	_, err = store.StageVerifiedBundle(ctx, bundle)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "without following symlinks")
}
