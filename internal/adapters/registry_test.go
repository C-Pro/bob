package adapters

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"bob/internal/backup"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRegistry_BasePromotionRollbackCASQuarantineAndAudit(t *testing.T) {
	ctx := context.Background()
	dataDir := t.TempDir()
	reg, err := OpenRegistry(ctx, dataDir)
	require.NoError(t, err)
	defer func() { _ = reg.Close() }()

	// Verify registry.db is strictly excluded from S3 chat DB backup/restore.
	require.Error(t, backup.ValidateDBName("registry.db"))

	// Verify 0700 dir and 0600 DB perms.
	dInfo, err := os.Lstat(filepath.Dir(reg.Path()))
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o700), dInfo.Mode().Perm())
	fInfo, err := os.Lstat(reg.Path())
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), fInfo.Mode().Perm())

	const target = "primary"
	baseDep := DeploymentRecord{
		DeploymentID:   "dep_base",
		IsBase:         true,
		BackendKind:    "llama-server",
		ServerIdentity: "srv-1",
		RequestModel:   "qwen2.5-7b-instruct",
		BaseModel:      "qwen2.5-7b-instruct",
		Readiness:      "ready",
	}
	require.NoError(t, reg.EnsureBaseDeployment(ctx, target, baseDep))

	rs, err := reg.GetRoutingState(ctx, target)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), rs.Generation)
	assert.Equal(t, "dep_base", rs.ActiveDeploymentID)
	assert.Empty(t, rs.PrevVerifiedDeployment)

	sha1 := strings.Repeat("a", 64)
	sha2 := strings.Repeat("b", 64)
	sha3 := strings.Repeat("c", 64)
	for i, s := range []string{sha1, sha2, sha3} {
		require.NoError(t, reg.UpsertArtifact(ctx, ArtifactRecord{
			ManifestSHA256:    s,
			AdapterID:         "adp",
			Backend:           "llama-server",
			GatePolicyVersion: RequiredPromotionPolicyVersion,
			GatePolicyDigest:  strings.Repeat("1", 64),
			Outcome:           "PASS",
			StagedPath:        filepath.Join(dataDir, "adapters", "store", s),
		}))
		require.NoError(t, reg.UpsertDeployment(ctx, DeploymentRecord{
			DeploymentID:   []string{"dep_1", "dep_2", "dep_3"}[i],
			ArtifactSHA256: s,
			BackendKind:    "llama-server",
			ServerIdentity: "srv-1",
			RequestModel:   "qwen2.5-7b-instruct",
			BaseModel:      "qwen2.5-7b-instruct",
			Readiness:      "staged",
		}))
	}

	// CAS mismatch rejected.
	err = reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_bad_cas",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 99,
		NewDeploymentID:    "dep_1",
	})
	require.ErrorIs(t, err, ErrGenerationMismatch)

	// First promotion: active dep_base -> dep_1, prev = dep_base, gen = 2.
	require.NoError(t, reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_1",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 1,
		NewDeploymentID:    "dep_1",
	}))
	// Concurrent op rejected.
	err = reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_concurrent",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 1,
		NewDeploymentID:    "dep_2",
	})
	require.ErrorIs(t, err, ErrOperationInProgress)
	// During preparation, prev pointer is untouched.
	rsMid, err := reg.GetRoutingState(ctx, target)
	require.NoError(t, err)
	assert.Empty(t, rsMid.PrevVerifiedDeployment)

	require.NoError(t, reg.TransitionOperation(ctx, "op_1", OpStateRequested, OpStateVerified, ""))
	require.NoError(t, reg.TransitionOperation(ctx, "op_1", OpStateVerified, OpStatePrepared, ""))
	require.NoError(t, reg.TransitionOperation(ctx, "op_1", OpStatePrepared, OpStateActivating, ""))
	rs2, err := reg.CommitOperation(ctx, "op_1")
	require.NoError(t, err)
	assert.Equal(t, uint64(2), rs2.Generation)
	assert.Equal(t, "dep_1", rs2.ActiveDeploymentID)
	assert.Equal(t, "dep_base", rs2.PrevVerifiedDeployment)

	// Mark dep_1 quarantined; promoting dep_2 MUST NOT make quarantined dep_1 the rollback target!
	require.NoError(t, reg.MarkDeploymentQuarantined(ctx, "dep_1"))
	require.NoError(t, reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_2",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 2,
		NewDeploymentID:    "dep_2",
	}))
	// Check protected SHAs include active (sha1), in-progress new (sha2), and lease (sha3).
	prot, err := reg.ProtectedArtifactSHAs(ctx, []string{"dep_3"})
	require.NoError(t, err)
	assert.Contains(t, prot, sha1)
	assert.Contains(t, prot, sha2)
	assert.Contains(t, prot, sha3)

	require.NoError(t, reg.TransitionOperation(ctx, "op_2", OpStateRequested, OpStateVerified, ""))
	require.NoError(t, reg.TransitionOperation(ctx, "op_2", OpStateVerified, OpStatePrepared, ""))
	require.NoError(t, reg.TransitionOperation(ctx, "op_2", OpStatePrepared, OpStateActivating, ""))
	rs3, err := reg.CommitOperation(ctx, "op_2")
	require.NoError(t, err)
	assert.Equal(t, uint64(3), rs3.Generation)
	assert.Equal(t, "dep_2", rs3.ActiveDeploymentID)
	assert.Equal(t, "dep_base", rs3.PrevVerifiedDeployment) // quarantined dep_1 skipped!

	// Append-only audit_log rejects UPDATE, DELETE, and INSERT OR REPLACE (via recursive_triggers=ON).
	_, updErr := reg.db.ExecContext(ctx, `UPDATE audit_log SET details = 'tampered'`)
	require.Error(t, updErr)
	_, delErr := reg.db.ExecContext(ctx, `DELETE FROM audit_log`)
	require.Error(t, delErr)
	_, replErr := reg.db.ExecContext(ctx, `INSERT OR REPLACE INTO audit_log (id, target, event_type, created_at) VALUES (1, 'primary', 'forged', 0)`)
	require.Error(t, replErr)

	// Forged OldDeploymentID rejected.
	err = reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_forged_old",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 3,
		OldDeploymentID:    "dep_3",
		NewDeploymentID:    "dep_3",
	})
	require.Error(t, err)

	// Cannot activate quarantined deployment (dep_1).
	require.NoError(t, reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_quar",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 3,
		NewDeploymentID:    "dep_1",
	}))
	require.NoError(t, reg.TransitionOperation(ctx, "op_quar", OpStateRequested, OpStateVerified, ""))
	require.NoError(t, reg.TransitionOperation(ctx, "op_quar", OpStateVerified, OpStatePrepared, ""))
	require.NoError(t, reg.TransitionOperation(ctx, "op_quar", OpStatePrepared, OpStateActivating, ""))
	_, err = reg.CommitOperation(ctx, "op_quar")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "quarantined")
	require.NoError(t, reg.AbortOperation(ctx, "op_quar", OpStateAborted, "rejected quarantined"))

	// Cannot abort already committed op.
	err = reg.AbortOperation(ctx, "op_2", OpStateAborted, "late")
	require.Error(t, err)

	// Cannot rebind immutable fields on existing deployment.
	err = reg.UpsertDeployment(ctx, DeploymentRecord{
		DeploymentID:   "dep_2",
		ArtifactSHA256: sha3,
		BackendKind:    "llama-server",
		RequestModel:   "qwen2.5-7b-instruct",
		BaseModel:      "qwen2.5-7b-instruct",
		Readiness:      "ready",
	})
	require.Error(t, err)

	// Direct requested -> activating jump rejected.
	require.NoError(t, reg.BeginOperation(ctx, OperationRecord{
		OperationID:        "op_deg",
		Target:             target,
		OpType:             "promote",
		ExpectedGeneration: 3,
		NewDeploymentID:    "dep_3",
	}))
	err = reg.TransitionOperation(ctx, "op_deg", OpStateRequested, OpStateActivating, "")
	require.Error(t, err)
	require.NoError(t, reg.AbortOperation(ctx, "op_deg", OpStateDegraded, "ambiguous inventory"))
	rsDeg, err := reg.GetRoutingState(ctx, target)
	require.NoError(t, err)
	assert.True(t, rsDeg.Degraded)
	assert.Equal(t, "ambiguous inventory", rsDeg.DegradedReason)
}

func TestRegistry_RejectsUnsafePermsAndSymlink(t *testing.T) {
	ctx := context.Background()

	// Unsafe 0777 adapters dir rejected.
	d1 := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(d1, "adapters"), 0o777))
	require.NoError(t, os.Chmod(filepath.Join(d1, "adapters"), 0o777))
	_, err := OpenRegistry(ctx, d1)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unsafe permissions")

	// Unsafe 0644 registry.db rejected.
	d2 := t.TempDir()
	adpDir := filepath.Join(d2, "adapters")
	require.NoError(t, os.MkdirAll(adpDir, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(adpDir, "registry.db"), []byte{}, 0o644))
	require.NoError(t, os.Chmod(filepath.Join(adpDir, "registry.db"), 0o644))
	_, err = OpenRegistry(ctx, d2)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unsafe permissions")

	// Symlink registry.db rejected.
	d3 := t.TempDir()
	adpDir3 := filepath.Join(d3, "adapters")
	require.NoError(t, os.MkdirAll(adpDir3, 0o700))
	target := filepath.Join(d3, "real.db")
	require.NoError(t, os.WriteFile(target, []byte{}, 0o600))
	require.NoError(t, os.Symlink(target, filepath.Join(adpDir3, "registry.db")))
	_, err = OpenRegistry(ctx, d3)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "symlink")
}
