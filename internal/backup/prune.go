package backup

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"bob/internal/config"
	"bob/internal/objectstore"
)

const defaultOrphanGracePeriod = 24 * time.Hour

// PruneDroppedGenerations deletes S3 objects from generations present in prior
// that are no longer referenced by any retained generation in current.
func PruneDroppedGenerations(ctx context.Context, obj *objectstore.Client, prefix string, prior, current *ManifestV2) error {
	if obj == nil {
		return fmt.Errorf("objectstore client is nil")
	}
	if prior == nil || current == nil {
		return nil
	}

	retained := make(map[string]struct{})
	for _, gen := range current.Generations {
		for _, db := range gen.Databases {
			retained[ObjectKeyV2(prefix, gen.GenerationID, db.ObjectID)] = struct{}{}
		}
	}

	deleted := make(map[string]struct{})
	var errs []error
	for _, gen := range prior.Generations {
		for _, db := range gen.Databases {
			key := ObjectKeyV2(prefix, gen.GenerationID, db.ObjectID)
			if _, keep := retained[key]; keep {
				continue
			}
			if _, done := deleted[key]; done {
				continue
			}
			if err := ctx.Err(); err != nil {
				errs = append(errs, err)
				return errors.Join(errs...)
			}
			if err := obj.Delete(ctx, key); err != nil {
				errs = append(errs, fmt.Errorf("failed to delete pruned object %s: %w", key, err))
				continue
			}
			deleted[key] = struct{}{}
			slog.Info("pruned expired backup object", "generation", gen.GenerationID, "key", key)
		}
	}
	return errors.Join(errs...)
}

func parseV2ObjectKey(prefix, key string) (genID, objID string, ok bool) {
	v2Prefix := prefix + "v2/"
	if !strings.HasPrefix(key, v2Prefix) {
		return "", "", false
	}
	rel := strings.TrimPrefix(key, v2Prefix)
	parts := strings.Split(rel, "/")
	if len(parts) != 2 {
		return "", "", false
	}
	genPart := parts[0]
	filePart := parts[1]
	if !strings.HasSuffix(filePart, ".bk") {
		return "", "", false
	}
	objPart := strings.TrimSuffix(filePart, ".bk")
	if _, err := isCanonicalUUIDv4(genPart); err != nil {
		return "", "", false
	}
	if _, err := isCanonicalUUIDv4(objPart); err != nil {
		return "", "", false
	}
	return genPart, objPart, true
}

// GarbageCollectOrphans deletes unreferenced v2/<uuidv4>/<uuidv4>.bk objects older than gracePeriod
// after re-verifying that the authenticated manifest revision has not changed.
func GarbageCollectOrphans(
	ctx context.Context,
	obj *objectstore.Client,
	prefix string,
	keyring *config.BackupKeyring,
	expected *ManifestV2,
	now time.Time,
	gracePeriod time.Duration,
) (int, error) {
	if obj == nil {
		return 0, fmt.Errorf("objectstore client is nil")
	}
	if keyring == nil {
		return 0, fmt.Errorf("backup decryption keyring is nil")
	}
	if expected == nil {
		return 0, fmt.Errorf("expected manifest is nil")
	}
	if gracePeriod <= 0 {
		return 0, fmt.Errorf("orphan GC grace period must be positive")
	}

	v2Prefix := prefix + "v2/"
	objs, err := obj.List(ctx, v2Prefix)
	if err != nil {
		return 0, fmt.Errorf("failed to list v2 objects for orphan GC: %w", err)
	}

	referenced := make(map[string]struct{})
	for _, gen := range expected.Generations {
		for _, db := range gen.Databases {
			referenced[ObjectKeyV2(prefix, gen.GenerationID, db.ObjectID)] = struct{}{}
		}
	}

	var candidates []string
	for _, o := range objs {
		if _, ok := referenced[o.Key]; ok {
			continue
		}
		if _, _, valid := parseV2ObjectKey(prefix, o.Key); !valid {
			continue
		}
		if o.LastModified.IsZero() || now.Sub(o.LastModified) < gracePeriod {
			continue
		}
		candidates = append(candidates, o.Key)
	}
	if len(candidates) == 0 {
		return 0, nil
	}

	latest, err := FetchManifestV2(ctx, obj, prefix, keyring)
	if err != nil {
		return 0, fmt.Errorf("orphan GC aborted: failed to re-verify manifest: %w", err)
	}
	if !latest.Found || latest.Manifest == nil {
		return 0, fmt.Errorf("orphan GC aborted: manifest.bobb not found")
	}
	if latest.Manifest.Revision != expected.Revision || latest.Manifest.CurrentGeneration != expected.CurrentGeneration {
		return 0, fmt.Errorf("orphan GC aborted: manifest revision changed (%d -> %d)", expected.Revision, latest.Manifest.Revision)
	}

	latestReferenced := make(map[string]struct{})
	for _, gen := range latest.Manifest.Generations {
		for _, db := range gen.Databases {
			latestReferenced[ObjectKeyV2(prefix, gen.GenerationID, db.ObjectID)] = struct{}{}
		}
	}

	deleted := 0
	for _, key := range candidates {
		if _, ref := latestReferenced[key]; ref {
			continue
		}
		if err := ctx.Err(); err != nil {
			return deleted, err
		}
		if err := obj.Delete(ctx, key); err != nil {
			return deleted, fmt.Errorf("orphan GC failed deleting %s: %w", key, err)
		}
		deleted++
		slog.Info("garbage collected orphan v2 backup object", "key", key)
	}
	return deleted, nil
}
