# Implementation Plan: Hardened S3 Backup Encryption at Rest (`BOBB` v2)

All changes follow small, test-green increments per `GEMINI.md` and implement [`./spec.md`](./spec.md). Every numbered phase includes an inline mnemonic matching [`./spec.md`](./spec.md) and [`../db-backup_20260831/spec.md`](../db-backup_20260831/spec.md).

---

## Phase 1 (`objectstore-conditional-and-bounds`): ObjectStore Hardening for Safe Backup
- [x] Task: Bound reads and classify S3 404 errors in `internal/objectstore`
  - [x] Add `ErrNoSuchBucket` / preserve S3 XML `Code` in `APIError` (`internal/objectstore/client.go`, `get.go`) so `backup` distinguishes `NoSuchKey` from `NoSuchBucket`
  - [x] Enforce `<= 16 MiB` response read cap and max pagination / duplicate `NextContinuationToken` loop detection in `internal/objectstore/list.go`
  - [x] Add cancellation checks during `hashSeeker` in `internal/objectstore/put.go`
- [x] Task: Conditional PUT & ETag support in `internal/objectstore`
  - [x] Update `internal/objectstore/sigv4.go` to include `if-match` and `if-none-match` in canonical/signed headers whenever present on the request
  - [x] Add `GetWithETag` (or `ObjectRead` returning `Body` + exact quoted `ETag`) and `PutConditional` (`If-Match`, `If-None-Match`) in `internal/objectstore/{get,put}.go`
  - [x] Write unit tests in `internal/objectstore/{client_test,sigv4_test}.go` covering `NoSuchKey` vs `NoSuchBucket`, pagination loop rejection, conditional SigV4 signing, and `412 Precondition Failed` handling

## Phase 2 (`config-keys-and-rotation`): Backup Encryption Key Configuration & Rotation Validation
- [x] Task: Add dedicated `BACKUP_*` configuration and keyring loading in `internal/config`
  - [x] Add `BACKUP_ENCRYPTION_KEY`, `BACKUP_ENCRYPTION_KEY_FILE`, `BACKUP_DECRYPTION_KEYS`, `BACKUP_DECRYPTION_KEYS_FILE`, `BACKUP_ALLOW_LEGACY_V1`, `BACKUP_ALLOW_LEGACY_CI`, and `BACKUP_REQUIRE_EXISTING` to `internal/config/config.go`
  - [x] Enforce mutual exclusivity of inline vs `*_FILE`, private Unix permissions (`0600`/`0400`, reject `0077`), bounded file read (`<= 64 KiB`), single terminal newline/CRLF trim, strict 32-byte standard base64 decoding, and all-zero rejection
  - [x] Parse up to `8` historical keys into a keyring, rejecting duplicates and `kid` collisions, and compute deterministic `kid = SHA256("bob/backup/v2/kid" || key)[0:16]`
  - [x] Require `BACKUP_ENCRYPTION_KEY(_FILE)` whenever `S3Enabled()` is true while preserving trajectory-only configs (`TRAJECTORY_ENABLED=true`, `S3_BUCKET=""`)
  - [x] Write unit tests in `internal/config/config_test.go` covering validation failures, file permissions, symlink/non-regular file rejection, keyring limits, and secret redaction in errors

## Phase 3 (`bobb-v2-wire-and-aead`): `BOBB` v2 Wire Format, `HKDF-SHA256`, Full AAD & Legacy v1 Hardening
- [x] Task: Implement `BOBB` v2 header codec & `Keyring` in `internal/backup`
  - [x] Define fixed 108-byte `HeaderV2` (`Magic`, `Version=2`, `ArtifactType`, `CipherSuite=1`, `KDF=1`, `Compression`, `Flags=0`, `HeaderLen=108`, `ChunkSize=65536`, zero Argon2 fields/reserved bytes, 16-byte `KeyID`, 16-byte `Salt`, 12-byte `BaseNonce`, 16-byte `GenerationID`, 16-byte `ObjectID`) in `internal/backup/header.go`
  - [x] Implement strict header parsing rejecting unknown versions, invalid type/compression pairings (`snapshot` requires `gzip`, `manifest` requires `none`), non-zero reserved/Argon2 fields, and wrong lengths
  - [x] Implement `crypto/hkdf` key derivation (`bob/backup/v2/artifact || type || genID || objID`) and `Keyring` lookup by `kid` in `internal/backup/crypto.go`
- [x] Task: Implement authenticated chunk writer/reader with canonical AAD & strict EOF
  - [x] Pass full AAD (`"bob/backup/v2/chunk" || rawHeader || chunkIndex || ciphertextLen || finalFlag || len(logicalName) || logicalName`) to `AES-256-GCM` `Seal`/`Open`
  - [x] Enforce `finalFlag ∈ {0,1}`, exact `65536`-byte non-final plaintext chunks, `0..65535`-byte final chunk (empty final chunk on exact multiple), chunk index overflow protection, single final chunk, and physical `io.EOF` with zero trailing bytes
  - [x] Update `internal/backup/pipeline.go` to drain authenticated AEAD stream on `gzip.Reader` `EOF`, reject concatenated gzip members, enforce `5 GiB` plaintext limit with `limit+1` + EOF check on both encode and decode, and compute artifact SHA-256 + ciphertext size during streaming
- [x] Task: Harden legacy `BOBB` v1 read-only decoder
  - [x] Remove `init()` `os.Getenv("CI")` downgrade from `internal/backup/crypto.go`; replace with an explicit test-only parameter hook in `*_test.go` so CI stays fast without timing out on repeated `(15, 65536, 4)` Argon2id derivations
  - [x] Enforce strict `hdr[4] ∈ {0,1}`, trailing-byte rejection, and full gzip/AEAD drain for v1 reads
  - [x] Implement gated `BACKUP_ALLOW_LEGACY_CI` chunk-0 replay fallback `(1, 16384, 1)` after `(15, 65536, 4)` auth failure
  - [x] Write unit + mutation tests in `internal/backup/{header,crypto,pipeline}_test.go` covering every header byte/reserved field, AAD tampering, cross-DB/cross-gen swap, chunk reordering, truncation, trailing bytes, concatenated gzip, `5 GiB` boundary, key rotation, injected-fast-param v1 tests, and a single minimal golden v1 `(15, 65536, 4)` + legacy CI `(1, 16384, 1)` fixture test (avoiding repeated full-cost Argon2id runs under CI timeouts)

## Phase 4 (`encrypted-manifest-and-publication`): Encrypted `manifest.bobb`, Opaque Keys, Conditional Publication & Retention
- [ ] Task: Implement encrypted `manifest.bobb` codec & validator
  - [ ] Define v2 manifest schema (`version`, `revision`, `updated_at`, `current_generation`, `generations[]`, `databases[]` with `plaintext_size`, `ciphertext_size`, `sha256`) in `internal/backup/manifest.go`
  - [ ] Encrypt/decrypt `manifest.bobb` using `BOBB` v2 (`ArtifactType=2`, `Compression=0`, `logicalName="manifest.bobb"`) with `16 MiB` ciphertext/plaintext caps
  - [ ] Enforce schema invariants (valid UUIDv4s, validated DB names via `^bob\.db$|^townhall\.db$|^dm_[A-Za-z0-9_-]+\.db$`, unique names/IDs, monotonic revision, newest-first order, header/manifest `kid` & `generation_id` & `object_id` consistency)
- [ ] Task: Harden snapshot discovery and publication/pruning pipeline
  - [ ] Update `internal/backup/snapshot.go` to restrict targets to recognized DB patterns, reject symlinks/non-regular files, propagate `os.ReadDir` errors, verify SQLite magic header on all DBs, and respect `ctx`
  - [ ] Implement context-aware local advisory lock (`DATA_DIR/.bob-backup.lock`) shared by daemon and `--backup`
  - [ ] Update `internal/backup/scheduler.go` to remove skipped first tick, join background scheduler cleanly before shutdown backup, check `artF.Close()` errors, generate fresh `GenerationID`/`ObjectID` UUIDs for `<prefix>v2/<gen-uuid>/<obj-uuid>.bk`, publish `manifest.bobb` via `If-Match`/`If-None-Match` *before* pruning, handle ambiguous timeouts by re-reading `manifest.bobb`, and prune only generations dropped from the newly confirmed manifest
  - [ ] Implement safe orphan GC (`24h` grace period, strictly matching `v2/<uuid>/<uuid>.bk`, authenticated manifest + complete listing precondition, aborts on revision change or pagination anomaly, never runs during shutdown)
  - [ ] Write unit + fault-injection tests in `internal/backup/{manifest,snapshot,prune,scheduler}_test.go` covering `keep=1` upload failure, conditional PUT `412` conflict, ambiguous timeout recovery, deleted DB retention across generations, and orphan GC guards

## Phase 5 (`crash-safe-recovery-and-migration`): Crash-Safe Staged Recovery, Downgrade Protection & Offline Verify
- [ ] Task: Implement crash-safe staged restore & downgrade guards in `internal/backup/recover.go`
  - [ ] Reconcile empty-installation check (treat recognized `.db`, `-wal`, `-shm` as existing local state; unrelated `.db` files neither trigger backup nor suppress restore; warn if `bob.db` missing alongside existing DM DBs)
  - [ ] Enforce fail-closed downgrade protection: only confirmed `NoSuchKey` on `manifest.bobb` permits legacy v1 (`BACKUP_ALLOW_LEGACY_V1=true` + zero `v2/` objects) or fresh install (unless `BACKUP_REQUIRE_EXISTING=true`)
  - [ ] Implement `0700` staging dir (`DATA_DIR/.restore-staging`), `0600` temp files, exact `ciphertext_size` + `sha256` + `plaintext_size` verification, SQLite magic + read-only `PRAGMA quick_check` (`"ok"`), durable `.restore-journal.json` resume/reconcile on restart, atomic promotion, and directory `Sync()`
  - [ ] Write unit + crash-injection tests in `internal/backup/recover_test.go` covering path traversal (`../`), prefix escape, `NoSuchBucket` vs `NoSuchKey`, v2-objects-present downgrade block, partial-promotion restart recovery, `quick_check` failure, and legacy v1 migration
- [ ] Task: Wire config, CLI verification & documentation updates
  - [ ] Update `cmd/agent/main.go` to pass updated config/recovery options, ensure clean scheduler shutdown before final backup, and add minimal offline verify/decrypt flag (`--verify-backup` / `--restore-backup-dir` checking `manifest.bobb` + `PRAGMA integrity_check`)
  - [ ] Update `README.md` and `ROADMAP.md` to fix encryption descriptions (`AES-256-GCM / HKDF-SHA256`, `BOBB` v2, new `BACKUP_*` env vars) and document key rotation, key-loss recovery, and v1->v2 migration

## Phase 6 (`verification-and-minio-ci`): End-to-End MinIO Integration & `make check`
- [ ] Task: Expand integration & lifecycle tests
  - [ ] Update `internal/backup/integration_test.go` (build tag `integration`) against MinIO: v2 roundtrip (using fast `HKDF-SHA256` raw keys), opaque key listing verification (no `dm_*.db` names in bucket keys), conditional PUT `If-Match` conflict verification, key rotation + old key retirement, v1->v2 migration (using injected fast Argon2id params in CI), and interrupted-restore restart
  - [ ] Update `cmd/agent/lifecycle_test.go` for new `BACKUP_ENCRYPTION_KEY` config and offline verify CLI tests
- [ ] Task: Run full verification suite
  - [ ] Run `go test -tags=integration -race ./internal/backup/...` against MinIO
  - [ ] Run `make check` (`golangci-lint`, `go test -race`, `semgrep`, `osv-scanner`) and confirm 0 errors
