# Specification: Hardened S3 Backup Encryption at Rest (`BOBB` v2 + Encrypted Manifest + Opaque Keys)

## Overview & Current State

Bob's existing S3 backup track ([`db-backup_20260831`](../db-backup_20260831/spec.md)) already encrypts individual SQLite database snapshots client-side before upload using gzip + 64 KiB chunked AES-256-GCM with an Argon2id key derived from `SECRET` / `AUTH_SECRET` and a `BOBB` v1 header ([`internal/backup/crypto.go`](../../../internal/backup/crypto.go), [`internal/backup/header.go`](../../../internal/backup/header.go), [`internal/backup/pipeline.go`](../../../internal/backup/pipeline.go)).

However, an end-to-end audit of `internal/backup`, `internal/objectstore`, `internal/config`, and `cmd/agent/main.go` (conducted jointly with `codex` / `gpt-6.3-astra` in read-only pair review) identified critical confidentiality, integrity, and operational reliability gaps:

### Audited Gaps in Current Implementation

- **`Gap #1 (plaintext unauthenticated manifest)`** ([`manifest.go`](../../../internal/backup/manifest.go), [`recover.go`](../../../internal/backup/recover.go)): `manifest.json` is stored in plaintext with zero authentication. Any bucket reader learns all database filenames (including `dm_<chatID>.db`), timestamps, and byte sizes; any bucket writer can swap, roll back, or inject entries. Worse, `recover.go:80` passes manifest-supplied `dbName` directly to `filepath.Join(cfg.DataDir, dbName)` and `entry.Key` directly to `obj.Get`, enabling `../` path traversal and arbitrary file overwrite with decrypted contents.
- **`Gap #2 (unauthenticated header and chunk framing)`** ([`crypto.go`](../../../internal/backup/crypto.go), [`header.go`](../../../internal/backup/header.go)): `aead.Seal`/`Open` pass `nil` AAD. The `BOBB` v1 header (`version`, `salt`), `chunkLen`, `isLast` (`hdr[4]`), and logical database identity are unauthenticated. Flipping `hdr[4]` (`0 -> 1`) can truncate a stream at a gzip boundary or non-`{0,1}` values are silently treated as `false`, trailing bytes after `isLast` are ignored, and valid chunks/artifacts cannot detect cross-database or cross-generation substitution.
- **`Gap #3 (unrecorded Argon2id params and CI downgrade hazard)`** ([`crypto.go`](../../../internal/backup/crypto.go), [`cmd/agent/main.go`](../../../cmd/agent/main.go)): Argon2id parameters (`time=15`, `mem=64 MiB`, `threads=4`) are absent from the `BOBB` v1 header, and `init()` silently downgrades to `time=1`, `16 MiB`, `threads=1` whenever `CI != ""`. That `CI` override was originally added because normal `(15, 65536, 4)` Argon2id derivations time out under CI runner CPU budgets, but coupling KDF parameters to `os.Getenv("CI")` makes artifacts created with `CI` set undecryptable without `CI` (and vice versa). Running Argon2id once per database also consumes significant CPU/memory against the 30s shutdown backup timeout (`cmd/agent/main.go:337`) as `dm_*.db` count grows.
- **`Gap #4 (single static secret without rotation or file input)`** ([`config.go`](../../../internal/config/config.go)): Backup encryption reuses `SECRET` / `AUTH_SECRET` directly with no `*_FILE` secret loading, no key-strength validation, no `kid`, no historical decryption keyring for rotation, and no offline verification/decryption tooling.
- **`Gap #5 (plaintext S3 object keys)`** ([`scheduler.go`](../../../internal/backup/scheduler.go)): Object keys `<prefix><dbName>/<timestamp>.bk` expose `dm_<chatID>.db` participant names, backup cadence, and per-DB sizes via `ListObjectsV2`, even if the manifest were encrypted.
- **`Gap #6 (unsafe publication, pruning, and concurrency)`** ([`scheduler.go`](../../../internal/backup/scheduler.go), [`prune.go`](../../../internal/backup/prune.go)):
  - Pruning executes *inside* the upload loop before `PutManifest`; with `S3_BACKUP_KEEP=1`, a subsequent upload or manifest PUT failure leaves `manifest.json` pointing to deleted objects.
  - Second-resolution timestamps (`20060102T150405Z`) collide on rapid backups; separate daemon and `--backup` processes hold independent in-memory mutexes and can overwrite objects, drop manifest updates, or prune each other's backups.
  - The scheduler merges entries indefinitely into the old manifest (deleted DBs resurrect forever) and discards the first ticker firing (delaying the first periodic backup to `2 * interval`).
  - `Scheduler.DoBackup` ignores context cancellation in mutex wait, compression, KDF, and pre-upload hashing, and discards `artF.Close()` errors.
- **`Gap #7 (fragile recovery, 5 GiB truncation, and 404 misclassification)`** ([`recover.go`](../../../internal/backup/recover.go), [`pipeline.go`](../../../internal/backup/pipeline.go), [`snapshot.go`](../../../internal/backup/snapshot.go), [`objectstore/get.go`](../../../internal/objectstore/get.go), [`objectstore/list.go`](../../../internal/objectstore/list.go)):
  - `pipeline.go:101` uses `io.CopyN(..., 5<<30)` without checking whether additional compressed/decompressed bytes remain; at exactly 5 GiB, gzip trailer/AEAD EOF verification is bypassed and oversized snapshots restore truncated.
  - `recover.go` promotes DBs one file at a time; a mid-restore failure leaves partial `.db` files on disk, causing the next startup to see an existing `.db` and silently skip recovery of remaining DBs. (Also reconciles the `db-backup_20260831` spec wording "any database is missing" vs implementation "skip if any `.db` exists".)
  - `manifest.go` treats every HTTP `404` as `ErrNotFound` -> fresh install, conflating `NoSuchBucket` or deleted manifests with an empty bucket, and reads manifest/list responses with unbounded `io.ReadAll` and unbounded pagination.
  - `snapshot.go` follows symlinks, ignores `os.ReadDir` errors, skips SQLite header checks on standard DBs, and accepts unrelated `*.db` files.
  - Documentation drift: [`ROADMAP.md`](../../../ROADMAP.md#L41) describes `Argon2id/Blake2b` instead of `AES-256-GCM`, and [`README.md`](../../../README.md#L12) calls database encryption "optional".

---

## Threat Model

### Protected Against
- **Passive bucket/storage readers:** Compromised S3 credentials with read access, leaked bucket snapshots, or curious storage operators cannot read database contents, table structures, database filenames (`dm_*.db`), or retention history.
- **Active bucket writers (forgery, tampering, truncation, splicing, path traversal):** Any bit flip, chunk reordering, truncation, trailing bytes, cross-database swap, cross-generation splicing, or malicious manifest path injection is cryptographically rejected before any bytes are promoted into `DATA_DIR`.
- **Cross-deployment credential blast radius:** Separating backup encryption keys (`BACKUP_ENCRYPTION_KEY`) from `SECRET` / `AUTH_SECRET` prevents session/auth secret exposure from compromising backup archives (and vice versa), while supporting rotation without re-encrypting retained snapshots.

### Explicit Limitations & Non-Goals
- **Compromised live Bob host:** Because Bob supports unattended startup recovery when local databases are missing, the running service host necessarily holds a decryption key in memory or mounted secret files. A host attacker with root/process access can read live `.db` files and active backup keys.
- **Rollback / deletion by a bucket writer without external state:** Authenticated manifests (`manifest.bobb`) detect *forgery* and *partial rollback* across generation/manifest objects, but a malicious bucket writer who retains an older valid `(manifest.bobb, v2/<old-gen>/*)` pair or deletes the entire bucket cannot be detected without external trusted state. Bob mitigates accidental/silent wipe via `BACKUP_REQUIRE_EXISTING=true` and documents external object-lock/versioning recommendations.
- **Availability, traffic analysis, and ciphertext size leakage:** Total blob count, backup cadence, and approximate compressed database sizes remain observable at the S3 object layer.

---

## Options Evaluated & Decision Rationale

| Option | Summary | Assessment | Decision |
| --- | --- | --- | --- |
| **Option A: Harden `BOBB` (`BOBB` v2)** | Fixed 108-byte v2 header, AES-256-GCM with full header + chunk + logical-name AAD, HKDF-SHA256 per-artifact keys from a 32-byte master key, encrypted `manifest.bobb`, key rotation, read-only v1 compatibility. | Zero new dependencies (`crypto/hkdf` is in Go 1.27 stdlib); full control over AAD binding (`dbName`, `generation_id`, `object_id`, `chunkIndex`, `finalFlag`); straightforward read-only v1 fallback. | **Selected (Primary)** |
| **Option B: Migrate to `age` (`filippo.io/age`)** | Replace custom streaming AEAD with `age` (`scrypt` or X25519 recipients); keep v1 reader. | Audited format and native multi-recipient X25519 offline DR, *but* adds vendored dependency, `scrypt` is slow on weak VMs, unattended startup recovery still requires an online X25519 identity, and anyone with the public recipient can forge valid blobs—so `manifest.bobb` authenticity still requires solving separately. | **Rejected** for this track (revisit only if asymmetric offline-only DR is demanded later) |
| **Option C: S3 Server-Side Encryption (SSE)** | Add `x-amz-server-side-encryption` (`AES256`, `aws:kms`) or `SSE-C` headers in `internal/objectstore/sigv4.go`. | Provider-dependent; `SSE-S3` does not protect against authorized bucket readers or S3 provider access; `SSE-C` requires TLS + careful redirect/header handling across S3/MinIO/R2. | **Deferred** to [`BACKLOG.md`](../../../BACKLOG.md) as optional defense-in-depth |
| **Option D: Opaque Metadata-Hiding Keys** | Store blobs at `<prefix>v2/<generation-uuid>/<object-uuid>.bk` mapped exclusively inside encrypted `manifest.bobb`. | Eliminates `dm_*.db` name leakage from `ListObjectsV2` and avoids second-resolution key collisions. Uses `github.com/google/uuid` already in `go.mod`. | **Selected (Combined with Option A)** |

### Scope-Control Decision from Pair Review
- New `BOBB` v2 writes use a **raw 32-byte master key** (`BACKUP_ENCRYPTION_KEY` / `BACKUP_ENCRYPTION_KEY_FILE`) with per-artifact `HKDF-SHA256` (zero Argon2id overhead during shutdown backups), rather than introducing a brand-new password-mode v2 writer in the initial track.
- Legacy `BOBB` v1 (`SECRET` / `AUTH_SECRET`) remains supported **read-only** under an explicit migration toggle (`BACKUP_ALLOW_LEGACY_V1`, plus `BACKUP_ALLOW_LEGACY_CI` for historical CI fixtures), cleanly decoupled from runtime `os.Getenv("CI")`.

---

## Functional Requirements

### 1. `BOBB` v2 Binary Envelope & Cryptographic Specification

Both encrypted database snapshots (`<prefix>v2/<generation-uuid>/<object-uuid>.bk`) and encrypted manifests (`<prefix>manifest.bobb`) share a single fixed **108-byte** big-endian binary header:

| Offset | Bytes | Field | Value / Rules |
| --- | --- | --- | --- |
| `0` | `4` | `Magic` | ASCII `BOBB` (`0x42 0x4F 0x42 0x42`) |
| `4` | `1` | `Version` | `2` |
| `5` | `1` | `ArtifactType` | `1` = snapshot, `2` = manifest |
| `6` | `1` | `CipherSuite` | `1` = `AES-256-GCM` (16-byte auth tag) |
| `7` | `1` | `KDF` | `1` = `HKDF-SHA256` (raw 32-byte master key) |
| `8` | `1` | `Compression` | `0` = none (required for manifest), `1` = gzip (required for snapshot) |
| `9` | `1` | `Flags` | `0` (reserved; non-zero rejected) |
| `10` | `2` | `HeaderLen` | `108` (exact match required) |
| `12` | `4` | `ChunkSize` | `65536` (64 KiB plaintext chunk size) |
| `16` | `4` | `Argon2Time` | `0` for `KDF=1` (non-zero rejected) |
| `20` | `4` | `Argon2MemKiB` | `0` for `KDF=1` (non-zero rejected) |
| `24` | `1` | `Argon2Threads` | `0` for `KDF=1` (non-zero rejected) |
| `25` | `3` | `Reserved1` | All zero (non-zero rejected) |
| `28` | `16` | `KeyID` (`kid`) | `SHA256("bob/backup/v2/kid" \|\| masterKey)[0:16]` |
| `44` | `16` | `Salt` | Cryptographically random 16 bytes (shared per generation, fresh on every run/manifest write) |
| `60` | `12` | `BaseNonce` | Independent cryptographically random 12 bytes per artifact |
| `72` | `16` | `GenerationID` | Raw 16-byte UUIDv4 |
| `88` | `16` | `ObjectID` | Raw 16-byte UUIDv4 (independent per snapshot and every `manifest.bobb` write) |
| `104` | `4` | `Reserved2` | All zero (non-zero rejected) |

#### Key Derivation (`crypto/hkdf` stdlib)
- `info = "bob/backup/v2/artifact" || ArtifactType (1B) || GenerationID (16B) || ObjectID (16B)`
- `artifactKey = HKDF-SHA256(masterKey, Salt, info, 32)`
- Every backup run generates a fresh `GenerationID` and `Salt`. Every snapshot and every `manifest.bobb` upload generates a fresh `ObjectID` and `BaseNonce`, ensuring `(artifactKey, BaseNonce)` is never reused.

#### Chunk Framing & Associated Data (AAD)
Each chunk immediately follows the 108-byte header:
- `uint32 ciphertextLen` (big-endian; includes 16-byte GCM tag; bounded to `[16, ChunkSize + 16]` for final chunk and exact `ChunkSize + 16` for non-final chunks)
- `uint8 finalFlag` (strictly `0` or `1`; any other value rejected immediately)
- `[]byte ciphertextWithTag`

Per-chunk nonce and AAD:
- `chunkNonce = BaseNonce[0:4] || BE64(BE64Decode(BaseNonce[4:12]) ^ chunkIndex)` (starting at `chunkIndex = 0`; overflow past `uint64` max fails)
- `AAD = "bob/backup/v2/chunk" || rawHeader[0:108] || BE64(chunkIndex) || BE32(ciphertextLen) || uint8(finalFlag) || BE16(len(logicalName)) || logicalName`
  - `logicalName` is the validated database filename in UTF-8 (e.g., `bob.db`, `townhall.db`, `dm_user1.db`) supplied from the authenticated manifest (never from an unauthenticated S3 key), or literal `"manifest.bobb"` for manifests.
- **Stream termination rules:**
  - Non-final chunks (`finalFlag == 0`) must decrypt to exactly `65,536` bytes.
  - Final chunk (`finalFlag == 1`) decrypts to `0..65,535` bytes (if total plaintext is an exact multiple of `65,536`, emit an empty authenticated final chunk).
  - Decoder must verify `finalFlag == 1` was seen, require physical `io.EOF` immediately after the final chunk (reject trailing bytes), reject concatenated gzip members, and drain the full authenticated AEAD stream even after `gzip.Reader` returns `io.EOF`.

#### Legacy `BOBB` v1 Read-Only Compatibility
- Freeze `BOBB` v1 as **read-only**. Remove the `init()` `os.Getenv("CI")` Argon2id downgrade from production code—keeping CI fast without runtime env coupling by:
  1. Using `HKDF-SHA256` (zero Argon2id cost) for all new `BOBB` v2 writes and tests.
  2. Injecting lightweight Argon2id parameters via an explicit test-only hook (never `os.Getenv("CI")`) for repeated legacy v1 unit, mutation, and integration tests, since full `(15, 65536, 4)` derivations time out on CI runners when run repeatedly.
  3. Limiting full-cost `(15, 65536, 4)` verification in default CI runs to a single minimal golden-fixture test (gating any repeated/fuzz full-cost v1 derivations behind `-short` / `testing.Short()` or injected fast params).
- Legacy v1 decryption tries historical production params `(15, 65536, 4)` first. Only if `BACKUP_ALLOW_LEGACY_CI=true` and chunk `0` fails AEAD auth, retry chunk `0` once using `(1, 16384, 1)` from a bounded replay buffer (never retry mid-stream errors).
- Legacy v1 recovery also enforces strict `hdr[4] ∈ {0,1}`, trailing-byte rejection, complete gzip EOF draining, and path-traversal/prefix validation.

---

### 2. Key Management, Configuration & Rotation (`internal/config`)

#### Environment Variables & Precedence
- `BACKUP_ENCRYPTION_KEY` / `BACKUP_ENCRYPTION_KEY_FILE`: Active base64-encoded (standard padded) 32-byte master key used for all `BOBB` v2 writes and decryption.
- `BACKUP_DECRYPTION_KEYS` / `BACKUP_DECRYPTION_KEYS_FILE`: Optional JSON array of up to `8` historical base64-encoded 32-byte master keys retained for decryption during key rotation (matched by 16-byte `kid`).
- `BACKUP_ALLOW_LEGACY_V1` (bool, default `false`): Explicitly permits fallback to legacy `manifest.json` + `BOBB` v1 recovery using `SECRET` / `AUTH_SECRET` when no `manifest.bobb` exists.
- `BACKUP_ALLOW_LEGACY_CI` (bool, default `false`): Permits `BOBB` v1 fallback to historical CI Argon2id parameters on chunk-0 auth failure.
- `BACKUP_REQUIRE_EXISTING` (bool, default `false`): Disaster-recovery strict mode; refuses fresh empty-bucket startup if `manifest.bobb` returns `NoSuchKey` (and no legacy fallback applies).
- `SECRET` / `AUTH_SECRET`: Retained solely for legacy v1 decryption (when `BACKUP_ALLOW_LEGACY_V1=true`) and existing config compatibility outside S3 backups.

#### Validation Rules
- Mutually exclusive inline vs `*_FILE` per setting (`BACKUP_ENCRYPTION_KEY` vs `BACKUP_ENCRYPTION_KEY_FILE`; `BACKUP_DECRYPTION_KEYS` vs `BACKUP_DECRYPTION_KEYS_FILE`).
- Strict base64 decoding to exactly `32` bytes; reject all-zero 32-byte keys.
- `*_FILE` reads: require regular file (reject symlinks/directories/devices if unsafe), reject group/world-readable permissions on Unix (`mode & 0o077 != 0`), bound file read size (e.g. `<= 64 KiB`), strip at most one trailing `\n` or `\r\n`.
- Historical keyring: max `8` keys; reject invalid keys, duplicates, and `kid` collisions.
- When `S3Enabled()` is true: require `BACKUP_ENCRYPTION_KEY(_FILE)` (no silent fallback to `SECRET` for new v2 writes). Preserve trajectory-only configurations (`TRAJECTORY_ENABLED=true`, `S3_BUCKET=""`) without requiring backup encryption keys.
- Never log key material, base64 strings, or secret contents in logs or returned errors (only non-secret 16-byte hex `kid`).

#### Key Rotation Procedure
1. Add the outgoing active key to `BACKUP_DECRYPTION_KEYS(_FILE)`.
2. Set the new 32-byte key in `BACKUP_ENCRYPTION_KEY(_FILE)`.
3. Restart / run `--backup`: Bob writes a new generation encrypted with the new active `kid` and re-encrypts `manifest.bobb` under the new active `kid` (historical generations in `manifest.bobb` retain their original `kid`).
4. Retire the old key from `BACKUP_DECRYPTION_KEYS` only after retained generations referencing that `kid` have aged out past `S3_BACKUP_KEEP`.

---

### 3. Opaque S3 Layout, Encrypted `manifest.bobb`, Publication & Retention

#### S3 Object Key Layout
- Active v2 manifest: `<prefix>manifest.bobb`
- Active v2 blobs: `<prefix>v2/<generation-uuid>/<object-uuid>.bk` (canonical lowercase UUIDv4 strings)
- Legacy v1 (read-only during migration): `<prefix>manifest.json` and `<prefix><dbName>/<timestamp>.bk`

#### `manifest.bobb` Plaintext Schema (Bounded to `16 MiB` Encrypted & Plaintext)
```json
{
  "version": 2,
  "revision": 42,
  "updated_at": "2026-12-17T10:30:00Z",
  "current_generation": "a7268258-fb97-4573-9dde-ac9f846de300",
  "generations": [
    {
      "generation_id": "a7268258-fb97-4573-9dde-ac9f846de300",
      "created_at": "2026-12-17T10:30:00Z",
      "kid": "0123456789abcdef0123456789abcdef",
      "databases": [
        {
          "name": "bob.db",
          "object_id": "28d3f64f-255b-48de-85b3-0f7b9968de36",
          "plaintext_size": 1048576,
          "ciphertext_size": 217856,
          "sha256": "<64 lowercase hex chars>"
        }
      ]
    }
  ]
}
```
- **Validation:** Enforce `version == 2`, monotonic `revision`, `current_generation` matches `generations[0].generation_id`, newest-first ordering, unique generation IDs, valid lowercase UUIDv4s, unique validated database names per generation, valid 64-char hex `sha256`, bounded entry counts, and exact match between manifest metadata (`kid`, `generation_id`, `object_id`, `ciphertext_size`) and the blob's authenticated `BOBB` v2 header.
- **No arbitrary paths:** Restore constructs `<prefix>v2/<generation_id>/<object_id>.bk` strictly from validated UUIDs; no arbitrary S3 key paths are stored or honored.

#### Retention & Complete-Generation Semantics
- `S3_BACKUP_KEEP=N` retains the newest **`N` complete successful generations** (including `current_generation`).
- Each generation is a fresh full inventory of currently discovered databases (no carrying forward deleted DBs). Deleted `dm_*.db` databases remain recoverable from older retained generations until those generations age out.
- Hard plaintext snapshot limit: enforce `maxSnapshotBytes` (`5 GiB`) *before* upload (as well as during decode with `limit+1` + EOF check).

#### Single-Writer Coordination, Conditional Publication & Safe Pruning
- **Same-host exclusive lock:** Acquire a context-aware advisory file lock under `DATA_DIR` (e.g., `DATA_DIR/.bob-backup.lock`) shared between the daemon scheduler and `--backup` CLI invocations.
- **Publish-then-prune protocol:**
  1. `GET` `<prefix>manifest.bobb` with ETag (`If-Match` precondition baseline); if `NoSuchKey`, initialize revision `1` (`If-None-Match: *`).
  2. Snapshot each discovered DB sequentially (`VACUUM INTO`), compute ciphertext SHA-256 + byte sizes during `EncodeSnapshot` (streaming directly via seekable temp file without holding full DB in RAM), check `artF.Close()` errors, and `Put` to `<prefix>v2/<gen-uuid>/<obj-uuid>.bk`.
  3. Build new `manifest.bobb` (prepending the new generation, truncating `generations` to `S3_BACKUP_KEEP`), encrypt with fresh `ObjectID`/`Salt`/`BaseNonce`, and upload using conditional PUT (`If-Match: <prior-etag>` or `If-None-Match: *`).
  4. On `412 Precondition Failed` / `409 Conflict`, abort immediately without pruning. On ambiguous timeout, re-GET `manifest.bobb` and verify `(generation_id, manifest object_id)` before declaring success.
  5. **Only after confirmed manifest publication**, delete objects belonging to generations dropped from the previous authenticated manifest (and never delete objects still referenced by any retained generation).
- **Orphan garbage collection:** Separate from normal retention; runs only under the exclusive local lock outside shutdown (`DoBackup` periodic / explicit maintenance), only when `manifest.bobb` was retrieved and authenticated, deletes only strictly matching `<prefix>v2/<uuid>/<uuid>.bk` objects older than a conservative grace period (`24h`) that are unreferenced by any retained generation, and aborts on list truncation/pagination anomalies or concurrent manifest revision change. Formally document **single-writer-host per repository** semantics.
- **Scheduler fixes:** Remove the skipped first tick in `Scheduler.Run` (or make initial delay explicit/tested), stop/join the background scheduler before running the bounded shutdown backup, and propagate `ctx` through locking, snapshot/compression, and seekable SHA-256 hashing.

---

### 4. Safe Discovery, Crash-Safe Recovery & Migration

- **Strict DB discovery (`snapshot.go` & `recover.go`):**
  - Recognize strictly `bob.db`, `townhall.db`, and `^dm_[A-Za-z0-9_-]+\.db$` (matching `internal/memory.SanitizeChatID`).
  - Reject symlinks, directories, and non-regular files; propagate `os.ReadDir` errors; verify SQLite magic header (`"SQLite format 3\x00"`) on all discovered files (including `bob.db`/`townhall.db`).
  - Treat leftover `-wal` / `-shm` files for recognized DBs as existing local state.
- **Spec clarification (empty-installation recovery):**
  - Reconcile the `db-backup_20260831` spec vs implementation discrepancy: automatic recovery runs **only on an empty Bob installation** (zero recognized local `.db`/`-wal`/`-shm` files) OR when an interrupted-restore journal exists. If any recognized local DB exists without an active restore journal, preserve local state and skip remote restore (logging a warning if `bob.db` is absent) rather than mixing unrelated local and remote generations.
- **Crash-safe staged restore:**
  1. Fetch and authenticate `manifest.bobb` completely (or `manifest.json` only if `NoSuchKey` on `manifest.bobb`, `BACKUP_ALLOW_LEGACY_V1=true`, and **zero** `v2/` objects exist in the bucket).
  2. Create a private `0700` staging directory on the `DATA_DIR` filesystem (`DATA_DIR/.restore-staging`).
  3. Stream each DB to a `0600` staged file, verifying exact `ciphertext_size`, artifact `sha256`, AEAD chunk/EOF termination, `plaintext_size` (`limit+1` read check), SQLite magic, and read-only `PRAGMA quick_check` (`== "ok"` single row), closing all DB handles before promotion.
  4. `Sync()` staged files and write a durable restore journal (`DATA_DIR/.restore-journal.json`) recording `generation_id` and destination inventory.
  5. Atomically rename staged DBs into `DATA_DIR`, `Sync()` `DATA_DIR`, remove the restore journal and staging directory only after all files succeed.
  6. On restart, if `.restore-journal.json` exists, resume/reconcile that exact generation (fail closed on mismatch or ambiguity) rather than skipping recovery due to partial promotion.
- **Downgrade & 404 safety:**
  - `objectstore.Get` and `FetchManifest` distinguish confirmed S3 `NoSuchKey` from `NoSuchBucket`, `403`, malformed XML, or transport errors.
  - If `manifest.bobb` returns `NoSuchKey` while any `v2/` object exists, **fail closed** (refuse fresh install and refuse v1 downgrade).
  - Never fall back from an unauthenticated/corrupt `manifest.bobb` to plaintext `manifest.json`.
  - If `BACKUP_REQUIRE_EXISTING=true`, fail closed when `manifest.bobb` is `NoSuchKey`.

---

### 5. `internal/objectstore` Hardening (Scoped to Safe Backup) & CLI / Docs

- **`objectstore` additions required by backup:**
  - Bound `List` XML body size (`<= 16 MiB` per page) and max pagination iterations, and detect repeated `NextContinuationToken` loops.
  - Bound `Manifest` GET body reads (`<= 16 MiB`).
  - Surface S3 XML `<Code>` cleanly so `backup` distinguishes `NoSuchKey` from `NoSuchBucket`.
  - Expose `ETag` from `Get` (or `GetWithMetadata`) and add conditional `PutIfMatch` / `PutIfNoneMatch` (`If-Match`, `If-None-Match`) with `if-match` / `if-none-match` signed in `sigv4.go`.
  - Make `seekableBody` pre-hashing (`hashSeeker`) cancellation-aware on `ctx`.
- **Minimal offline verify/decrypt CLI (`cmd/agent` or `cmd/bob`):**
  - Support verifying a `manifest.bobb` / `.bk` archive (including `PRAGMA integrity_check` or offline restore to a target directory) using the configured key(s), or clearly document `--backup-verify` / `--restore-from-backup` flag scope in Phase 5.
- **Documentation updates:**
  - Fix [`README.md`](../../../README.md) (update encryption description from "optional" to required AES-256-GCM `BOBB` v2 + new `BACKUP_*` env vars) and [`ROADMAP.md`](../../../ROADMAP.md#L41) (replace "Argon2id/Blake2b" with `AES-256-GCM / HKDF-SHA256` and document `BOBB` v2).
  - Document key rotation, key-loss consequences, and legacy v1 -> v2 migration procedure.

---

## Non-Functional Requirements

- **Bounded Memory & Streaming:** Constant memory footprint during snapshot compression, encryption, SHA-256 hashing, and decryption (`64 KiB` chunks; seekable temp files for S3 `Put`; bounded manifest/list reads `<= 16 MiB`).
- **Fail-Closed Cryptography & Recovery:** Any auth failure, unknown `kid`, malformed framing, trailing byte, digest mismatch, or `quick_check` failure aborts cleanly without touching live `DATA_DIR` databases.
- **Zero Secret Leakage:** Never emit keys, passphrases, or `SECRET` values in logs, metrics, or error strings.
- **Quality Gates:** Full compliance with `make check` (`golangci-lint`, `go test -race`, `semgrep`, `osv-scanner`) and MinIO `integration` tests (including conditional PUT conflict verification).

---

## Out of Scope & Follow-Up Sidequests

The following items are intentionally excluded from this track and tracked as follow-up candidates in [`BACKLOG.md`](../../../BACKLOG.md):
1. **Trajectory S3 export encryption** (`internal/trajectory/exporter.go` currently uploads plaintext JSON).
2. **Optional S3 Server-Side Encryption (`SSE-S3` / `SSE-KMS` / `SSE-C`)** headers in `internal/objectstore`.
3. **Multipart S3 uploads** and generalized `> 5 GiB` object transport.
4. **Multi-host distributed writer leases** and multi-host concurrent orphan garbage collection.
5. **External rollback checkpoints / S3 Object Lock integration** for strong rollback prevention against compromised bucket writers.
6. **Legacy v1 bucket object cleanup CLI** (scrubbing historical cleartext `<dbName>/` prefixes and bucket version history after v2 migration).
