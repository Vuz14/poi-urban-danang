# Manifest Hash Migration

Phase 1D replaces embedded self-hash fields such as `manifest_sha256` with
adjacent `.sha256` sidecars.

Why: embedding a whole-file hash inside the same JSON file makes the hash stale
as soon as the field is written. Some Phase 1B/1C manifests therefore contained
stale self-hash values.

Policy:

- JSON manifests no longer store their own whole-file hash.
- The whole-file SHA-256 is written to `artifact_manifest.json.sha256`.
- Binary artifact hashes remain inside manifests when they refer to separate
  files, for example `.npz` graph or embedding artifacts.
- Cross-manifest references affected by this migration are refreshed.

Migration manifest:
`results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json`.
