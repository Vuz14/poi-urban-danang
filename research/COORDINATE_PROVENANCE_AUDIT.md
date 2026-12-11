# Coordinate Provenance Audit

Scope: Google source-train full-context graph.

## Summary

- Source-train POIs: `3450`
- Unique coordinates: `1597`
- Coordinate groups with at least 2 POIs: `435`
- POIs in duplicate-coordinate groups: `2288`
- Zero-distance edge-rate reference: `0.475847`

Root cause: the duplicate coordinates are already present in the upstream
processed POI table (`dataset/processed/poi_processed_gmap.csv`) for matched
rows. Current-final preprocessing preserves those coordinates; it does not
delete, jitter, snap, or collapse them.

Large groups requested for audit: `211, 77, 74, 54, 49`.

## Important Limitation

Duplicate decisions are **not verified**. The audit records heuristic
similarity features and provenance evidence, but reviewer-controlled fields are
blank until a human review is completed.

## Outputs

- Detail CSV: `research/coordinate_provenance_groups.csv`
- Group summary CSV: `research/coordinate_provenance_group_summary.csv`
- Manifest: `results/phase_1d/coordinate_provenance_manifest.json`
