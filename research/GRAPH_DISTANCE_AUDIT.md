# Graph Distance Audit

Generated: 2026-07-26T10:05:54 Asia/Saigon.

Scope: Google source-training nodes only from split `source_inductive_seed42_v1`.

Baseline predeclared graph: `k=10`, uncapped.

Source-derived capped variant:

- Cap: `2153.736` meters.
- Source: Google validation P95 kNN neighbor distance.
- Foody used for cap selection: `False`.

The canonical graph builder is the source of truth for component statistics.
The earlier readiness estimate reported Google k=5 as `78/839`, while the
canonical builder gives `79/829` on the full canonical graph because the final
builder symmetrizes directed kNN edges deterministically, removes self-loops,
and computes components from the serialized edge set rather than the earlier
rough readiness estimate.

Manifest: `results/phase_1b/distance_audit_manifest.json`.
CSV: `research/graph_distance_audit.csv`.
