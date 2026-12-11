# Graph Phase 1D Results

Last updated: 2026-07-26 Asia/Saigon.

## Purpose

Phase 1D is an integrity repair pass after reviewing the Phase 1C bundle. It
does not run official five-seed training. It repairs evidence quality and makes
the official five-seed gate stricter.

## Commands

- `python graph_pipeline/export_category_mapping_review_sheet.py`
- `python graph_pipeline/audit_phase1d_coordinate_provenance.py`
- `python graph_pipeline/repair_phase1d_zero_distance_variants.py`
- `python graph_pipeline/build_phase1d_induction_variants.py`
- `python graph_pipeline/run_phase1d_convergence_audit.py`
- `python scripts/write_phase1d_manifest_sidecars.py`
- `python scripts/verify_phase1d_artifacts.py`

## Category Review Repair

Phase 1C's previous category "manual validation" is deprecated as validation
evidence because reviewer labels were auto-copied from automatic labels.

Phase 1D created a real review sheet with reviewer-controlled fields left
blank:

- Review sheet: `research/category_mapping_human_review_sheet_v1.csv`
- Rows: `615`
- Google primary stratified rows: `240`
- Foody primary rows: `215`
- Risk keywords oversampled: `mi`, `com`, `store`, `fast`, `cua hang`

Status: `PENDING_HUMAN_REVIEW`.

## Coordinate Provenance

Source-train full-context graph:

| Measure | Value |
| --- | ---: |
| Source-train POIs | 3450 |
| Unique coordinates | 1597 |
| Coordinate groups with >=2 POIs | 435 |
| POIs in duplicate-coordinate groups | 2288 |
| Zero-distance edge-rate reference | 0.475847 |

Large groups requested by review:

| Group size | Coordinate | Provenance explanation |
| ---: | --- | --- |
| 211 | `15.9911909,108.1370621` | duplicate coordinates already present upstream |
| 77 | `16.0662155,108.1045990` | duplicate coordinates already present upstream |
| 74 | `16.0617619,108.2340469` | duplicate coordinates already present upstream |
| 54 | `15.9438162,108.2554703` | duplicate coordinates already present upstream |
| 49 | `15.9612169,108.1398849` | duplicate coordinates already present upstream |

Conclusion: the coordinate duplication is already present in
`dataset/processed/poi_processed_gmap.csv` for matched rows. Current-final
preprocessing preserves the coordinates; it does not delete, jitter, snap, or
collapse them.

Duplicate decisions remain pending human review.

## Zero-Distance Variant Repair

Active variants:

- `raw_full_context_with_zero_edge_attributes`
- `heuristic_candidate_duplicate_collapsed_graph`

Deprecated Phase 1C names:

- `verified_duplicate_collapsed_graph`: deprecated because no human verification
  evidence exists.
- `raw_zero_attr_graph`: deprecated as a separate variant because it had the
  same SHA-256 as the raw graph.

No edge-attribute ablation is active because the current GraphSAGE and
CustomGATv2 baselines do not consume `edge_attr` in message passing.

## Manifest Hash Migration

Phase 1D migrated managed manifests to sidecar hashing:

- Policy: `artifact_manifest.json` plus `artifact_manifest.json.sha256`
- Managed manifests: `20`
- Embedded self-hash fields such as `manifest_sha256` are no longer used.

Migration manifest:
`results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json`.

## Source-Only Convergence Audit

Config: `configs/graph_phase1d_convergence_audit.yaml`.

Foody was not loaded.

| Model | Best epoch | Stopped epoch | Touched max epoch | Source-val macro-F1 | Source-test macro-F1 at best |
| --- | ---: | ---: | --- | ---: | ---: |
| mlp | 58 | 68 | false | 0.893690 | 0.900490 |
| graphsage | 49 | 59 | false | 0.875885 | 0.891405 |
| custom_gatv2 | 27 | 37 | false | 0.846734 | 0.838349 |

All models early-stopped before `max_epochs=100`.

## Induction Protocol

Primary protocol is now named `split_isolated_inductive`.

Secondary source-only variant created:
`train_reference_inductive`.

Foody must not be used to choose between induction protocols.

## Semantic Verifier

Verifier:
`results/phase_1d/phase1d_artifact_verification.json`.

Result: `all_passed=false`.

Failing gates:

- `human_category_validation_complete`
- `large_coordinate_groups_have_human_duplicate_decision`

All technical integrity checks passed.

## Phase 1D-Close Updates

Official config updated from the source-only convergence audit:

- MLP, GraphSAGE, and CustomGATv2 now use `max_epochs=100`.
- MLP, GraphSAGE, and CustomGATv2 now use `patience=10`.
- Updated config SHA-256:
  `bcd8f7f8a9ecb58a2214bdc03a9989fc86fc9185dc2e44606bf8a68841053e43`.

Human review packet created:
`results/phase_1d_close/human_review_packet.zip`.

The packet contains only:

- category review sheet;
- category instructions;
- coordinate group review sheet;
- coordinate instructions;
- review packet manifest.

Official five-seed remains NO-GO until those review sheets are completed.
