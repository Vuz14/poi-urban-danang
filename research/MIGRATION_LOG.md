# Migration Log

Last updated: 2026-07-26 Asia/Saigon.

## Structural changes

- Added `src/common/paths.py`, `src/common/reproducibility.py`, and
  `src/common/geo.py`.
- Replaced `utlis/geo_utils.py` with a compatibility wrapper that re-exports
  `src.common.geo` symbols.
- Added schema validation in `src/data/schemas.py` and `src/data/validation.py`.
- Reworked `src/data/dataset.py` to preserve public API while adding:
  schema validation, typed image-load failures, small-fixture nearest-neighbor
  safety, and modality masks.
- Added `src/preprocessing/` modules for cleaning, image acquisition, void
  sampling, manifest handling, and deterministic pipeline orchestration.
- Added `pipelines/preprocess.py` and `configs/preprocess.yaml`.
- Added `src/features/agent_representation.py` and routed duplicated agent
  utilities through it.
- Added `scripts/rebuild_clean_dataset_v2.py` for audited current-final CSV
  rebuilds.
- Added `scripts/run_v4_current_final_baseline.py` to rerun V4 into unique
  Phase 0.5 result directories without overwriting legacy outputs.
- Added `src/data/image_lookup.py` with explicit `legacy` and `canonical`
  POI image lookup modes.
- Added Phase 1A POI-only graph modules under `src/graph/` and thin
  orchestration scripts under `graph_pipeline/`.
- Added `scripts/audit_poi_image_keys.py`,
  `scripts/build_category_mapping_v1_report.py`, and
  `scripts/run_v4_canonical_image_baseline.py`.

## Data migration

- Generated accepted current-final CSVs:
  - `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
  - `dataset/processed/current_final/master_nodes_foody_clean_current.csv`
- Updated `config.py` to use those files.
- Documented active, upstream, legacy, and cleanup-candidate CSVs in
  `dataset/CSV_SOURCE_OF_TRUTH.md` and `dataset/CSV_DEPRECATION_PLAN.md`.

## Behavior changes

- Dataset loader now raises on invalid required coordinate schemas instead of
  failing later.
- Missing text/placeholder images/placeholder geometry now have modality masks.
- `image_urls` is correctly normalized to `Image_URL` when `Image_URL` is
  absent.
- Current-final CSVs improve Google district labels and include 7 Foody text
  updates relative to old clean files, while preserving train/eval row and ID
  parity.
- `legacy` image lookup remains the default, preserving old loader behavior.
  `canonical` image lookup is opt-in for explicitly named new runs.
- Phase 1 graph construction uses spatial kNN over real POIs only. Urban voids
  are not inserted as POI nodes.
- Category mapping is available for supervised smoke/evaluation only and is not
  used to construct graph edges.

## Test evidence

- `python -m unittest discover -s tests`: PASS (`8` tests, latest run after
  Phase 1A additions).
- In-memory syntax compile for touched core files: PASS.
- Current-final CSV checks: no missing Lat/Lon, no duplicate Global_ID, full
  geometry PNG coverage.
- Configured `POIDataset` smoke on `config.py` paths: PASS
  (`train_len=4928`, `test_len=225`, nearest shapes `(4928, 30)` and `(225, 30)`).
- Full V4 rerun on current-final CSVs: PASS/run completed.
  - Run directory: `results/phase_0_5/v4_current_final_20260726_003617`.
  - Best selected checkpoint: epoch 6 by `source_val_loss=0.727895`.
  - Best selected Foody report-only metrics: loss `2.244813`,
    Silhouette `0.057474`, Recall@5 `0.851064`.
  - Final epoch 10 Foody report-only metrics: loss `2.287602`,
    Silhouette `0.113770`, Recall@5 `0.851064`.
  - Epochs 1, 8, and 9 reached Foody Recall@5 `0.893617`, but they were not
    source-validation-selected checkpoints.
- Frozen baseline archive accepted:
  `backups/phase_0_5_source_backup_20260725_235335.zip`, SHA-256
  `db95166980b8f44f06424eed67ed8b9448cc42ccf1043134b812e9070537d747`.
- Added Phase 0.5 close reports:
  `research/V4_PARITY_ANALYSIS.md`, `research/DATA_LINEAGE_AUDIT.md`,
  `research/GRAPH_DATA_READINESS.md`, and
  `research/data_lineage_excluded_records.csv`.
- Added Phase 1A evidence:
  `research/POI_IMAGE_KEY_AUDIT.md`, `research/CATEGORY_MAPPING_V1.md`,
  `research/GRAPH_PHASE1_PROTOCOL.md`,
  `results/phase_1a/v4_embeddings_legacy_20260726_phase1a_b/embedding_manifest.json`,
  `results/phase_1a/phase1_graphs_legacy_20260726_phase1a/graph_build_manifest.json`,
  `results/phase_1a/phase1_smoke_legacy_k10_seed42_20260726/smoke_results.json`,
  `results/phase_1a/v4_canonical_image_20260726_083559/reports/metrics/training_loss_v4.csv`, and
  `results/phase_1a/v4_embeddings_canonical_20260726_phase1a_b/embedding_manifest.json`.
- Added Phase 1B protocol-lock evidence:
  `graph_pipeline/prepare_phase1b_protocol.py`,
  `graph_pipeline/audit_phase1b_distances.py`,
  `graph_pipeline/build_phase1b_graphs.py`,
  `graph_pipeline/run_phase1b_development.py`,
  `scripts/verify_phase1b_artifacts.py`,
  `research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md`,
  `research/GRAPH_DISTANCE_AUDIT.md`,
  `research/GRAPH_PHASE1B_RESULTS.md`, and
  `research/GRAPH_PHASE1B_READINESS.md`.

## Unresolved risks

- The old hard-coded archive name in AGENTS was replaced with the verified
  Phase 0.5 frozen baseline archive name.
- V4 selected-checkpoint parity is resolved as a checkpoint-policy parity gap:
  epoch 6 is official corrected-protocol baseline; epochs 1, 8, and 9 are
  report-only reproduction evidence.
- Google local POI images match canonical `Global_ID` keys for `4767/4928`
  real POIs but not the historical `RestaurantID` loader policy. This is now
  an explicit legacy/canonical mode decision, not an implicit loader bug.
- Canonical-image V4 is a separate Phase 1A rerun and does not replace the
  official corrected-protocol V4 baseline.
- `app.py`, `main.py`, `research_pipeline/visualization.py`, and
  `scripts/legacy/main1.py` still need boundary cleanup.
- Several legacy scripts still contain broad exception handling.

## 2026-07-26: Phase 1C graph protocol repair

Canonical additions:

- Added `src/graph/data/phase1c.py` as the source of truth for full-context
  Phase 1C graph serialization/loading, masks, graph stats, and graph hashing.
- Added `graph_pipeline/build_phase1c_graphs.py` for serialized graph artifact
  creation.
- Added `graph_pipeline/run_phase1c_validation.py` for development seed-42
  validation that loads graph artifacts instead of rebuilding topology inside
  the trainer.
- Added `graph_pipeline/audit_phase1c_zero_distance.py` and
  `graph_pipeline/validate_phase1c_category_mapping.py` for required audit
  artifacts.
- Added `scripts/create_phase1c_source_snapshot.py` and
  `scripts/verify_phase1c_artifacts.py` for source reproducibility and gate
  verification.
- Updated `src/graph/evaluation/metrics.py` with Phase 1C retrieval metric
  names and kept the prior metric as `legacy_hit_metric_v1`.
- Replaced the custom attention implementation in `src/graph/models/gatv2.py`
  with `CustomGATv2`; the compatibility alias `GATv2 = CustomGATv2` remains.

Behavior notes:

- Phase 1C graph topology now uses all real POIs in each split/domain.
- Primary 4-class membership affects masks only, not node existence or edge
  construction.
- Category labels remain prohibited for topology and architecture selection.
- Foody remains report-only.
- The source-train graph hash is
  `a54d032c4756f4328f223a50a9438ee7499fe419330a912c2a374ccbd2044e27`.

Verification:

- `python scripts\verify_phase1c_artifacts.py`: PASS.
- `python -m unittest discover -s tests`: PASS after Phase 1C tests were
  added.

## 2026-07-26: Phase 1D integrity repair

Canonical additions:

- Added `graph_pipeline/export_category_mapping_review_sheet.py`.
- Added `graph_pipeline/summarize_completed_category_review.py`.
- Added `graph_pipeline/audit_phase1d_coordinate_provenance.py`.
- Added `graph_pipeline/repair_phase1d_zero_distance_variants.py`.
- Added `graph_pipeline/build_phase1d_induction_variants.py`.
- Added `graph_pipeline/run_phase1d_convergence_audit.py`.
- Added `scripts/write_phase1d_manifest_sidecars.py`.
- Added `scripts/verify_phase1d_artifacts.py`.
- Added `src/graph/data/manifest_hashing.py`.

Behavior notes:

- Phase 1C category manual validation is deprecated as evidence.
- Official five-seed is now NO-GO until human review evidence exists.
- Managed manifest hashing now uses adjacent `.sha256` sidecars.
- `verified_duplicate_collapsed_graph` is not an active variant; the heuristic
  output is named `heuristic_candidate_duplicate_collapsed_graph`.

Verification:

- Source-only convergence audit completed without loading Foody.
- Phase 1D semantic verifier intentionally reports NO-GO because human evidence
  is incomplete.

## 2026-07-26: Phase 1D-close workflow repair

Canonical additions:

- Added `graph_pipeline/export_coordinate_group_review_sheet.py`.
- Added `graph_pipeline/summarize_completed_coordinate_group_review.py`.
- Added `scripts/package_phase1d_close_human_review_packet.py`.
- Added `scripts/create_phase1d_close_source_snapshot.py`.
- Added `research/PHASE_1D_CLOSE.md`.
- Added `research/TOPOLOGY_RELIABILITY_SENSITIVITY_PROTOCOL.md`.

Behavior notes:

- Category review sampling is now deterministic stratified random sampling with
  original-category diversity; `.head(60)` is no longer used.
- Category correctness is computed by the summary script; reviewer-provided
  `correct` is not trusted.
- Coordinate review is at large-group level, one row per group.
- Phase 1D-close stops after producing the human review packet.
