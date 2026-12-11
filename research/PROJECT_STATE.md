# Project State

Last updated: 2026-07-26 Asia/Saigon.

## Current status

Phase 0.5 is closed for Graph Phase 1 readiness. The repository has been
partially refactored toward canonical packages while preserving old import paths
through wrappers.

Completed in this session:

- Created a timestamped source backup under `backups/`.
- Rebuilt current canonical clean CSVs under `dataset/processed/current_final/`.
- Updated `config.py` so training uses the current canonical CSVs.
- Added schema validation and modality masks to `src/data/dataset.py`.
- Added canonical geospatial helpers in `src/common/geo.py`.
- Kept `utlis/geo_utils.py` as a compatibility wrapper.
- Added deterministic preprocessing and image/void helper modules under
  `src/preprocessing/`.
- Added tests in `tests/test_phase_0_5_refactor.py`.
- Completed a full V4 baseline rerun on the current-final CSVs in
  `results/phase_0_5/v4_current_final_20260726_003617`.
- Verified and accepted the frozen pre-refactor baseline archive:
  `backups/phase_0_5_source_backup_20260725_235335.zip`.
- Added `research/V4_PARITY_ANALYSIS.md`,
  `research/DATA_LINEAGE_AUDIT.md`, and
  `research/GRAPH_DATA_READINESS.md`.

## Frozen baseline archive

- Archive: `backups/phase_0_5_source_backup_20260725_235335.zip`
- SHA-256: `db95166980b8f44f06424eed67ed8b9448cc42ccf1043134b812e9070537d747`
- Source revision: `3e70ae6a72e86a506cd15cc3a6427de6d745eefa`
- File count: 342
- Verification manifest: `backups/frozen_baseline_archive_manifest_20260726.json`

## V4 parity status

The current-final V4 rerun completed. The official corrected-protocol baseline
is the source-validation-selected checkpoint at epoch 6:

- Foody Recall@5 = 0.851064
- Foody Silhouette = 0.057474

Foody Recall@5 = 0.893617 appears at epochs 1, 8, and 9 as report-only
reproduction evidence. Those epochs are not valid checkpoint-selection targets
under the no-Foody-tuning protocol.

Conclusion: the gap is a checkpoint-policy parity gap, not automatic evidence
that the refactor changed model behavior.

## Data state

Current final CSVs have full building-footprint PNG coverage:

- Google Maps: 21,352 rows, 4,928 real POIs, 16,424 voids, 0 missing geometry PNGs.
- Foody: 1,350 rows, 225 real POIs, 1,125 voids, 0 missing geometry PNGs.

## Latest verification

- `python -m unittest discover -s tests`: PASS.
- In-memory syntax compile for touched files: PASS.
- CSV schema sanity checks: PASS.
- Configured loader smoke: PASS (`train_len=4928`, `test_len=225`).
- Full V4 retraining on current-final data: PASS/run completed.
- V4 parity analysis: complete.
- Data lineage attrition audit: complete.
- Graph data readiness audit: complete.

## Graph Phase 1 readiness

Decision: GO for starting Graph Phase 1, with the constraints recorded in
`research/GRAPH_DATA_READINESS.md` and `research/DECISION_LOG.md`.

Graph Phase 1 must use real POIs only, must not use urban voids as POI nodes,
and must not use Foody metrics for checkpoint, hyperparameter, topology, or
architecture selection.

## Phase 1A implementation status

Phase 1A POI-only graph scaffolding is implemented and smoke-tested.

Added artifacts:

- POI image audit: `research/POI_IMAGE_KEY_AUDIT.md` and
  `research/poi_image_key_audit.csv`.
- Category mapping: `configs/category_mapping_v1.yaml`,
  `research/CATEGORY_MAPPING_V1.md`, and
  `research/category_mapping_v1_coverage.csv`.
- Protocol: `research/GRAPH_PHASE1_PROTOCOL.md`.
- Legacy frozen V4 embeddings:
  `results/phase_1a/v4_embeddings_legacy_20260726_phase1a_b/embedding_manifest.json`.
- Legacy kNN graphs:
  `results/phase_1a/phase1_graphs_legacy_20260726_phase1a/graph_build_manifest.json`.
- Seed-42 smoke run:
  `results/phase_1a/phase1_smoke_legacy_k10_seed42_20260726/smoke_results.json`.
- Canonical-image V4 rerun:
  `results/phase_1a/v4_canonical_image_20260726_083559`.
- Canonical-image embeddings:
  `results/phase_1a/v4_embeddings_canonical_20260726_phase1a_b/embedding_manifest.json`.

Image audit conclusion:

- Legacy lookup remains the default for old-paper parity.
- Canonical lookup is valid only in explicitly named runs.
- Google Maps has `4767/4928` canonical POI images by `Global_ID`; `161`
  real POIs remain without a matched POI image.
- Foody has `225/225` matched POI images by `RestaurantID`.

Latest verification:

- `python -m unittest discover -s tests`: PASS (`8` tests).

Current recommendation: GO for official five-seed Phase 1 experiments using
the locked legacy embedding protocol. Canonical-image results must stay in a
separate named branch of evidence until deliberately adopted by decision log.

## Phase 1B protocol lock

Phase 1B is complete enough to start official five-seed Phase 1.

Primary scientific track is now `canonical_image`; `legacy` remains the
old-paper reproduction track.

Locked Phase 1B artifacts:

- Embedding manifests:
  `results/phase_1b/embedding_tracks/legacy/embedding_manifest.json` and
  `results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json`.
- Split manifest:
  `results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json`.
- Induction protocol:
  `research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md`.
- Distance audit:
  `research/GRAPH_DISTANCE_AUDIT.md`.
- Graph manifests:
  `results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/graph_build_manifest.json`.
- Development results:
  `results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/phase1b_development_results.json`.
- Readiness:
  `research/GRAPH_PHASE1B_READINESS.md`.

Current recommendation: GO for official five-seed Phase 1 under the locked
canonical-image, inductive, k=10 uncapped, primary 4-class protocol.

## Review bundle policy

Phase 1B and all future research phases must finish with one ChatGPT review
bundle.

Mandatory Phase 1B packaging command:

- `python scripts/package_chatgpt_review_bundle.py`

Official review packaging must not use `--allow-missing`. The package manifest
must report `missing_required = 0`.

## Phase 1C protocol repair

Phase 1C repaired the Phase 1B graph/protocol issues before official five-seed
Phase 1.

Current locked protocol:

- Use `configs/graph_phase1_official.yaml`.
- Build graph topology from all real POIs in each split/domain.
- Use the primary 4-class label set only as supervision/evaluation masks.
- Keep out-of-primary POIs as unlabeled context nodes.
- Load serialized graph artifacts from
  `results/phase_1c/graphs/full_context_canonical_image_k10_v1`.
- Do not rebuild graph topology ad hoc inside training/evaluation scripts.
- Use Google source validation only for model selection.
- Keep Foody report-only.
- Official model seeds are `101, 102, 103, 104, 105`; seed `42` is development
  only.

Phase 1C evidence:

- Official protocol: `research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md`.
- Results: `research/GRAPH_PHASE1C_RESULTS.md`.
- Readiness: `research/GRAPH_PHASE1C_READINESS.md`.
- Validation run:
  `results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json`.
- Artifact verifier:
  `results/phase_1c/phase1c_artifact_verification.json`.
- Source snapshot:
  `results/phase_1c/source_snapshot/phase1c_source_snapshot.zip`.
- Source snapshot SHA-256:
  `6ed979e3b797ed6ae846934357bcdddd28cbd5332640eee2c08d066a8f54713d`.

Current recommendation: GO for official five-seed Phase 1 under the repaired
Phase 1C protocol. Do not use the single seed-42 run as a final graph
performance claim.

## Phase 1D integrity repair

Phase 1D supersedes the Phase 1C GO. Official five-seed Phase 1 is currently
NO-GO.

Reason:

- The Phase 1C category "manual validation" was not true human validation.
- Large duplicate-coordinate groups have provenance evidence but no human
  duplicate decisions.

Completed Phase 1D repairs:

- Created a blank human category review sheet:
  `research/category_mapping_human_review_sheet_v1.csv`.
- Added strict summary gate:
  `graph_pipeline/summarize_completed_category_review.py`.
- Audited coordinate provenance:
  `research/COORDINATE_PROVENANCE_AUDIT.md`.
- Repaired duplicate graph variant terminology:
  `research/ZERO_DISTANCE_VARIANT_REPAIR.md`.
- Migrated managed manifests to `.sha256` sidecars:
  `research/MANIFEST_HASH_MIGRATION.md`.
- Added induction protocol clarification and train-reference variant:
  `research/GRAPH_INDUCTION_ABLATION.md`.
- Ran source-only convergence audit:
  `results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json`.
- Added semantic verifier:
  `results/phase_1d/phase1d_artifact_verification.json`.

Current gate:

- `results/phase_1d/phase1d_artifact_verification.json` reports
  `all_passed=false`.
- Failing checks are human category validation and large coordinate-group human
  duplicate decisions.

## Phase 1D-close

Phase 1D-close prepared the human-review packet and updated official training
budget from source-only convergence audit.

Official config:

- `configs/graph_phase1_official.yaml`
- SHA-256:
  `bcd8f7f8a9ecb58a2214bdc03a9989fc86fc9185dc2e44606bf8a68841053e43`
- MLP/GraphSAGE/CustomGATv2 use `max_epochs=100`, `patience=10`.

Human review packet:

- `results/phase_1d_close/human_review_packet.zip`
- Category rows requiring review: `615`.
- Coordinate groups requiring review: `5`.

Current gate: official five-seed remains NO-GO until the human review packet is
completed and verifier passes.
