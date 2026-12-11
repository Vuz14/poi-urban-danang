# Decision Log

## 2026-07-26: Adopt `current_final` CSVs for new runs

Decision: Use `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
and `dataset/processed/current_final/master_nodes_foody_clean_current.csv` as
the canonical train/test CSVs for new baseline and future graph work.

Rationale:

- They are regenerated from the newest `poi_processed_*` inputs.
- They preserve old `Global_ID` values where possible to avoid breaking
  building-footprint images.
- They filter rows without existing building-footprint PNGs, giving 100%
  geometry coverage for both domains.
- They preserve parity with the previous clean files on row counts, POI counts,
  void counts, coordinates, categories, and Global IDs for the accepted rows.

Behavioral impact:

- Google `District` is improved for many rows.
- Foody has 7 updated `LLM_Input_Text` values.
- Scientific behavior for multimodal geometry/text/image training should remain
  close to the previous baseline, but V4 should be rerun before claiming parity.

## 2026-07-26: Keep old CSVs instead of deleting

Decision: Do not delete old/intermediate CSVs in this step.

Rationale: They are needed for baseline reproduction, lineage comparison, and
audit. Cleanup candidates are documented in `dataset/CSV_DEPRECATION_PLAN.md`.

## 2026-07-26: Keep `utlis` as compatibility wrapper

Decision: Canonical geospatial utilities live in `src/common/geo.py`, while
`utlis/geo_utils.py` re-exports old names.

Rationale: This fixes the typo at the architecture level without breaking
legacy imports during Phase 0.5.

## 2026-07-26: Graph Phase 1 is NO-GO after current-final V4 rerun

Decision: Do not start Graph Phase 1 yet.

Rationale:

- At that point, the expected frozen old-paper archive reference had not yet
  been reconciled with the actual backup inventory.
- Full V4 rerun on current-final CSVs completed in
  `results/phase_0_5/v4_current_final_20260726_003617`.
- The valid checkpoint-selection rule uses source validation loss only. Under
  that rule, the best checkpoint is epoch 6 with Foody Recall@5 `0.851064` and
  Foody Silhouette `0.057474`.
- Report-only epochs 1, 8, and 9 reached Foody Recall@5 `0.893617`, but they
  cannot be used to select a checkpoint without violating the no-Foody-tuning
  protocol.

Required before revisiting Graph Phase 1:

- Restore or recreate and accept the frozen old-paper archive.
- Resolve the selected-checkpoint parity gap, or explicitly document why the
  current-final rerun is accepted despite that gap.

Superseded by the later 2026-07-26 Graph Phase 1 GO decision after the archive,
parity, lineage, and test gates were completed.

## 2026-07-26: Accept corrected-protocol V4 baseline

Decision: Accept epoch 6 from
`results/phase_0_5/v4_current_final_20260726_003617` as the official
corrected-protocol V4 baseline.

Official corrected-protocol baseline:

- Selection metric: source validation loss only.
- Epoch: 6.
- Foody Recall@5: `0.851064`.
- Foody Silhouette: `0.057474`.

Legacy/report-only reproduction evidence:

- Foody Recall@5 `0.893617` appears at epochs 1, 8, and 9.
- These epochs are not valid checkpoint-selection targets.

Policy:

- Foody must not be used to select checkpoints, tune hyperparameters, select
  graph topology, or choose architecture for any graph model.
- All graph experiments must use source-domain validation for selection and
  treat Foody as final/report-only zero-shot target evaluation.

Rationale:

- `research/V4_PARITY_ANALYSIS.md` shows that the apparent gap is a
  checkpoint-policy parity gap, not automatic evidence of refactor-induced
  model behavior change.
- The verified frozen baseline archive is
  `backups/phase_0_5_source_backup_20260725_235335.zip`.

## 2026-07-26: Graph Phase 1 is GO after Phase 0.5 close

Decision: Graph Phase 1 may start.

Required constraints:

- Use real POIs only as Phase 1 graph nodes.
- Do not insert urban void rows as POI nodes.
- Use epoch 6 V4 as the official corrected-protocol baseline.
- Keep Foody metrics report-only for every graph experiment.
- Do not use Foody to select checkpoints, tune hyperparameters, choose graph
  topology, or choose architecture.

Evidence:

- Frozen archive verified:
  `backups/phase_0_5_source_backup_20260725_235335.zip`.
- V4 parity analysis complete: `research/V4_PARITY_ANALYSIS.md`.
- Data attrition explained with excluded-record CSV:
  `research/DATA_LINEAGE_AUDIT.md` and
  `research/data_lineage_excluded_records.csv`.
- Graph data readiness audit complete: `research/GRAPH_DATA_READINESS.md`.
- Unit tests pass.

## 2026-07-26: Phase 1A uses explicit legacy/canonical image lookup modes

Decision: Keep `legacy` POI image lookup as the default model-loader behavior
and allow `canonical` lookup only for explicitly named new runs.

Rationale:

- The historical loader used `RestaurantID` as the POI image key. Under that
  behavior, Google Maps POI images are effectively missing while Foody has
  `225/225` POI images.
- The audited canonical lookup finds `4767/4928` Google Maps POI images by
  `Global_ID` and `225/225` Foody POI images by `RestaurantID`.
- Switching the default lookup would silently change the V4 baseline behavior,
  so legacy remains the default source of truth for paper-baseline parity.
- Canonical-image V4 evidence is stored separately in
  `results/phase_1a/v4_canonical_image_20260726_083559`.

Policy:

- Do not overwrite the official corrected-protocol V4 baseline with the
  canonical-image run.
- Treat canonical-image outputs as explicitly versioned Phase 1A evidence.
- Foody remains report-only and must not be used to select checkpoints,
  hyperparameters, graph topology, or architecture.

## 2026-07-26: Category Mapping V1 accepted for supervised Phase 1A evaluation

Decision: Accept `configs/category_mapping_v1.yaml` as the first canonical
category mapping for supervised smoke baselines and evaluation reports.

Constraints:

- Original CSV category values are unchanged.
- Canonical category labels may be used for supervised MLP/GraphSAGE/GATv2
  smoke baselines and evaluation.
- Category labels must not be used to construct graph edges in Phase 1.

Coverage:

- Google Maps: `4782/4928` mapped rows, `146` rows in `other_unmapped`.
- Foody: `225/225` mapped rows.

## 2026-07-26: Graph Phase 1B protocol is locked

Decision: Lock `canonical_image` as the primary scientific embedding track for
new Phase 1 graph experiments, while keeping `legacy` as the old-paper
reproduction track.

Locked primary protocol:

- Embedding track: `canonical_image`.
- Checkpoint:
  `results/phase_1a/v4_canonical_image_20260726_083559/models_saved/multimodal_best.pth`.
- Checkpoint SHA-256:
  `6cf96e19c39f0372b2e6e3d7011fa4c8226d0c81ed7a02531560c715adb47c1a`.
- Split: `source_inductive_seed42_v1`.
- Graph: POI-only spatial kNN, `k=10`, uncapped.
- Protocol: inductive.
- Primary evaluation label set: shared 4-class.
- Model selection: Google source validation only.
- Foody: report-only, never used for selection/tuning.

Decision: GO for official five-seed Phase 1 experiments under this locked
protocol. No superiority claim is allowed from the single Phase 1B development
seed.

## 2026-07-26: Require one ChatGPT review bundle per research phase

Decision: Add `scripts/package_chatgpt_review_bundle.py` as the mandatory final
packaging step for Phase 1B and future research phases.

Policy:

- Each completed research phase must produce one review ZIP bundle instead of
  asking the user to send individual files.
- The official review command must be run without `--allow-missing`.
- The packaging script must fail if required review files are missing.
- The bundle must include a machine-readable manifest with file paths, SHA-256
  hashes, file count, and `missing_required`.

Rationale:

- A single bundle reduces review drift and prevents accidentally omitting key
  manifests, reports, tests, or protocol evidence.

## 2026-07-26: Phase 1C repairs Phase 1B protocol before official five-seed

Decision: Supersede the Phase 1B GO with a repaired Phase 1C protocol before
starting official five-seed Phase 1.

Protocol repair:

- Build graph topology from all real POIs in each split/domain.
- Use the primary 4-class label set only as supervision/evaluation masks.
- Keep out-of-primary POIs as unlabeled graph context.
- Compute loss only on source-train `supervision_mask`.
- Compute validation/test/Foody metrics only on `evaluation_mask`.
- Load serialized graph artifacts in training/evaluation; do not rebuild graph
  topology ad hoc inside the trainer.
- Preserve Foody as report-only and never use it for checkpoint,
  hyperparameter, topology, or architecture selection.

Locked artifacts:

- Protocol: `research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md`.
- Config: `configs/graph_phase1_official.yaml`.
- Full-context graph manifest:
  `results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json`.
- Source-train graph SHA-256:
  `a54d032c4756f4328f223a50a9438ee7499fe419330a912c2a374ccbd2044e27`.
- Phase 1C validation:
  `results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json`.
- Artifact verification:
  `results/phase_1c/phase1c_artifact_verification.json`.

Seed policy:

- Development seed: `42`.
- Official model seeds: `101, 102, 103, 104, 105`.
- Official runs must not include seed `42`.

Decision: GO for official five-seed Phase 1 only under the repaired Phase 1C
protocol. The single Phase 1C development run is not a graph superiority claim.

## 2026-07-26: Phase 1D integrity repair sets official five-seed to NO-GO

Decision: Supersede the Phase 1C GO with Phase 1D NO-GO until human evidence
gates are complete.

Rationale:

- Phase 1C category "manual validation" was not a real human review; reviewer
  labels were auto-copied from automatic labels.
- Phase 1C used the misleading name `verified_duplicate_collapsed_graph` for a
  heuristic output.
- Some manifests used embedded self-hash fields that became stale by
  construction.
- Large duplicate-coordinate groups have provenance evidence, but no human
  duplicate decisions yet.

Accepted repairs:

- Real blank category review sheet:
  `research/category_mapping_human_review_sheet_v1.csv`.
- Category summary gate:
  `graph_pipeline/summarize_completed_category_review.py`.
- Coordinate provenance audit:
  `research/COORDINATE_PROVENANCE_AUDIT.md`.
- Duplicate variant repair:
  `research/ZERO_DISTANCE_VARIANT_REPAIR.md`.
- Sidecar manifest hashing:
  `research/MANIFEST_HASH_MIGRATION.md`.
- Source-only convergence audit:
  `results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json`.
- Semantic verifier:
  `results/phase_1d/phase1d_artifact_verification.json`.

Current gate:

- Official five-seed Phase 1 is NO-GO.
- It may become GO only after real human category validation and large
  coordinate-group duplicate decisions are completed and the Phase 1D verifier
  reports `all_passed=true`.

## 2026-07-26: Phase 1D-close prepares human review packet and keeps NO-GO

Decision: Keep official five-seed Phase 1 as NO-GO and stop at human-review
packet delivery.

Config update:

- `configs/graph_phase1_official.yaml` now uses `max_epochs=100` and
  `patience=10` for MLP, GraphSAGE, and CustomGATv2.
- Updated config SHA-256:
  `bcd8f7f8a9ecb58a2214bdc03a9989fc86fc9185dc2e44606bf8a68841053e43`.
- This decision is based on source-only convergence audit, not Foody.

Human review packet:

- `results/phase_1d_close/human_review_packet.zip`.
- Category review rows: `615`.
- Coordinate group review rows: `5`.

Gate:

- Official five-seed remains NO-GO until human review sheets are completed and
  semantic verifier passes.
