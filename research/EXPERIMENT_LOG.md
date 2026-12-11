# Experiment Log

## 2026-07-26: Phase 0.5 data rebuild and smoke tests

Commands:

- `python scripts\rebuild_clean_dataset_v2.py --run-id 20260726_clean_v2`
- `python scripts\rebuild_clean_dataset_v2.py --run-id 20260726_clean_v2b`
- `python scripts\rebuild_clean_dataset_v2.py --run-id 20260726_clean_v2c`
- Generated `dataset/processed/current_final/*.csv` from v2c with geometry-PNG filtering.
- `python -m unittest discover -s tests`

Interpretation:

- v2 and v2b were audit/intermediate runs.
- v2c preserved old Google Global IDs correctly.
- `current_final` filtered rows without footprint PNG coverage.
- Tests passed; model-training parity was rerun afterward.

## 2026-07-26: V4 baseline rerun on current-final CSVs

Command:

- `$env:PYTHONIOENCODING='utf-8'; venv\Scripts\python.exe scripts\run_v4_current_final_baseline.py`

Run directory:

- `results/phase_0_5/v4_current_final_20260726_003617`
- Metrics SHA-256:
  `caca102da53cfc2b1d6603035ac031c7ea1b9da5f6ee1b78b35e6ff22eba0258`
- Current-final manifest SHA-256:
  `404259c20cb39ef94ba57b1e22d0ba88951d44cdfe758e52ce21aafc292924e2`

Inputs:

- Train CSV: `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
- Test CSV: `dataset/processed/current_final/master_nodes_foody_clean_current.csv`
- Checkpoint selection: `source_val_loss` only; Foody metrics are report-only.

Best selected checkpoint:

| Epoch | Source val loss | Train loss | Foody loss | Train Silhouette | Foody Silhouette | Train Recall@5 | Foody Recall@5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.727895 | 0.761791 | 2.244813 | 0.106959 | 0.057474 | 0.953719 | 0.851064 |

Final epoch:

| Epoch | Source val loss | Train loss | Foody loss | Train Silhouette | Foody Silhouette | Train Recall@5 | Foody Recall@5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.769712 | 0.751788 | 2.287602 | 0.104653 | 0.113770 | 0.958678 | 0.851064 |

Interpretation:

- The full V4 rerun completed without overwriting legacy `results/v4`.
- The best checkpoint is selected by source validation loss, preserving the
  no-Foody-tuning protocol.
- Foody report-only Recall@5 reaches 0.893617 at epochs 1, 8, and 9, matching
  the old paper/report-only Recall@5 level, but those epochs are not
  source-selected.
- The source-selected best checkpoint has lower Foody Recall@5 and lower Foody
  Silhouette than the old paper/report-only best checkpoint. This is documented
  in `research/V4_PARITY_ANALYSIS.md` as a checkpoint-policy parity gap, not
  automatic evidence that the refactor changed model behavior.
- Epoch 6 is accepted as the official corrected-protocol V4 baseline in
  `research/DECISION_LOG.md`.

## 2026-07-26: Phase 0.5 close audit

Command:

- `$env:PYTHONIOENCODING='utf-8'; python scripts\close_phase_0_5_audit.py`

Generated artifacts:

- `backups/frozen_baseline_archive_manifest_20260726.json`
- `backups/frozen_baseline_archive_manifest_20260726.md`
- `research/V4_PARITY_ANALYSIS.md`
- `research/DATA_LINEAGE_AUDIT.md`
- `research/data_lineage_excluded_records.csv`
- `research/GRAPH_DATA_READINESS.md`
- `research/CSV_SOURCE_OF_TRUTH.md`

Interpretation:

- Frozen baseline archive verification passed.
- Data attrition is fully attributed by reason code.
- Graph Phase 1 data readiness is documented without training a GNN.

## 2026-07-26: Phase 1A image audit, graph artifacts, and smoke run

Commands:

- `python scripts/audit_poi_image_keys.py`
- `python scripts/build_category_mapping_v1_report.py`
- `$env:PYTHONIOENCODING='utf-8'; venv\Scripts\python.exe graph_pipeline\extract_v4_embeddings.py --image-lookup-mode legacy --run-id v4_embeddings_legacy_20260726_phase1a_b`
- `python graph_pipeline/build_phase1_graphs.py --embedding-dir results/phase_1a/v4_embeddings_legacy_20260726_phase1a_b --image-lookup-mode legacy --ks 5 10 15 --run-id phase1_graphs_legacy_20260726_phase1a`
- `python graph_pipeline/train_phase1.py --graph-dir results/phase_1a/phase1_graphs_legacy_20260726_phase1a --k 10 --seed 42 --epochs 3 --run-id phase1_smoke_legacy_k10_seed42_20260726`
- `$env:PYTHONIOENCODING='utf-8'; venv\Scripts\python.exe scripts\run_v4_canonical_image_baseline.py`
- `$env:PYTHONIOENCODING='utf-8'; venv\Scripts\python.exe graph_pipeline\extract_v4_embeddings.py --image-lookup-mode canonical --checkpoint results\phase_1a\v4_canonical_image_20260726_083559\models_saved\multimodal_best.pth --run-id v4_embeddings_canonical_20260726_phase1a_b`
- `python -m unittest discover -s tests`

Generated artifacts:

- `research/POI_IMAGE_KEY_AUDIT.md`
- `research/poi_image_key_audit.csv`
- `research/CATEGORY_MAPPING_V1.md`
- `research/category_mapping_v1_coverage.csv`
- `research/GRAPH_PHASE1_PROTOCOL.md`
- `results/phase_1a/v4_embeddings_legacy_20260726_phase1a_b/embedding_manifest.json`
- `results/phase_1a/phase1_graphs_legacy_20260726_phase1a/graph_build_manifest.json`
- `results/phase_1a/phase1_smoke_legacy_k10_seed42_20260726/smoke_results.json`
- `results/phase_1a/v4_canonical_image_20260726_083559/reports/metrics/training_loss_v4.csv`
- `results/phase_1a/v4_embeddings_canonical_20260726_phase1a_b/embedding_manifest.json`

Key results:

- Image audit: Google canonical images `4767/4928`, Google legacy images `0/4928`,
  Foody images `225/225`, corrupt/unreadable files `0`.
- Legacy V4 embedding checkpoint:
  `results/phase_0_5/v4_current_final_20260726_003617/models_saved/multimodal_best.pth`,
  SHA-256 `571aa4bb1a1dff40875055ce0cf86226dba3f4db370f6f5efeae0c71fad91085`.
- Legacy embedding SHA-256: Google
  `5622e39709f9ab09d771277ea2b1a15dbc00285cbdc62e621a6d2a39b1430fae`,
  Foody `c910ae6e6abb407a89e8154fc06aeac8782dd6a7d41645d8bf3cb0b81950000d`.
- Canonical-image V4 selected checkpoint: epoch 6 by `source_val_loss=0.729985`;
  Foody Recall@5 `0.872340` is report-only.
- Canonical-image checkpoint SHA-256:
  `6cf96e19c39f0372b2e6e3d7011fa4c8226d0c81ed7a02531560c715adb47c1a`.
- Canonical embedding SHA-256: Google
  `7c612a514452bf8d4f72443f33af5c76f4439d7076b2e05cc478bbc24effcded`,
  Foody `27676242a5c44d6f3b592b415f378bf002e959eb38b2fa302fbb77616e1f115c`.

Graph smoke, k=10, seed 42:

- Frozen V4 source retrieval: Recall@5 `0.962459`, MRR `0.935045`.
- Frozen V4 Foody report-only retrieval: Recall@5 `0.933333`, MRR `0.844092`.
- MLP validation micro-F1 `0.749662`, macro-F1 `0.352502`.
- GraphSAGE validation micro-F1 `0.529093`, macro-F1 `0.144394`.
- GATv2 validation micro-F1 `0.300406`, macro-F1 `0.046298`.

Interpretation:

- The graph run is a smoke test only, not evidence that a graph model improves
  over the frozen V4 baseline.
- Official five-seed Phase 1 may start from the locked legacy embedding
  protocol, with Foody report-only.

## 2026-07-26: Phase 1B protocol lock and source-only development

Commands:

- `python graph_pipeline\prepare_phase1b_protocol.py`
- `python graph_pipeline\audit_phase1b_distances.py`
- `python graph_pipeline\build_phase1b_graphs.py`
- `python graph_pipeline\run_phase1b_development.py`
- `python scripts\verify_phase1b_artifacts.py`
- `python -m unittest discover -s tests`

Generated artifacts:

- `results/phase_1b/embedding_tracks/legacy/embedding_manifest.json`
- `results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json`
- `results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json`
- `results/phase_1b/label_sets/primary_4class_v1/label_set_manifest.json`
- `results/phase_1b/label_sets/exploratory_shared8_v1/label_set_manifest.json`
- `research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md`
- `research/GRAPH_DISTANCE_AUDIT.md`
- `research/graph_distance_audit.csv`
- `results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/graph_build_manifest.json`
- `results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/phase1b_development_results.json`
- `results/phase_1b/phase1b_artifact_verification.json`
- `research/GRAPH_PHASE1B_RESULTS.md`
- `research/GRAPH_PHASE1B_READINESS.md`

Interpretation:

- `canonical_image` is locked as the primary new scientific track; `legacy`
  remains available for old-paper reproduction.
- Source split, graph topology, evaluation label set, and development protocol
  are locked without Foody selection.
- Single-seed development completed; it is not a superiority claim.
- Official five-seed Phase 1 is GO under the locked Phase 1B protocol.

## 2026-07-26: Phase 1B ChatGPT review bundle packaging

Pre-package verification commands:

- `python -m unittest discover -s tests`
- `python scripts\verify_phase1b_artifacts.py`
- `python -c "from pathlib import Path; files=['scripts/package_chatgpt_review_bundle.py']; [compile(Path(f).read_text(encoding='utf-8'), f, 'exec') for f in files]; print('package script syntax ok')"`

Packaging command:

- `python scripts/package_chatgpt_review_bundle.py`

Policy:

- The official package command is run without `--allow-missing`.
- The ZIP bundle is the required review artifact for Phase 1B.
- Future phases must create one review bundle rather than requiring the user to
  send individual files.

## 2026-07-26: Phase 1C protocol repair and validation

Commands:

- `python graph_pipeline\build_phase1c_graphs.py`
- `python graph_pipeline\audit_phase1c_zero_distance.py`
- `python graph_pipeline\validate_phase1c_category_mapping.py`
- `python scripts\create_phase1c_source_snapshot.py`
- `python graph_pipeline\run_phase1c_validation.py --run-id canonical_image_full_context_seed42_v2`
- `python scripts\verify_phase1c_artifacts.py`

Generated artifacts:

- `configs/graph_phase1_official.yaml`
- `research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md`
- `research/GRAPH_PHASE1C_RESULTS.md`
- `research/GRAPH_PHASE1C_READINESS.md`
- `research/ZERO_DISTANCE_EDGE_AUDIT.md`
- `research/zero_distance_coordinate_groups.csv`
- `research/CATEGORY_MAPPING_MANUAL_VALIDATION.md`
- `research/category_mapping_manual_validation_rows.csv`
- `research/category_mapping_manual_validation_summary.csv`
- `results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json`
- `results/phase_1c/source_snapshot/source_snapshot_manifest.json`
- `results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json`
- `results/phase_1c/phase1c_artifact_verification.json`

Key protocol fixes:

- Source-train graph now has `3450` full-context real POI nodes, with `2426`
  primary-class supervision/evaluation nodes.
- Out-of-primary POIs are kept as unlabeled context.
- Retrieval metrics now distinguish hit@k from standard recall@k and keep
  the old value only as `legacy_hit_metric_v1`.
- The custom attention model is reported as `custom_gatv2`, with stable
  destination softmax and residual self features.
- Official model seeds are locked to `101, 102, 103, 104, 105`; development
  seed `42` is excluded.

Development seed-42 results:

| Model | Source validation macro-F1 | Source heldout macro-F1 | Foody report-only macro-F1 |
| --- | ---: | ---: | ---: |
| linear_probe | 0.9237 | 0.9336 | 0.5203 |
| mlp | 0.8638 | 0.8501 | 0.6341 |
| graphsage | 0.8373 | 0.8406 | 0.5604 |
| custom_gatv2 | 0.8424 | 0.8491 | 0.4799 |

Interpretation:

- Phase 1C is a repaired-protocol validation run, not official five-seed
  evidence.
- The graph models do not yet support a superiority claim.
- Phase 1 official five-seed may start only under the locked Phase 1C protocol.

## 2026-07-26: Phase 1D integrity repair

Commands:

- `python graph_pipeline\export_category_mapping_review_sheet.py`
- `python graph_pipeline\audit_phase1d_coordinate_provenance.py`
- `python graph_pipeline\repair_phase1d_zero_distance_variants.py`
- `python graph_pipeline\build_phase1d_induction_variants.py`
- `python graph_pipeline\run_phase1d_convergence_audit.py`
- `python scripts\write_phase1d_manifest_sidecars.py`
- `python scripts\verify_phase1d_artifacts.py`

Generated artifacts:

- `research/category_mapping_human_review_sheet_v1.csv`
- `research/CATEGORY_MAPPING_HUMAN_VALIDATION.md`
- `research/COORDINATE_PROVENANCE_AUDIT.md`
- `research/coordinate_provenance_groups.csv`
- `research/coordinate_provenance_group_summary.csv`
- `research/ZERO_DISTANCE_VARIANT_REPAIR.md`
- `research/MANIFEST_HASH_MIGRATION.md`
- `research/GRAPH_INDUCTION_ABLATION.md`
- `research/GRAPH_PHASE1D_RESULTS.md`
- `research/GRAPH_PHASE1D_READINESS.md`
- `results/phase_1d/category_review_sheet_manifest.json`
- `results/phase_1d/coordinate_provenance_manifest.json`
- `results/phase_1d/zero_distance_variant_manifest.json`
- `results/phase_1d/induction_variants/induction_variant_manifest.json`
- `results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json`
- `results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json`
- `results/phase_1d/phase1d_artifact_verification.json`

Key results:

- Category review sheet has `615` rows and blank reviewer fields by design.
- Coordinate provenance explains `3450` source-train POIs, `1597` unique
  coordinates, `435` duplicate-coordinate groups, and `2288` POIs in those
  groups.
- The largest groups have sizes `211`, `77`, `74`, `54`, and `49`; the duplicate
  coordinates are already present in upstream `poi_processed_gmap.csv`.
- `verified_duplicate_collapsed_graph` is deprecated as an active name; the
  active collapsed variant is `heuristic_candidate_duplicate_collapsed_graph`.
- `raw_zero_attr_graph` is deprecated as a distinct active variant because it
  had the same SHA-256 as the raw graph.
- Manifest hashing now uses adjacent `.sha256` sidecars for `20` managed
  manifests.

Source-only convergence audit:

| Model | Best epoch | Stopped epoch | Touched max epoch | Source validation macro-F1 |
| --- | ---: | ---: | --- | ---: |
| mlp | 58 | 68 | false | 0.893690 |
| graphsage | 49 | 59 | false | 0.875885 |
| custom_gatv2 | 27 | 37 | false | 0.846734 |

Interpretation:

- The technical integrity repairs are complete enough to review.
- Official five-seed is NO-GO because human category validation and human
  duplicate decisions for large coordinate groups are still missing.

## 2026-07-26: Phase 1D-close human-review packet

Commands:

- `python graph_pipeline\export_category_mapping_review_sheet.py`
- `python graph_pipeline\export_coordinate_group_review_sheet.py`
- `python scripts\package_phase1d_close_human_review_packet.py`

Generated artifacts:

- `human_review/category_mapping_review_sheet.csv`
- `human_review/CATEGORY_REVIEW_INSTRUCTIONS.md`
- `human_review/coordinate_large_group_review_sheet.csv`
- `human_review/COORDINATE_REVIEW_INSTRUCTIONS.md`
- `human_review/category_review_manifest.json`
- `human_review/coordinate_review_manifest.json`
- `results/phase_1d_close/human_review_packet.zip`
- `results/phase_1d_close/human_review_packet_manifest.json`

Key results:

- Category review rows: `615`.
- Coordinate group review rows: `5`.
- Official config SHA-256:
  `bcd8f7f8a9ecb58a2214bdc03a9989fc86fc9185dc2e44606bf8a68841053e43`.

Interpretation:

- Official five-seed was not run.
- The next required action is human completion of both review sheets.
