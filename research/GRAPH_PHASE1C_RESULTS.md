# Graph Phase 1C Results

Last updated: 2026-07-26 Asia/Saigon.

## Purpose

Phase 1C is a protocol repair and validation pass before official five-seed
Phase 1. It fixes the Phase 1B graph/artifact mismatch, retrieval metric
definitions, custom GATv2 implementation, zero-distance reporting, category
mapping validation, and source reproducibility records.

This is not an official five-seed result and must not be used to claim graph
superiority.

## Commands

- `python graph_pipeline/build_phase1c_graphs.py`
- `python graph_pipeline/audit_phase1c_zero_distance.py`
- `python graph_pipeline/validate_phase1c_category_mapping.py`
- `python scripts/create_phase1c_source_snapshot.py`
- `python graph_pipeline/run_phase1c_validation.py --run-id canonical_image_full_context_seed42_v2`
- `python scripts/verify_phase1c_artifacts.py`

## Validation Run

- Run directory:
  `results/phase_1c/validation/canonical_image_full_context_seed42_v2`.
- Results file:
  `results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json`.
- Development model seed: `42`.
- Official model seeds for the next phase: `101, 102, 103, 104, 105`.
- Source graph SHA-256:
  `a54d032c4756f4328f223a50a9438ee7499fe419330a912c2a374ccbd2044e27`.
- Source snapshot SHA-256:
  `6ed979e3b797ed6ae846934357bcdddd28cbd5332640eee2c08d066a8f54713d`.

## Dataset Sizes

| Split/domain | Nodes | Supervision mask | Evaluation mask |
| --- | ---: | ---: | ---: |
| source_train | 3450 | 2426 | 2426 |
| source_validation | 739 | 0 | 520 |
| source_heldout_test | 739 | 0 | 520 |
| foody_report_only | 225 | 0 | 215 |

The repaired protocol keeps all real POIs as graph context. Primary 4-class
labels determine loss/evaluation masks only.

## Task A: Node Classification

Selection is by Google source validation macro-F1 only. Foody metrics are
report-only.

| Model | Source val macro-F1 | Source test macro-F1 | Foody report-only macro-F1 |
| --- | ---: | ---: | ---: |
| linear_probe | 0.9237 | 0.9336 | 0.5203 |
| mlp | 0.8638 | 0.8501 | 0.6341 |
| graphsage | 0.8373 | 0.8406 | 0.5604 |
| custom_gatv2 | 0.8424 | 0.8491 | 0.4799 |

| Model | Source val accuracy | Source test accuracy | Foody report-only accuracy |
| --- | ---: | ---: | ---: |
| linear_probe | 0.9481 | 0.9577 | 0.7023 |
| mlp | 0.9058 | 0.8962 | 0.7163 |
| graphsage | 0.8846 | 0.8865 | 0.5767 |
| custom_gatv2 | 0.8808 | 0.8904 | 0.4651 |

Interpretation: on the development seed, the linear probe remains strongest on
source validation. The graph models do not yet justify an improvement claim.

## Task B: Retrieval And Representation

Metrics use the Phase 1C schema. The old `recall_at_k` interpretation is kept
only inside `legacy_hit_metric_v1`.

| Representation | Domain | hit_at_5 | macro_hit_at_5 | recall_at_5_standard | mrr_full | silhouette |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| frozen_v4 | source_validation | 0.9788 | 0.9680 | 0.0322 | 0.9454 | 0.2345 |
| frozen_v4 | source_heldout_test | 0.9692 | 0.9339 | 0.0321 | 0.9364 | 0.2635 |
| frozen_v4 | foody_report_only | 0.9395 | 0.8494 | 0.0634 | 0.8866 | 0.0550 |
| mlp | source_validation | 0.9769 | 0.9697 | 0.0335 | 0.9459 | 0.4410 |
| mlp | source_heldout_test | 0.9731 | 0.9466 | 0.0329 | 0.9374 | 0.4626 |
| mlp | foody_report_only | 0.9209 | 0.8042 | 0.0606 | 0.8654 | 0.0740 |
| graphsage | source_validation | 0.9769 | 0.9690 | 0.0326 | 0.9263 | 0.4426 |
| graphsage | source_heldout_test | 0.9712 | 0.9556 | 0.0330 | 0.9360 | 0.4864 |
| graphsage | foody_report_only | 0.9256 | 0.8402 | 0.0591 | 0.8588 | 0.0347 |
| custom_gatv2 | source_validation | 0.9654 | 0.9519 | 0.0334 | 0.9351 | 0.3583 |
| custom_gatv2 | source_heldout_test | 0.9731 | 0.9666 | 0.0335 | 0.9374 | 0.3848 |
| custom_gatv2 | foody_report_only | 0.9256 | 0.8455 | 0.0632 | 0.8711 | 0.0662 |

Interpretation: graph-transformed representations improve some source-domain
clustering measures, but the development seed does not show a clear Foody
report-only gain over frozen V4.

## Zero-Distance Audit

Source-train full-context graph:

- Unique coordinates: `1597`.
- Coordinate groups with at least 2 POIs: `435`.
- POIs in co-located groups: `2288`.
- Zero-distance edge rate: `0.475847`.
- Candidate duplicate rate: `0.593103`.
- Co-located-but-distinct rate: `0.367816`.
- Unresolved rate: `0.039080`.

No coordinate was deleted, collapsed in the primary graph, or jittered. The
duplicate-collapsed graph exists only as a source-only ablation.

## Artifact Verification

`python scripts/verify_phase1c_artifacts.py` passed all checks and wrote:
`results/phase_1c/phase1c_artifact_verification.json`.

Verifier result: `all_passed = true`.

## Conclusion

Phase 1C repaired the protocol and validated the repaired development path. It
supports starting official five-seed Phase 1, but it does not support a
scientific superiority claim yet.
