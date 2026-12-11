# Graph Phase 1C Readiness

Last updated: 2026-07-26 Asia/Saigon.

## Gate Status

| Gate | Status | Evidence |
| --- | --- | --- |
| Full-context graph artifacts exist | PASS | `results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json` |
| Graph topology uses all real POIs | PASS | source_train has 3450 nodes and 2426 primary supervision nodes |
| Primary 4-class labels are masks only | PASS | manifests set `category_filter_controls_node_existence=false` |
| Trainer loads serialized graphs | PASS | `graph_pipeline/run_phase1c_validation.py` loads Phase 1C `.npz` artifacts |
| Retrieval metric schema fixed | PASS | `phase1c_retrieval_metrics_v2`, with `legacy_hit_metric_v1` preserved |
| Custom GATv2 repaired/renamed | PASS | official implementation name is `custom_gatv2` |
| Zero-distance audit complete | PASS | `research/ZERO_DISTANCE_EDGE_AUDIT.md` |
| Category mapping validation complete | PASS | `research/CATEGORY_MAPPING_MANUAL_VALIDATION.md` |
| Source snapshot locked | PASS | `results/phase_1c/source_snapshot/source_snapshot_manifest.json` |
| Artifact verifier | PASS | `results/phase_1c/phase1c_artifact_verification.json` reports `all_passed=true` |
| Unit tests | PASS | `python -m unittest discover -s tests` |

## Readiness Decision

GO for official five-seed Phase 1 under the repaired Phase 1C protocol.

The official run must use model seeds `101, 102, 103, 104, 105`. The
development seed `42` must not be included in the official seed set.

## Constraints For Official Phase 1

- Use `configs/graph_phase1_official.yaml`.
- Do not run a hyperparameter grid.
- Use Google source validation only for checkpoint/model selection.
- Keep Foody as report-only zero-shot evaluation.
- Use serialized full-context graph artifacts and manifests.
- Do not rebuild graph topology inside the trainer.
- Do not use category labels for graph edges, node existence, topology choice,
  or architecture choice.
- Do not introduce HGT, heterogeneous graph modeling, RAT-CrossUrbanGNN, or
  candidate-site ranking in Phase 1.

## Residual Risks

- The single Phase 1C seed is a repaired-protocol validation run, not final
  evidence.
- Zero-distance/co-location is common in the Google source train graph and must
  be reported in official run manifests.
- Category mapping V1 was validated and frozen, but any future corrections must
  be made through `category_mapping_v2.yaml` and a migration table.

## Required Next Command

The next research step is official five-seed Phase 1 using the locked protocol.
After that phase completes, create one review bundle with:

```bash
python scripts/package_chatgpt_review_bundle.py
```

Do not use `--allow-missing` for the official review bundle.
