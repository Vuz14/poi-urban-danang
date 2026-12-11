# Graph Phase 1B Readiness

Generated: 2026-07-26 Asia/Saigon.

## Decision

GO for the official five-seed Phase 1 experiment under the locked Phase 1B
protocol.

This GO is limited to:

- Embedding track: `canonical_image`.
- Protocol: inductive.
- Graph: POI-only spatial kNN, `k=10`, uncapped.
- Label set: primary shared 4-class.
- Selection: Google source validation only.
- Target: Foody report-only.

## Gates

| Gate | Status | Evidence |
| --- | --- | --- |
| Two embedding tracks locked separately | PASS | `results/phase_1b/embedding_tracks/*/embedding_manifest.json` |
| Canonical checkpoint SHA verified | PASS | `6cf96e19c39f0372b2e6e3d7011fa4c8226d0c81ed7a02531560c715adb47c1a` |
| Google/Foody image masks verified | PASS | `4767/4928`, `225/225` |
| Source split locked | PASS | `source_inductive_seed42_v1` |
| Foody excluded from split/tuning | PASS | `results/phase_1b/phase1b_artifact_verification.json` |
| Inductive protocol documented | PASS | `research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md` |
| Distance audit complete | PASS | `research/GRAPH_DISTANCE_AUDIT.md` |
| Graph manifests v2 complete | PASS | `results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/*_manifest.json` |
| Primary/exploratory label manifests complete | PASS | `results/phase_1b/label_sets/*/label_set_manifest.json` |
| Development seed complete | PASS | `research/GRAPH_PHASE1B_RESULTS.md` |
| Artifact verifier | PASS | `results/phase_1b/phase1b_artifact_verification.json` |
| Unit tests | PASS | `python -m unittest discover -s tests`, 12 tests |

## Remaining Risks

- The development run is one seed only and cannot support a superiority claim.
- GATv2 underperforms sharply and may need implementation or hyperparameter
  review before final interpretation, while keeping the same locked protocol.
- Many source-training kNN distances are `0m` because of duplicate or identical
  coordinates; this is documented in the distance audit and should be discussed
  as a data limitation.
- Category Mapping V1 includes broad/short keywords (`mi`, `com`, `store`,
  `fast`) flagged in `research/category_mapping_manual_audit_v1.csv`.
- The capped graph variant exists only as a source-derived ablation candidate;
  official primary remains `k=10 uncapped`.

## Official Five-Seed Run Requirements

- Use seeds `[42, 43, 44, 45, 46]`.
- Use the same locked split policy and create one versioned split per seed or a
  predeclared shared split family.
- Use the same primary 4-class node subset for Task A and Task B.
- Keep Foody metrics hidden from selection and report-only after model
  selection is complete.
- Report mean, standard deviation, 95% bootstrap confidence intervals, and
  paired effect-size/significance analysis.
