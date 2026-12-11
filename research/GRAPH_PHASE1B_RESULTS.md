# Graph Phase 1B Results

Generated: 2026-07-26 Asia/Saigon.

## Scope

This is a source-only development run, not an official five-seed comparison.
No Foody metric was used for track, checkpoint, split, topology, architecture,
hyperparameter, or early-stopping selection.

Primary track: `canonical_image`.

## Locked Inputs

- Canonical checkpoint:
  `results/phase_1a/v4_canonical_image_20260726_083559/models_saved/multimodal_best.pth`
- Checkpoint SHA-256:
  `6cf96e19c39f0372b2e6e3d7011fa4c8226d0c81ed7a02531560c715adb47c1a`
- Canonical embedding manifest:
  `results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json`
- Google embedding SHA-256:
  `7c612a514452bf8d4f72443f33af5c76f4439d7076b2e05cc478bbc24effcded`
- Foody embedding SHA-256:
  `27676242a5c44d6f3b592b415f378bf002e959eb38b2fa302fbb77616e1f115c`

Image availability:

- Google Maps: `4767/4928` image-available nodes; `161` missing-image nodes
  retained with missing-modality masks.
- Foody: `225/225` image-available nodes.

## Split

- Split ID: `source_inductive_seed42_v1`
- Split manifest: `results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json`
- Split manifest SHA-256:
  `7d5a567855f66aa3c4a6c035e9f5ef29c458742de8c5554e05c4a5613ca9209f`

Source split counts:

| Split | Nodes |
| --- | ---: |
| Train | 3450 |
| Validation | 739 |
| Held-out source test | 739 |

Foody is not present in the split.

## Label Coverage

Primary 4-class support:

| Domain/Split | restaurant_general | quick_food_snack | cafe_dessert | bar_pub | Kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Google train | 1038 | 185 | 919 | 284 | 2426 |
| Google validation | 222 | 40 | 197 | 61 | 520 |
| Google held-out test | 222 | 40 | 197 | 61 | 520 |
| Foody report-only | 139 | 35 | 29 | 12 | 215 |

Exploratory shared 8-class support is recorded in
`results/phase_1b/label_sets/exploratory_shared8_v1/label_set_manifest.json`.

## Graph Distance Audit

Audit file: `research/GRAPH_DISTANCE_AUDIT.md`.

Predeclared baseline: `k=10`, uncapped.

Source-training graph stats:

| Variant | Nodes | Edges | Components | Largest component ratio | Max distance m |
| --- | ---: | ---: | ---: | ---: | ---: |
| k=5 uncapped | 3450 | 27442 | 52 | 0.1951 | 5085.959 |
| k=10 uncapped | 3450 | 49974 | 13 | 0.8586 | 6003.395 |
| k=15 uncapped | 3450 | 72102 | 7 | 0.9183 | 6055.867 |
| k=10 capped ablation | 3450 | 49482 | 27 | 0.7299 | 2136.712 |

Source-derived cap: `2153.736` meters from Google validation P95 kNN neighbor
distance. Foody was not used to select the cap.

## Development Settings

- Seed: `42`
- Protocol: inductive.
- Primary graph: `k=10`, uncapped.
- Label set: `primary_4class_v1`.
- Feature normalization: `StandardScaler` fit on source train only.
- Max epochs: `25`.
- Patience: `5`.
- Learning rates checked by Google validation only: `0.001`, `0.0005`.
- Hidden dimensions checked: `128`.
- Loss weighting checked: `unweighted`, `class_weighted`.
- Selection metric: source validation macro-F1.

## Task A: Supervised Category Classification

Source validation and held-out source-test are selection/development evidence.
Foody is report-only.

| Model | Best source-val macro-F1 | Source-test macro-F1 | Source-test acc | Foody macro-F1 report-only | Foody acc report-only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear probe | 0.9216 | 0.9336 | 0.9577 | 0.5102 | 0.6977 |
| MLP | 0.8527 | 0.8389 | 0.8865 | 0.6388 | 0.7163 |
| GraphSAGE | 0.8506 | 0.8579 | 0.8981 | 0.4528 | 0.4279 |
| GATv2 | 0.4492 | 0.4569 | 0.4788 | 0.0700 | 0.1628 |

Interpretation:

- This single development seed does not justify a superiority claim.
- Linear probe is the strongest source-validation classifier in this bounded
  development run.
- MLP has the strongest Foody report-only Task A result, but this must not be
  used for model selection.
- GATv2 is unstable/underperforming under the current lightweight
  implementation and should remain a baseline, not a claimed contribution.

## Task B: Representation Retrieval

All values below use the same primary 4-class node subsets.

| Representation | Source-test Recall@5 | Source-test MRR | Source-test Silhouette | Foody Recall@5 report-only | Foody MRR report-only | Foody Silhouette report-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen V4 | 0.9692 | 0.9258 | 0.2322 | 0.9395 | 0.8849 | 0.0486 |
| MLP penultimate | 0.9750 | 0.9334 | 0.4366 | 0.9395 | 0.8721 | 0.0624 |
| GraphSAGE embedding | 0.9712 | 0.9271 | 0.4478 | 0.9395 | 0.8497 | 0.0113 |
| GATv2 embedding | 0.8827 | 0.7874 | -0.0530 | 0.8372 | 0.6804 | -0.1194 |

Interpretation:

- Task B is not a classification F1 comparison.
- MLP and GraphSAGE improve source-test representation clustering geometry in
  this seed, but Foody report-only remains mixed.
- Frozen V4 remains a strong retrieval baseline.

## Artifacts

- Results JSON:
  `results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/phase1b_development_results.json`
- Per-model prediction CSVs:
  `results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/*_predictions.csv`
- Per-model representation NPZs:
  `results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/*_representation.npz`
- Training curves:
  `results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/*_training_curve.csv`
