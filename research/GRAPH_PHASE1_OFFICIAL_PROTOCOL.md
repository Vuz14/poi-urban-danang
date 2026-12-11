# Graph Phase 1 Official Protocol

Last updated: 2026-07-26 Asia/Saigon.

## Scope

This protocol repairs Phase 1B before any official five-seed graph run. It does
not introduce heterogeneous graphs, HGT, RAT-CrossUrbanGNN, candidate-site
ranking, or any Phase 2+ method.

## Locked Data And Embeddings

- Source CSV: `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`.
- Foody CSV: `dataset/processed/current_final/master_nodes_foody_clean_current.csv`.
- Primary embedding track: `canonical_image`.
- Embedding artifact:
  `results/phase_1a/v4_embeddings_canonical_20260726_phase1a_b/google_maps_v4_canonical_embeddings.npz`.
- Google embedding SHA-256:
  `7c612a514452bf8d4f72443f33af5c76f4439d7076b2e05cc478bbc24effcded`.
- Foody embedding SHA-256:
  `27676242a5c44d6f3b592b415f378bf002e959eb38b2fa302fbb77616e1f115c`.
- Category mapping: `configs/category_mapping_v1.yaml`.
- Category mapping SHA-256:
  `a4eae8e5798d6d5eeacbd71e5ce4539918f8390a5db4843feacdca39902f0a57`.

## Full-Context Graph Policy

Phase 1C fixes the Phase 1B graph/artifact mismatch.

- Graph topology is built from all real POIs in each split/domain.
- The primary 4-class label set controls masks only, never node existence.
- Out-of-primary nodes stay in the graph as unlabeled context.
- The train loss is computed only on `supervision_mask`.
- Validation/test/Foody metrics are computed only on `evaluation_mask`.
- Category labels are not used to build edges, choose neighbors, filter nodes,
  tune topology, or select architecture.
- Urban voids are not POI graph nodes.
- Trainers must load serialized `.npz` graph artifacts and their manifests;
  they must not rebuild graphs ad hoc.

## Serialized Graph Artifacts

Primary graph directory:
`results/phase_1c/graphs/full_context_canonical_image_k10_v1`.

| Graph | Nodes | Supervision | Evaluation | Unlabeled context | Edges | Components | Largest component | Zero-distance edge rate | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| source_train | 3450 | 2426 | 2426 | 1024 | 49974 | 13 | 0.858551 | 0.475847 | `a54d032c4756f4328f223a50a9438ee7499fe419330a912c2a374ccbd2044e27` |
| source_validation | 739 | 0 | 520 | 219 | 9698 | 5 | 0.926928 | 0.269128 | `249595bbc6a3cc6339531fe756871d8736759e5dca4c0e12d831ad793a6adcba` |
| source_heldout_test | 739 | 0 | 520 | 219 | 9610 | 1 | 1.000000 | 0.261186 | `0d755228eef2c5f39bc5203ab52115db8c0570a2af6db4a931ecb2846cfcc665` |
| foody_report_only | 225 | 0 | 215 | 10 | 2948 | 1 | 1.000000 | 0.062415 | `b739e81058eef2f0c5c02f54d363f4167a311803fd9c3fcea057552f20e314b3` |

Graph build manifest:
`results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json`.

## Retrieval Metric Definitions

Phase 1C replaces the ambiguous old retrieval naming.

- `hit_at_5`, `hit_at_10`: fraction of queries with at least one same-label
  item in the top-k results.
- `macro_hit_at_5`, `macro_hit_at_10`: class-macro average of hit@k.
- `recall_at_5_standard`, `recall_at_10_standard`: standard retrieval recall,
  using the number of same-label positives as denominator.
- `mrr_full`: reciprocal rank of the first same-label item over the full
  searchable set.
- `mrr_at_10`: reciprocal rank truncated at 10.
- `ndcg_at_5`, `ndcg_at_10`: binary-label NDCG at k.
- `per_class`: per-class breakdown of the same metrics.
- `chance_baseline`: random hit@k baseline by class.
- `legacy_hit_metric_v1`: preserved compatibility block for the old metric
  that was previously named `recall_at_k`.

## GATv2 Repair

The old custom GATv2-like model is replaced by `CustomGATv2`, with:

- per-destination stable softmax;
- multi-head attention;
- residual/self transform so each node preserves a self feature even without
  self-loops;
- LayerNorm and dropout;
- tests for numerical stability and empty-edge self-feature behavior.

The official model name for this implementation is `custom_gatv2`. It must not
be reported as PyG official GATv2 unless a true PyG `GATv2Conv` implementation
is used in a later documented variant.

## Seed Policy

- Split seed: `42`.
- Development validation seed: `42`.
- Official model seeds: `101, 102, 103, 104, 105`.
- Official seeds must not include the development seed.

## Locked Hyperparameters

Official Phase 1 hyperparameters are locked in:
`configs/graph_phase1_official.yaml`.

Phase 1D-close updates the neural model training budget from the source-only
convergence audit:

- MLP: `max_epochs=100`, `patience=10`.
- GraphSAGE: `max_epochs=100`, `patience=10`.
- CustomGATv2: `max_epochs=100`, `patience=10`.

Official config SHA-256 after Phase 1D-close:
`bcd8f7f8a9ecb58a2214bdc03a9989fc86fc9185dc2e44606bf8a68841053e43`.

The official script must not perform a grid search. Model selection uses Google
source validation only. Foody is final/report-only zero-shot evaluation.

## Reproducibility Requirements

Each official run manifest must include:

- git commit or immutable source snapshot;
- dirty status when the working tree is not clean;
- source tree manifest SHA;
- config SHA;
- graph SHA;
- embedding SHA;
- split SHA;
- category mapping SHA;
- model seed;
- environment;
- command.

For the Phase 1C validation run, the immutable source snapshot is:

- Snapshot:
  `results/phase_1c/source_snapshot/phase1c_source_snapshot.zip`.
- Snapshot SHA-256:
  `6ed979e3b797ed6ae846934357bcdddd28cbd5332640eee2c08d066a8f54713d`.
- Source tree manifest SHA-256:
  `85b7a66e2c37d49e95b3fd1825f83d3f0050644ec03f6b89ca364ea7ce242daa`.

## Official Run Gate

Official five-seed Phase 1 may start only when:

- full-context graph artifacts and manifests verify;
- retrieval metric schema v2 is active and tested;
- zero-distance audit and source-only variants exist;
- category mapping validation is recorded without silent v1 changes;
- official seeds exclude seed 42;
- unit tests pass;
- Phase 1D-close human review packet is completed by human reviewers.
