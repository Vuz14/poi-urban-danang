# Graph Phase 1 Protocol

Generated: 2026-07-26 Asia/Saigon.

## Scope

- Phase 1 uses real POIs only.
- Urban void rows are not POI nodes.
- Urban void rows are reserved for later candidate-site ranking or weak-negative evaluation.
- Google Maps and Foody graphs are built separately.
- No cross-platform edges are allowed in Phase 1.
- Category labels are supervised/evaluation labels only and must not be used to create graph edges.

## Selection And Evaluation

- Google Maps/source validation is the only checkpoint, hyperparameter, graph-topology, and architecture selector.
- Foody is zero-shot target/report-only.
- Foody metrics must not select epochs, k, model type, learning rate, hidden size, or early stopping.
- Primary graph topology: spatial kNN with `k=10`.
- Ablations: `k=5` and `k=15`.
- Distance cap is estimated from the Google/source graph only, then applied consistently.
- Source train/validation splits must be saved and hashed.
- Official comparisons require at least 5 random seeds per model.

## Phase 1 Models

1. Frozen V4 embedding, no graph.
2. MLP on the same frozen embedding.
3. GraphSAGE.
4. GATv2.
5. Distance-weighted GraphSAGE only after the four baselines above are stable.

No HGT, no RAT-CrossUrbanGNN, no heterogeneous graph, no cross-platform topology loss, and no candidate-site ranking are part of Phase 1A.

## Required Metrics

- Recall@5 and Recall@10.
- MRR.
- nDCG@5 and nDCG@10.
- Silhouette.
- NMI.
- ARI.
- Micro/macro classification metrics where the model is supervised.

## Artifact Rules

- Node embeddings include node ID, source domain, frozen checkpoint hash, canonical eval label, and modality masks.
- Graph manifests include input CSV hash, embedding hash, node count, edge count, component stats, config hash, k, symmetrization, self-loop policy, and distance-cap policy.
- Predictions and final embeddings are saved for every run.
- Debug runs may use seed 42, but no superiority claim may be made from one seed.
