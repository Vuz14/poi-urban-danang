# Phase 1D Zero-Distance Variant Repair

Phase 1C used the misleading name `verified_duplicate_collapsed_graph` for a
heuristic duplicate-collapse output. Phase 1D deprecates that name.

Active variants:

1. `raw_full_context_with_zero_edge_attributes`
2. `heuristic_candidate_duplicate_collapsed_graph`

No `verified_duplicate_collapsed_graph` is active because no human-reviewed
duplicate decision evidence exists yet.

The old `raw_zero_attr_graph` is also deprecated as a distinct variant because
it had the same SHA-256 as the raw graph. An edge-attribute ablation is not
active until a model actually consumes `edge_attr`.
