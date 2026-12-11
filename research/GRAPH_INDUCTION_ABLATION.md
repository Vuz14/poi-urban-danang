# Graph Induction Ablation

Phase 1D renames the previous primary protocol to
`split_isolated_inductive`.

In `split_isolated_inductive`, source validation and source heldout test nodes
message-pass only with nodes inside their own split graph.

Phase 1D also creates a source-only secondary variant:
`train_reference_inductive`.

In `train_reference_inductive`, validation/test nodes are connected to
source-training neighbors and same-split neighbors. No validation/test labels
are used to build topology, train the model, tune hyperparameters, or select
the protocol.

Foody must not be used to choose between induction protocols.
