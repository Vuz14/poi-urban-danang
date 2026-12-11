# Graph Split And Induction Protocol

Generated: 2026-07-26T10:05:47 Asia/Saigon.

## Locked Split

- Split ID: `source_inductive_seed42_v1`
- Source domain: Google Maps only.
- Foody participation: forbidden; Foody is report-only.
- Stratification: `google_source_canonical_label_stratified_70_15_15`.
- Train nodes: `3450`.
- Validation nodes: `739`.
- Held-out source-test nodes: `739`.

## Primary Protocol

The primary Phase 1B protocol is inductive.

- Training graph contains source-training nodes only during fitting.
- Validation and held-out source-test nodes do not pass messages into training
  nodes during training.
- At inference, validation/test/Foody nodes are connected by spatial neighbors
  without using labels.
- Transductive source graph results may be reported only as a named secondary
  ablation and must not be mixed with inductive results.

## Label Sets

- Primary 4-class: `primary_4class_v1`.
- Exploratory shared 8-class: `exploratory_shared8_v1`.
- `other_unmapped` and source-only classes are excluded from primary zero-shot
  macro evaluation.
