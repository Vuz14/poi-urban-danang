# Category Review Instructions

Fill this sheet by human review only. Do not use a script to copy automatic
labels into reviewer fields.

Required reviewer fields:

- `reviewer_canonical_label`: one canonical taxonomy label from
  `configs/category_mapping_v1.yaml`.
- `reviewer_id`: stable human reviewer identifier.
- `reviewed_at`: review timestamp, ISO-like date/time preferred.

Conditional fields:

- `error_type`: required when `reviewer_canonical_label` differs from
  `automatic_canonical_label`.
- `notes`: required when `reviewer_canonical_label` differs from
  `automatic_canonical_label`; optional for correct rows.

Do not fill a `correct` column. The summary script computes correctness from
`reviewer_canonical_label == automatic_canonical_label`.
