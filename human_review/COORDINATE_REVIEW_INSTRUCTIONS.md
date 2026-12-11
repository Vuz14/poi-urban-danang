# Coordinate Group Review Instructions

Review one row per large duplicate-coordinate group.

Fill these reviewer-controlled fields:

- `group_interpretation`: must be one of
  `verified_duplicate_records`, `distinct_co_located_businesses`,
  `coordinate_assignment_artifact`, `mixed_group`, or `unresolved`.
- `reviewer_id`: stable human reviewer identifier.
- `reviewed_at`: review timestamp, ISO-like date/time preferred.
- `notes`: short evidence note. Required for every reviewed group.

Do not collapse nodes in this sheet. This is a review artifact only.

Use `earliest_confirmed_data_stage` rather than claiming root cause. The audit
currently confirms duplicates at `dataset/processed/poi_processed_gmap.csv`;
it does not prove whether the issue originated at crawl/raw source.
