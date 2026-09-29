# Coordinate pair review

Use the v2 coordinate_human_review_queue.csv, joining both record IDs to source_records.csv for unchanged names/native values/coordinates. Keep all rows and IDs. Blank decision means unresolved; do not use name/category/proximity alone as approval.

Allowed reviewer_decision values:
- verified_duplicate: independent evidence establishes the same venue record; cite evidence and temporal context.
- distinct_co_located_business: independent evidence identifies separate businesses sharing a location.
- coordinate_assignment_artifact: evidence connects these records to a faulty/fallback/scan-coordinate assignment.
- unresolved: insufficient, contradictory, or missing evidence.

For every resolved decision fill review_evidence, reviewer, reviewed_at. Preserve the original classification and rationale as audit proposals. Evidence should identify source artifact/record/URL and observation date; do not invent provenance or approval. Native IDs are not canonical place IDs.

The checker fails if any verified duplicate component crosses train/validation. Do not merge records or alter source CSVs to pass. Human review and an approved split revision are required when blocked. All 23,460 candidate pairs are currently unresolved.
