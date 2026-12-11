# Category Mapping Human Validation

Status: `PENDING_HUMAN_REVIEW`.

Phase 1C's previous `CATEGORY_MAPPING_MANUAL_VALIDATION.md` is deprecated as
validation evidence because reviewer labels were auto-copied from automatic
labels.

The Phase 1D review sheet is intentionally blank in all reviewer-controlled
columns:

- `reviewer_canonical_label`
- `error_type`
- `reviewer_id`
- `reviewed_at`
- `notes`

Review sheet:
`human_review/category_mapping_review_sheet.csv`.

After a human reviewer completes it, run:

```bash
python graph_pipeline/summarize_completed_category_review.py
```

Official five-seed Phase 1 remains NO-GO until the completed review summary
passes semantic validation.
