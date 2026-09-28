# Data Lineage Audit

Generated: 2026-07-26 Asia/Saigon.

## Attrition Summary

| domain | processed_input_real_pois | removed_missing_or_invalid_coordinates | removed_outside_danang_bbox | removed_missing_building_footprint_png | current_final_real_pois | total_removed |
| --- | --- | --- | --- | --- | --- | --- |
| google_maps | 5305 | 0 | 373 | 4 | 4928 | 377 |
| foody | 262 | 0 | 37 | 0 | 225 | 37 |

## Removed Records File

- `research\data_lineage_excluded_records.csv`

## Interpretation

- Google processed POIs go from 5,305 to 4,928 because 373 rows are outside the locked Da Nang bbox and 4 bbox-valid rows have no matching building-footprint PNG.
- Foody processed POIs go from 262 to 225 because 37 rows are outside the locked Da Nang bbox.
- No rows were removed for missing/invalid coordinates in the current processed inputs.
- The clean_v2 land filter was unavailable because `geopandas` was not installed; no row is attributed to land-polygon removal.
