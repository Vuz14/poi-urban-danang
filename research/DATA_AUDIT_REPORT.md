# Data Audit Report

Last updated: 2026-07-26 Asia/Saigon.

## Canonical current files

- `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
- `dataset/processed/current_final/master_nodes_foody_clean_current.csv`

Manifest:

- `dataset/processed/current_final/current_final_manifest.json`

## Rebuild inputs

- Google POIs: `dataset/processed/poi_processed_gmap.csv`
- Foody POIs: `dataset/processed/poi_processed_foody.csv`
- Google voids: `dataset/sampling/urban_voids_google_maps.csv`
- Foody voids: `dataset/sampling/urban_voids_foody.csv`

## Current-final counts

| Domain | Total rows | Real POIs | Voids | Missing Lat/Lon | Duplicate Global_ID | Missing footprint PNG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Maps | 21,352 | 4,928 | 16,424 | 0 | 0 | 0 |
| Foody | 1,350 | 225 | 1,125 | 0 | 0 | 0 |

## Comparison to previous paper clean files

The current-final files preserve row counts, real POI counts, void counts,
coordinates, categories, and Global IDs relative to the previous clean files.

Known differences:

- Google `District` values were improved for many rows that previously had
  `Chưa xác định`.
- Foody has 7 updated `LLM_Input_Text` values.

## Limitations

- Dataset source terms/licenses and collection dates are not fully documented in
  a formal `DATA_CARD.md` yet.
- Frozen baseline archive is now verified at
  `backups/phase_0_5_source_backup_20260725_235335.zip`.
- The current-final files are clean for existing geometry PNG coverage, but they
  intentionally exclude 4 Google POIs and 86 Google voids from the v2c rebuild
  because corresponding geometry PNGs were missing.
- Full attrition details and removed-record reason codes are documented in
  `research/DATA_LINEAGE_AUDIT.md` and
  `research/data_lineage_excluded_records.csv`.
- Graph Phase 1 readiness statistics are documented in
  `research/GRAPH_DATA_READINESS.md`.
