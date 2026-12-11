# CSV Source Of Truth

Generated: 2026-07-26 Asia/Saigon.

The canonical CSV source-of-truth document is:

- `dataset/CSV_SOURCE_OF_TRUTH.md`

This research-level pointer exists so Phase 0.5 review bundles can include a
stable `research/` path. The active train/test CSVs are:

- Google Maps train/source: `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
- Foody test/target: `dataset/processed/current_final/master_nodes_foody_clean_current.csv`

Current fingerprints:

| File | Rows | SHA-256 |
| --- | ---: | --- |
| `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv` | 21352 | `0d63caa56cb9a197a5c6ff33301f350fbcce7717825a1430f06ae0b2f5ec560f` |
| `dataset/processed/current_final/master_nodes_foody_clean_current.csv` | 1350 | `1a0e863d8d1bc0057ae3399b61255dd7d2c2f642abd78cf3b7fee80738c516e8` |

For data attrition and graph-readiness details, see:

- `research/DATA_LINEAGE_AUDIT.md`
- `research/GRAPH_DATA_READINESS.md`
