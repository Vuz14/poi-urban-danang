# POI Image Key Audit

Generated: 2026-07-26 08:24:46 Asia/Saigon.

## Lookup Policy

- `legacy_image_lookup`: uses `RestaurantID` only.
- `canonical_image_lookup`: tries `Global_ID` first, then `RestaurantID`, then audit-confirmed alternate ID fields.
- The audit is evidence-only and does not modify CSVs, images, checkpoints, or old results.

## Summary

| domain | total_real_poi | match_by_Global_ID | match_by_RestaurantID | match_by_other_key | unmatched | multiple_files | corrupt_unreadable_files | legacy_RestaurantID_matches | canonical_matches | image_file_count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| google_maps | 4928 | 4767 | 0 | 0 | 161 | 0 | 0 | 0 | 4767 | 4767 |
| foody | 225 | 0 | 225 | 0 | 0 | 0 | 0 | 225 | 225 | 225 |

## Inputs

```json
{
  "foody": {
    "canonical_matches": 225,
    "corrupt_unreadable_files": 0,
    "csv_path": "dataset\\processed\\current_final\\master_nodes_foody_clean_current.csv",
    "csv_sha256": "1a0e863d8d1bc0057ae3399b61255dd7d2c2f642abd78cf3b7fee80738c516e8",
    "image_dir": "dataset\\poi_images_foody",
    "image_file_count": 225,
    "legacy_restaurantid_matches": 225,
    "match_by_restaurantid": 225,
    "total_real_poi": 225
  },
  "google_maps": {
    "canonical_matches": 4767,
    "corrupt_unreadable_files": 0,
    "csv_path": "dataset\\processed\\current_final\\master_nodes_google_maps_clean_current.csv",
    "csv_sha256": "0d63caa56cb9a197a5c6ff33301f350fbcce7717825a1430f06ae0b2f5ec560f",
    "image_dir": "dataset\\poi_images_ggmap",
    "image_file_count": 4767,
    "match_by_global_id": 4767,
    "total_real_poi": 4928,
    "unmatched": 161
  }
}
```

## Conclusion

Use `legacy` mode to reproduce the historical loader behavior. Use `canonical` mode only in explicitly named new runs/artifacts.
