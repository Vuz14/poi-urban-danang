# Category Mapping V1

Generated: 2026-07-26 08:30:56 Asia/Saigon.

## Policy

- Original CSV category values are unchanged.
- Canonical labels are for supervised baselines and evaluation only.
- Category labels must not be used to create graph edges in Phase 1.

## Rule Order

- `cafe_dessert`: `cafe`, `ca phe`, `coffee`, `dessert`, `tra sua`, `espresso`, `kem`, `phong tra`
- `bakery`: `tiem banh`, `cua hang banh`, `banh ngot`, `bakery`, `donut`, `banh ran`, `banh mi`
- `bar_pub`: `quan nhau`, `quan bia`, `beer`, `bar`, `pub`, `karaoke`, `cocktail`, `ruou`, `beer club`
- `seafood`: `hai san`
- `vegetarian`: `an chay`, `mon chay`, `vegetarian`, `vegan`
- `quick_food_snack`: `an vat`, `via he`, `fast`, `an nhanh`, `snack`, `gian hang rong`, `takeaway`, `mang ve`, `sandwich`
- `asian_specialty`: `han quoc`, `nhat ban`, `trung quoc`, `thai lan`, `dai loan`, `quang dong`, `an do`, `pho`, `mi`, `lau`, `nuong`, `sushi`, `yakiniku`, `udon`
- `restaurant_general`: `nha hang`, `quan an`, `buffet`, `com`, `breakfast`, `bua sang`
- `retail_food`: `store`, `cua hang`, `shop online`, `tap pham`, `thuc pham`, `giai khat`, `nha cung cap`, `nha phan phoi`
- `other_unmapped`: no keyword match.

## Coverage Summary

| domain | rows | original_categories | mapped_categories | unmapped_categories | mapped_rows | unmapped_rows | canonical_categories | lt_5 | lt_10 | lt_20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| google_maps | 4928 | 126 | 108 | 18 | 4782 | 146 | 10 | 0 | 0 | 0 |
| foody | 225 | 18 | 18 | 0 | 225 | 0 | 8 | 4 | 4 | 5 |

## Canonical Counts

### google_maps

| canonical_category | count |
| --- | ---: |
| asian_specialty | 175 |
| bakery | 519 |
| bar_pub | 406 |
| cafe_dessert | 1313 |
| other_unmapped | 146 |
| quick_food_snack | 265 |
| restaurant_general | 1482 |
| retail_food | 511 |
| seafood | 83 |
| vegetarian | 28 |

### foody

| canonical_category | count |
| --- | ---: |
| asian_specialty | 4 |
| bakery | 3 |
| bar_pub | 12 |
| cafe_dessert | 29 |
| quick_food_snack | 35 |
| restaurant_general | 139 |
| retail_food | 1 |
| vegetarian | 2 |

## Artifact Hashes

```json
{
  "coverage_csv": "research/category_mapping_v1_coverage.csv",
  "mapping_file": "configs/category_mapping_v1.yaml",
  "mapping_sha256": "a4eae8e5798d6d5eeacbd71e5ce4539918f8390a5db4843feacdca39902f0a57"
}
```
