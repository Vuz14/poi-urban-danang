# Phase B.2 coordinate-proximity triage

Authoritative audit: `audit_20260929_b2_v2`. Audit-only; no training or model/retrieval calls.

All 4,928 source POI records retain their B.1 split: 4,202 train and 726 validation. All 21,352 source input rows, including voids, remain unchanged on disk. No rows merged, deleted, jittered, or assigned invented coordinates. Voids are not duplicate-business candidates.

The full Cartesian product contains 3,050,652 cross-split pairs, each counted exactly once using Haversine (Earth radius 6,371,000 m).

| Distance | Pairs |
|---|---:|
| exact (0 m) | 22,748 |
| (0, 5] m | 16 |
| (5, 10] m | 17 |
| (10, 25] m | 223 |
| (25, 50] m | 456 |
| >50 m | 3,027,192 |

The 23,460 pairs at <=50 m are the predeclared proximity candidates, all in `coordinate_human_review_queue.csv`; none is truncated by top-k. The >50 m pairs are counted exhaustively, remain identity-unresolved, and are outside this proximity queue. This is an audit threshold, not a training grouping rule. `source_records.csv` plus immutable B.1 membership reconstructs every pair.

Classification counts: verified_duplicate 0; distinct_co_located_business 0; coordinate_assignment_artifact 0; unresolved 23,460. Exact coordinates, different names, shared categories, or native identifiers alone do not prove any of the first three classifications. The five existing large-coordinate review rows have blank reviewer/date/interpretation fields; no approval was imported.

Static `dataset/raw/crawl_danang_ggmap_1.py:205` assigns scan latitude/longitude to records. `fix_coords_ggmap.py` contains a geocoder replacement path. These are observed possible mechanisms, not execution evidence linking a particular current pair to an assignment artifact. Neither script was run. Seek collection/reprocessing logs and independently checked place/address evidence before classifying.

## Split proof and future decisions

Current union of native-audit groups and available verified links contains 3,947 components, 4,928 records, zero cross-split components, and ZERO verified duplicate links. Native IDs remain audit/isolation keys, not canonical place IDs. This proves current key isolation only; it does not prove unresolved pairs are distinct or eliminate spatial dependence.

`isolation_proof` validates pair IDs, requires reviewer/date/evidence for resolved decisions, unions native groups with verified-duplicate links transitively, and rejects any component crossing splits. Synthetic tests cover within-split verified links, direct and transitive cross-split rejection, missing evidence, and record preservation. Distinct-business/artifact decisions do not union rows.

Any newly verified duplicate crossing the existing split returns BLOCKED. No split is silently repaired: a separately reviewed split revision and a fresh proof are required before training. Re-run the checker after every review update; its successful result is not an assertion that reviewer evidence itself is authentic.

```
D:/poi_urban/venv/Scripts/python.exe -B scripts/check_revision_split_isolation.py --membership research/revision/phase_b1/audit_20260928_b1/source_split_membership.csv --reviews research/revision/phase_b2/audit_20260929_b2_v2/coordinate_human_review_queue.csv
```
