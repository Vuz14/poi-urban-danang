# POI Urban revision data card ? Phase B.1

Decision: **BLOCKED for training, target model evaluation/retrieval and Phase D.**
Phase B.1 permits metadata/leakage/lineage and image decode/preprocessing audits only.
No model consumed target records. All frozen/legacy data, runs and graph paths remain untouched.
This version supersedes Phase B's native-ID-as-entity and mixed-text assumptions.

## Sources, dates and terms

Google Maps is source; Foody is the locked target; geography is Da Nang.
Original collection dates, method/tool version, collector, permissions/terms/licenses,
raw-collection lineage and text-generation provenance remain **UNRESOLVED**.
Filesystem mtimes and manifest creation times are artifact metadata, not collection dates.
No permission, legal compliance or redistribution right is inferred from local file possession.
See [evidence requests](revision/phase_b1/UNRESOLVED_EVIDENCE.md).

## Hashes and verified processed-to-clean lineage

Paths below are relative to read-only D:/poi_urban. No raw data were edited.

| Input | SHA-256 |
|---|---|
| dataset/processed/poi_processed_gmap.csv | 08a303b1b0b80572f916e6d3059876fea7e0ef273edae091bfcb92e1db4d69fc |
| dataset/processed/poi_processed_foody.csv | 5beed72fcf1a41718c82b3f54b602b828cee234dfda2b7831a37160a515b86dd |
| dataset/processed/current_final/master_nodes_google_maps_clean_current.csv | 0d63caa56cb9a197a5c6ff33301f350fbcce7717825a1430f06ae0b2f5ec560f |
| dataset/processed/current_final/master_nodes_foody_clean_current.csv | 1a0e863d8d1bc0057ae3399b61255dd7d2c2f642abd78cf3b7fee80738c516e8 |

The B.1 audit independently read processed, intermediate clean_v2c, and current-final snapshots.
It compared multisets of native audit value + rounded coordinates + raw category (retaining
multiplicity), then footprint-filtered Global_ID inventories. These are lineage matching keys,
not canonical identity assertions. All checked count/key/ID reconciliations passed.

| Stage | Google real POIs | Foody real POIs |
|---|---:|---:|
| Processed input | 5,305 | 262 |
| Coordinate-invalid removed | 0 | 0 |
| Outside locked bbox removed | 373 | 37 |
| Bbox kept / clean_v2c real rows | 4,932 | 225 |
| Missing-footprint rows removed historically | 4 | 0 |
| Current-final real rows | 4,928 | 225 |

BBox: latitude 15.90?16.20, longitude 108.00?108.35. The old land-polygon filter was unavailable;
no land-polygon exclusions are claimed. Google void candidates: 16,510 -> 16,424 (86 missing
footprints); Foody void candidates: 1,125 -> 1,125. Current totals: 21,352 / 1,350.
Raw collection -> processed input is **not** resolved by these downstream reconciliations.
Per-row historical exclusions and intermediate hashes are in the B.1 lineage reports.

## Identity, duplicate control and source split

Record key: platform-scoped preserved Global_ID. It denotes a dataset record, not a verified
real place. RestaurantID/Place_id values are **audit and split-isolation keys only**. No records
were merged or deleted; no canonical place IDs were inferred. Missing/duplicate Global_ID
fails explicitly rather than substituting a native place identity.

Google: 799 duplicate native-ID groups cover 1,780 records (3,947 distinct native values).
Foody metadata: 0 repeated native-ID groups among 225 records. Real-place identities remain
unresolved for all 4,928 / 225 records; that is reported separately from duplicate counts.
Source split sorts native-audit groups and uses Random(42).random()<0.15 for validation.
Each entire group travels together; missing native IDs form singleton record units.
It retains 4,928 records: 4,202 train / 726 validation; zero overlapping record IDs or native
audit groups. Split assignment does not read labels or target data. Class balance is reported,
not silently forced by moving records across their audit groups.

Coordinate audit uses a fixed 10m Haversine radius and connected components, not an identity
model. Google has 648 exact-coordinate groups and 671 near-coordinate components (3,607
records); Foody has 38 exact/near components (98 records). Google has 84,712 near pairs,
184 with nonzero distance; 22,781 near pairs cross the source split. This is an unresolved
spatial-dependence risk, not a verified same-place relation. No coordinate-based auto-merge
or unrequested split rule was applied. Upstream rounding/geocoding/CRS provenance is unresolved.

## Text fields and leakage separation

The legacy LLM_Input_Text template explicitly contained the Category value in all 4,928
source and 225 target real records. The revision reconstructs text from named spans only:
name, price, rating and reviews. The entire category span is discarded by grammar, without
using its value to remove words. All other row fields (source/target Category, canonical and
evaluation labels, taxonomy fields, IDs, coordinates) are excluded from model text.
Unknown/ambiguous templates or metadata markers in allowed spans yield null/false text mask.

All 5,153 audited templates reconstructed; counterfactual metadata/category-span mutation
changed zero outputs, and zero forbidden metadata markers remained. Natural venue words in
names/reviews remain, since they are not label fields. These are structural guarantees only:
origin of retained spans and any historical LLM enrichment are unresolved. No broad claim of
eliminating all semantic leakage is made. Source strict labels supervise loss only; target
labels are evaluation metadata only. Audit records contain field decisions/hashes, not embeddings.

## Images, preprocessing and missingness

After actual decoding and registered preprocessing, Google legacy lookup has 0/4,928 usable
photos; canonical Global_ID lookup has 4,767/4,928. Missing photos: 161 (3.267%). Foody
metadata audit has 225/225 usable photos under RestaurantID lookup. Geometry: 4,928/4,928
and 225/225 usable. No matched asset failed decoding/preprocessing.

Photos use RGB, bicubic shortest-side resize 224, center crop 224 and mean/std from the
locally cached CLIP preprocessor JSON. Geometry uses white alpha composition, RGB, bilinear
224x224 resize and ImageNet normalization. The photo path corrects the earlier ImageNet
normalization mismatch; no target metric selected preprocessing. Exact cached config/raw and
preprocessed asset hashes are recorded. No model/CLIP encoder was constructed by the audit.

Missing/failed assets remain null; per-image-slot and per-node masks propagate into the encoder.
Zero tensors are masked batching storage, not fabricated observations. Only observed slots
are pooled. Every record remains in the manifest. Successful decoding is not proof of image
relevance, authenticity, rights or modality robustness; none of those claims is made.

## Canonical taxonomy and primary cohort

All 126 raw Google labels are reclassified as proposals under the requested venue-intent rubric:
18 strict, 71 broad, 23 weak, 14 fallback. No proposal is approved. Generic cafe/restaurant,
bakery and explicit vegetarian intents may preserve intent; cuisine/service/experience collapses
are broad; uncertain retail-online and bar-drinking fits are weak. Insufficient/ambiguous/non-food
matches remain fallback. Organic is not automatically vegetarian; steak is not automatically fast food.

A separate 18-label target-vocabulary proposal sheet records exact observed labels and mixed
intents; it is metadata inspection, not target model evaluation. All human decisions/reviewer/date
fields remain pending. Strict proposals also require explicit human approval.

Primary uses strict-aligned source supervision and strict mapped target query/candidate groups.
All group members must pass primary eligibility; weak/fallback and broad are excluded from
primary retrieval. Non-strict source records remain label-masked spatial context; no row is
silently deleted. Strict+broad and all-mapping reports are separately labelled sensitivities;
unmapped groups stay unscorable with recorded exclusions even in the all report.

## Voids and limitations

Void rows are excluded from semantic training/validation/retrieval and are never a semantic
POI category or proven bad business site. They remain preserved unlabeled candidate/weak-negative
data. Current data/protocol changes are explicit revisions, not frozen-baseline parity claims.
No training, target embeddings/retrieval/metrics, manuscript edits or graph changes occurred.
The machine gate distinguishes passed engineering checks from unresolved human/provenance gates.
Full audit artifacts: [Phase B.1 index](revision/phase_b1/README.md).


## Phase B.2

Phase B.2 update (supersedes earlier missing-template-source statement): static dataset/processed/preprocessed.py builds Foody text. Google earliest matching text is poi_data_ggmap.csv (1,780 ambiguous native-key associations). Foody raw field/derived-content matches do not establish authentic collection; seven current reviews first match the processed stage and remain unresolved upstream. Source split unchanged, 23,460 cross-split <=50m candidate pairs unresolved. No pair identity automatically approved. Static Google crawler uses scan coordinates, with no verified execution-to-current-row linkage. See revision/phase_b2/TEXT_FIELD_LINEAGE_REPORT.md and COORDINATE_TRIAGE_REPORT.md. Dates, permissions, full causal lineage and human reviews remain unresolved.


## Phase B.3

Phase B.3 user-approved conditional research gate: taxonomy is rule-based, versioned and not manually validated. Strict primary; strict+broad sensitivity; weak/fallback excluded primary. Native-ID groups alone define source split isolation; all proximity candidates remain unresolved, with full B.2 distance bins and113-pair stratified appendix sample. Seven untraceable Foody review spans excluded from model text; retained spans have hashes and earliest local content stage in revision/phase_b3/field_lineage.csv. Collection dates/method/terms/permissions and original generation remain unverified limitations. No raw dataset release. This policy supersedes exhaustive-review blocking requirements, not the underlying uncertainties.
