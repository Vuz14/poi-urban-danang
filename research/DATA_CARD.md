# POI Urban revision data card

Status: **BLOCKED ? evidence incomplete; no training or target report authorized.**
This document distinguishes direct source-only checks from inherited target evidence.

## Origin, dates and permissions

Platforms: Google Maps (source) and Foody (locked report-only target), Da Nang.
Collector identity, collection timestamps, collection tool/version, applicable source terms,
redistribution permissions and image/text licenses: **not verified**. No collection date is
inferred from filesystem modification times. Source mtimes and audit UTC are recorded in
`revision/source_data_audit.json`; they are artifact metadata only. Terms must be documented
from actual collection records before the gate can pass. No external enrichment was run.

## Lineage and immutable snapshots

Prior lineage audit records Google 5,305 processed POIs -> 4,932 inside the locked Da Nang
bounding box (373 outside) -> 4,928 with footprints (4 missing). It records Foody 262 -> 225
(37 outside the bounding box; zero footprint removals). Neither domain had coordinate-invalid
removals in that audit. Land-polygon filtering was unavailable, not a claimed cleaning step.
Google void attrition also removed 86 footprint-missing candidates according to the prior audit.
These stagewise reasons remain inherited evidence until intermediate manifests/row IDs are
independently reconciled. Raw collection-to-processed attrition is unknown.

| Snapshot | Real POIs | Void candidates | Raw categories | Nonempty LLM_Input_Text |
|---|---:|---:|---:|---:|
| Google processed | 5,305 | 0 | 137 | 5,305 |
| Google current-final | 4,928 | 16,424 | 126 | 4,928 |
| Foody processed, prior audit | 262 | 0 | 20 | 262 |
| Foody current-final, prior audit | 225 | 1,125 | 18 | 225 |

Paths below are relative to the read-only `D:/poi_urban` input repository.

| Snapshot path | SHA-256 |
|---|---|
| dataset/processed/poi_processed_gmap.csv | 08a303b1b0b80572f916e6d3059876fea7e0ef273edae091bfcb92e1db4d69fc |
| dataset/processed/current_final/master_nodes_google_maps_clean_current.csv | 0d63caa56cb9a197a5c6ff33301f350fbcce7717825a1430f06ae0b2f5ec560f |
| dataset/processed/poi_processed_foody.csv (prior Phase A hash) | 5beed72fcf1a41718c82b3f54b602b828cee234dfda2b7831a37160a515b86dd |
| dataset/processed/current_final/master_nodes_foody_clean_current.csv (prior Phase A hash) | 1a0e863d8d1bc0057ae3399b61255dd7d2c2f642abd78cf3b7fee80738c516e8 |

No target dataset was opened for this Phase B implementation or test suite. Inherited target
claims are explicitly not a fresh verification. Input files are never copied over, edited, or
used as output paths. Future allowed runs record CSV and consumed-image SHA-256 values.

## Image lookup and missingness

Source-only filename audit independently reproduces **0/4,928** legacy RestaurantID matches
and **4,767/4,928** canonical Global_ID matches: **161 missing (3.267%)**. This is a lookup-policy
change, not an improvement in the collected images. The inherited Foody image audit reports
225/225 matches by RestaurantID. Geometry filename coverage is 4,928/4,928 for source;
inherited Foody coverage is 225/225. Fresh image decode validation was not run.

Nonempty generated text is not evidence of factual accuracy or absence of category leakage.
The construction of `LLM_Input_Text`, especially possible target-label injection, must receive
human review before target reporting. Source/target text regeneration is out of scope.

Revision loader returns geometry, text, per-node image, and individual image-slot masks.
The revision encoder only encodes observed rows/slots and excludes padding from mean pooling;
all-missing nodes return zero and invalid retrieval embeddings are excluded. Tests use synthetic
features and prove placeholder invariance. No empirical modality-robustness claim follows.
Image tensor normalization currently matches legacy ImageNet preprocessing; suitability for
CLIP and consistency with B0/B1 must be explicitly reviewed before experiments.

## Identity, coordinates, duplicates and voids

Entity ID = platform + percent-encoded native Place_id/RestaurantID, with preserved Global_ID
fallback only when native IDs are absent. Native identifiers remain strings. Group IDs hash
sorted member entity IDs. Duplicate entity IDs stop loading; no automatic entity merge.
Duplicate coordinates retain distinct entities. Source counts are in `revision/source_data_audit.json`;
whether these are collection artefacts or genuinely co-located POIs remains a human question.
Source train/validation is disjoint by entity ID; co-located entities are not silently merged.
Coordinates are interpreted as latitude/longitude degrees and validated for finite/range validity;
upstream coordinate reference-system/provenance evidence still requires review.

Revised grouping uses Haversine metres, Earth radius 6,371,000 m, size 4, no radius cap,
lexical entity anchor and distance/entity-ID tie breaking over remaining entities within each split.
Labels never determine geometric groups. The exact rule and partial-group policy are registered
before target evaluation. Legacy degree-Euclidean grouping remains an explicit compatibility path.

Void rows are excluded from semantic training, validation and retrieval. They are unlabeled
candidate/weak-negative sites only; this revision does not use them as a semantic class or as
proven bad business locations.

## Taxonomy approval gate

`revision/category_mapping_126.csv` contains exactly all 126 source raw categories and support
counts. Mappings are proposals traced to the existing eight-row appendix, not validated labels.
Unmatched or multiply matched labels stay UNRESOLVED/fallback. All broad/weak/fallback rows
require named human reviewer, date, approval status and evidence. No approval has been supplied.
Target labels are metadata for evaluation only, never passed to the encoder or used to select
checkpoints. Their absence from generated input text has not yet been proven.

The machine gate `revision/data_gate.json` stays BLOCKED until collection/terms, full lineage,
duplicate/entity policy, target text leakage, image preprocessing and mapping reviews are documented.

## Newly observed source identity blocker

Source filename/identity audit found 799 repeated native RestaurantID values covering 1780 rows (3947 distinct native IDs among 4,928 records). The revision loader deliberately refuses these duplicate identities. No rows were merged or assigned artificial new entity identities. A human-approved, versioned record-resolution policy and a newly hashed source snapshot are required before training. Source coordinate duplicates comprise 648 groups containing 3,517 rows; shared coordinates alone are not entity evidence.
