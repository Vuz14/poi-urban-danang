# Decoded/preprocessed asset audit

| Platform | Real records | Legacy usable photos | Canonical usable photos | Missing photo records | Usable geometry |
|---|---:|---:|---:|---:|---:|
| Google Maps | 4,928 | 0 | 4,767 | 161 | 4,928 |
| Foody (metadata audit only) | 225 | 225 | 225 | 0 | 225 |

Every matched asset was decoded and passed through the same pure preprocessing function used
by the revised loader. Output is finite float32 CHW (3,224,224); arrays are discarded after
hashing. Zero matched photo/geometry decode or preprocessing failures were found. These are
input tensors, not embeddings; no encoder, training, retrieval or model metrics were run.

Google's discrepancy is explained by lookup keys: legacy RestaurantID filenames find no
photos; canonical Global_ID filenames find 4,767. No extra photos were fabricated, downloaded
or inferred. Missing photos remain null paths with false node/slot masks; tensor zero storage
is only batch padding and never counted as an observation. No POI row is silently dropped.
The per-record manifests retain all 4,928/225 records and every mask.

Photos: RGB; bicubic shortest-side resize to 224; center crop 224; mean/std from the cached
CLIP preprocessor JSON. This explicitly corrects Phase B's ImageNet-normalized photo inputs.
Geometry: white alpha composition, RGB, bilinear 224x224 resize, ImageNet mean/std.
The cached JSON and its SHA-256 are recorded; no model or external service was accessed.
Exact numeric photo slots 1..5 or exact single filenames are accepted; arbitrary filename
prefix matches are not allowed. Padded/failed slots are excluded from mean pooling.

Usable means successful decode and finite registered preprocessing, not proof of relevant
image content, authenticity, collection rights, or semantic robustness. Those claims are not
made. Rights/collection provenance remain unresolved.

Evidence: [source image audit](audit_20260928_b1/google_maps_image_audit.json),
[target image audit](audit_20260928_b1/foody_image_audit.json),
[decoded asset hashes](audit_20260928_b1/decoded_assets.jsonl),
[source masks](audit_20260928_b1/google_maps_modality_manifest.jsonl),
[target masks](audit_20260928_b1/foody_modality_manifest.jsonl).
