# Source/target text leakage audit

**Original text leaks labels. Revised field reconstruction removes the explicit metadata path.**
All 4,928 source and 225 target real records contain a structured category segment equal to
that row's Category field. Raw LLM_Input_Text must never be sent directly to the encoder.

| Field/span | Model text | Other use |
|---|---|---|
| template.name | allowlisted parsed span | Natural venue words retained |
| template.price | allowlisted parsed span | Original content, no generated replacement |
| template.rating | allowlisted parsed span | Original formatting retained; scale provenance unresolved |
| template.reviews | allowlisted parsed span | Natural language content retained |
| template.category | discarded structurally | Original segment hash retained for audit only |
| Category/raw_label | never serialized | Source strict-label supervision or target evaluation metadata |
| canonical_label/canonical_group/label | never serialized | Loss/evaluation metadata only |
| Foody_label/evaluation_label | never serialized | Human mapping/evaluation metadata only |
| taxonomy_mapping/mapping_type | never serialized | Review/cohort eligibility masks only |
| RestaurantID/Global_ID/coordinates | never serialized | Record bookkeeping, audit/split isolation, geometry |

Flow: immutable CSV -> `build_model_text` parses the known anchored field grammar -> emits
only name/price/rating/review spans -> `load_rows.text` -> `batch_modalities.texts` -> revision
encoder text branch. Source labels reach contrastive loss separately. No row dictionary is
concatenated into model text. Target labels never select checkpoints or feed the encoder.

Unknown/ambiguous templates or metadata markers inside allowed spans become null text with
a false mask, not raw fallback text. Natural words such as cafe in a genuine name/review are
not removed by looking up ground truth. This is field separation, not ground-truth-driven
word censoring.

Counterfactual audit on both complete snapshots: mutate explicit row label fields and replace
the entire template category segment with a sentinel. **0 changed sanitized outputs and 0
forbidden metadata markers** after reconstruction (4,928 + 225 records). All templates parsed;
no records were removed. The audit writes hashes and field decisions, not embeddings.
The metadata audit blocks torch/transformers/model/retrieval imports; its loaded-module check
is empty. Synthetic tests also prove the forwarding boundary and rejection of malformed text.

Unresolved: the generator script/prompts and raw origin of retained name/review/rating/price
spans were not found. These spans might have historical enrichment effects not detectable by
structural parsing. No claim that all semantic/provenance leakage is eliminated is made.
The original frozen code remains unchanged for forensic compatibility and still reads mixed
text; the isolated revision runner is the only intended revised entrypoint.

Evidence: [target field audit](audit_20260928_b1/foody_text_audit.json),
[target per-record decisions](audit_20260928_b1/foody_text_fields.jsonl),
[source field audit](audit_20260928_b1/google_maps_text_audit.json).
