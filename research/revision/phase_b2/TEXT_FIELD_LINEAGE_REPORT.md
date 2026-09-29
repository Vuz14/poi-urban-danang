# Phase B.2 text-field lineage

Authoritative evidence: audit_20260929_b2_v2/text_field_lineage.csv, foody_raw_text_component_lineage.csv, static_lineage_evidence.json, and input_hashes.json. All inspection was metadata-only; no historical preprocessing scripts were imported or executed.

Model text remains B.1 allowlisted name, price, rating, and reviews spans of LLM_Input_Text. The category span is discarded; category/canonical/evaluation/taxonomy fields never become model input through this builder. The lineage table also tracks the discarded category to make its separation visible.

## Earliest confirmed content, not verified collection

Google: all 4,928 current records have matching name/price/rating/review spans in dataset/processed/poi_data_ggmap.csv. Of these, 3,148 have a unique native-ID candidate; 1,780 have multiple candidates and remain ambiguous. Field matches record exact candidate row numbers and hashes. The reviewed Google crawler does not construct aggregated_reviews or LLM_Input_Text. The earlier aggregation/template-generation artifact was not located among the inspected dataset scripts. Original review generation and collection remain UNVERIFIED.

Foody: all 225 name, price, category, and rating spans match poi_data_foody.csv. Review spans match there for 218 records; seven first match poi_processed_foody.csv. This supersedes the B.1 statement that no template generator was located: dataset/processed/preprocessed.py explicitly builds the Foody template from restaurant fields and grouped comments.

The local dataset/raw/restaurant_FINAL.csv has 1,221 rows; reviews_FINAL.csv has 4,469 rows. For the 225 current records, name/price/category each match raw content. All 225 ratings match the statically documented formatting transform (including its /5 literal and review count). Reviews: eight exact raw comment matches, 210 documented whitespace-cleaning/concatenation matches, seven unresolved raw-to-processed changes. Do not infer that /5 establishes the platform rating scale. Per-record candidate and matching row numbers are retained.

Foody native values differ in serialization (1036 vs 1036.0). The v2 audit normalizes integer-valued Foody strings ONLY for lineage candidate matching using Decimal. It does not change record IDs, source split keys, or any input data. Stage order follows the observed file dependencies, not filesystem timestamps. The first run audit_20260929_b2 is retained as superseded diagnostic evidence: exact-string matching missed these Foody candidates; do not use it as the final lineage result.

## Unresolved causal lineage

Static prepare_data.py optionally summarizes the ENTIRE category-containing LLM_Input_Text using a transformers pipeline and falls back to original text on errors. No execution receipt shows whether that branch ran. Matching spans are evidence of local content continuity, not proof that reviews were never influenced by labels. The seven changed review spans require generation/edit logs. Raw filenames, source-code presence, and matching native values do not verify collection authenticity, dates, licenses, permissions, or place identity. Every raw-origin record remains origin_verified=False.

B.1 field-boundary separation remains in force; text origin and permission gates remain BLOCKED. No metadata finding is used to tune a model or target retrieval.
