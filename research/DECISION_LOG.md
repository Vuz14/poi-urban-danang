# Revision Phase B decisions

The active repository remains read-only. Frozen legacy source was verified in a temporary directory and committed before revision code. New behavior lives in revision/ only. Registry freezes Haversine size-4 label-independent grouping, strict majority, explicit overlap exclusion, corrected metrics, seeds and source-only selection. Data readiness is BLOCKED by unapproved mappings, repeated native IDs, incomplete provenance/permissions, stagewise lineage and target-text/image-preprocessing reviews. No approval is fabricated; no entities are merged. No Phase D or manuscript work was performed.

## Phase B.1

Phase B.1 (user-approved scope): use Global_ID record identity, with native-ID groups only for audit/split isolation. Retain all rows; do not auto-merge. The source split is label-independent at native-group level (42; fraction .15). Reconstruct model text from name/price/rating/review spans; drop category metadata by grammar. All 126 source mappings are proposals (18 strict/71 broad/23 weak/14 fallback), not approved. Strict-only primary supervision/eligibility; strict+broad/all are sensitivities. Photos use the locally cached CLIP preprocessing config; geometry retains ImageNet preprocessing. No target outcomes were computed or used. Automated engineering evidence passes, but eight human/provenance gates and all 144 mapping decisions remain unresolved; training and Phase D are BLOCKED.


## Phase B.2

Phase B.2 freezes triage bins exact,(0,5],(5,10],(10,25],(25,50],>50 m. <=50m defines review candidates only, never training grouping. All 23,460 candidates unresolved; static scan-coordinate assignment is not sufficient to label current pairs as artifacts. Native IDs are audit keys. A verified duplicate crossing any transitive native/verified component blocks split use; no automatic reassignment or row merging. New human review/split-recheck gate remains false.


## Phase B.3

User-approved Phase B.3 supersedes exhaustive human approvals. CONDITIONAL_PASS permits Phase D using rule-based strict primary/strict+broad sensitivity, unresolved proximity disclosure, native-audit split isolation, seven target-review exclusions and no raw release. Commit preregistration before any training. B0/B1 are fixed controls (epoch0, validation loss null), not trainable checkpoints. All source selections precede target reporting.


## Stage-1 recovery operational patch

User-approved operational exception: V1/105 interrupted after epoch5 is preserved; missing optimizer/scheduler/RNG state prevents exact continuation. New retry-1 starts epoch0 with identical science,config,seed and source inputs. Skip14 immutable completions after hashes; no automatic additional retry. Stage2 separated and requires all55 selections. See DEVIATION_LOG.md.


## V4 Stage-1 recovery (2026-10-01)

Explicitly authorized implementation-bug correction permits only the recorded encoder SHA transition, never a general scientific-fingerprint waiver. Keep25 existing selections and their historical code revisions immutable. Corrected V4/101 uses a new retry-1 from epoch0, with same config, seed101, split42 and registered inputs. All future jobs seal the deviation digest. Processor mode unchanged; scientific selection rule unchanged. Details: revision/recovery/v4_fix/README.md.


## Stage-2 output-isolation recovery (2026-10-01)

User-authorized Stage-2 recovery adopts B0/101 without rerunning and separates immutable source paths from exclusive output paths. All55 selections/reservations must validate in parent and child before model/target access. Only explicit sealed-failure retry reservations may create a new attempt; hard-killed unsealed attempts require an audit. Original Stage-1 manifest/artifacts and scientific evaluation protocol remain unchanged. Real target execution remains stopped.


## Phase-E implementation

Approved Phase-E clarification fe18dfb is an amendment, not an original preregistration claim. Earlier structural report access is disclosed. New paired percentile CI uses shared PCG64 seed/query resampling; frozen dz and exact32 sign flips unchanged. No numeric thresholds for class support or interval widths; no silhouette CI without saved contributions.
