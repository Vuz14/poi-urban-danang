# Revision Phase B verification

No experiment or training run was executed. Initial synthetic command: D:/poi_urban/venv/Scripts/python.exe -B -m unittest discover -s tests/revision -p test_phase_b.py -v. Result: 27 tests passed in 5.568 s. Additional synthetic source-reader and one-report reservation coverage was then added. Final canonical command: D:/poi_urban/venv/Scripts/python.exe -B scripts/verify_revision_phase_b.py. Its unique research/revision/verification directory records complete command/config/code hashes/environment/stdout/stderr/results. Source-only CSV/image-filename audit independently confirms 4,928 real POIs, 126 categories, 0 legacy versus 4,767 canonical image matches; 799 duplicated native IDs cover 1,780 rows. Target evidence is inherited from Phase A and audit snapshots only.

Final verification: 31 synthetic tests PASS; unittest 3.501 s; process 5.920 s. Artifact directory: `research/revision/verification/20260928T082909_953874Z`. Data-gate command returned expected exit code 2 (BLOCKED). Source-only audit command: `python -B scripts/audit_revision_source.py --output research/revision/source_audit_reproduced_20260928.json`. Final protection check: all 17 overlay hashes and frozen archive/manifest hashes unchanged; active main HEAD unchanged.

Target snapshot hash/offline-cache guard follow-up: 32 synthetic tests PASS, unittest 3.371 s, process 5.564 s. Verification: `research/revision/verification/20260928T083126_961836Z`. The new target-hash test uses a temporary synthetic CSV and rejects it before model construction; real Foody data remains unopened.

## Phase B.1

Phase B.1 metadata-only audit: D:/poi_urban/venv/Scripts/python.exe -B scripts/audit_revision_phase_b1.py --run-id audit_20260928_b1. An initial syntax error was corrected before data processing began. The completed unique audit records command, environment, source/output hashes and forbids model/retrieval imports. Source/target metadata, template spans, lineage and decoded/preprocessed image assets only; zero target model forwards/embeddings/retrieval metrics. Source 4,202/726 split has zero native-group overlap and keeps 4,928 rows. Google 4,767 usable photos/161 missing; Foody 225 usable photos; all matched geometry decodes. Synthetic verification: 48 tests passed in 32.274 s (43.653 s process), evidence research/revision/verification/20260928T141843_874536Z. Data-gate exit 2 expected: BLOCKED, no approvals inferred.


## Phase B.2

No experiment performed. Phase B.2 metadata audit commands: python -B scripts/audit_revision_phase_b2.py --run-id audit_20260929_b2 and --run-id audit_20260929_b2_v2. V2 supersedes v1 lineage matching. Source cross-pairs 3,050,652; <=50m unresolved candidates 23,460; no verified links. Raw Foody field content inspected only; no model execution. See phase_b2 reports and regression verification.

Final B.2 verification: 61 synthetic tests PASS (45.841 s unittest), research/revision/verification/20260929T095909_406318Z. Data-gate exit 2 expected; 9 human/provenance checks unresolved. All protected archive/manifest/overlay hashes, audit input hashes, and active worktree status/HEAD match prior evidence. No experimental run.


## Phase B.3

B.3 pretraining validation:67 synthetic tests PASS (3.954s), verification/20260930T084622_846329Z. Synthetic cached V4/B1 forwards PASS with source-only guard. No training or target model execution before preregistration commit. Authorized next command: python -B scripts/run_phase_d_matrix.py --campaign-id phase_d_20260930_v1. Per-run unique outputs, command/config/seed/revision/env/stdout/stderr/metrics and campaign interpretation are recorded.


## Stage-1 recovery patch verification

No training/target evaluation executed. Full synthetic command: D:/poi_urban/venv/Scripts/python.exe -B -m unittest discover -s tests/revision -p test*.py -v. 76 tests PASS (24.817s); evidence research/revision/recovery/verification. Read-only recovery inspection verifies14 completed artifact trees, the interrupted attempt,55 scientific file pins against a77dee9 and9,679 observed source assets. V1/105 retry-1 exists empty. Forty jobs remain pending.


## Windows Stage-1 launch guard fix

No experiment executed. Captured Windows subprocess audit args (executable=None, serialized str) and blocked the probe before OS spawn. Semantic validation tested with Windows paths/quoting and negative Stage2/target/shell cases. Full synthetic suite85/85 PASS in44.863s; evidence research/revision/recovery/windows_launch_fix/verification. Read-only inspection:14 complete,1 pre_spawn_blocked empty retry-1,40 pending. Existing17 runtime files, original completed/interrupted artifacts and scientific/input hashes unchanged. Training remains stopped.


## Tee/stdout compatibility fix

No experiment executed. Mocked Transformers-style stdout.isatty tests cover TTY/non-TTY/unsupported streams, attribute forwarding, write/flush and stderr logging. Full synthetic suite93/93 PASS in11.364s, evidence research/revision/recovery/tee_fix/verification. Source-only and Stage2 denial tests still pass. Read-only verification:15 completed,1 planned V2/101 retry-1,39 pending; all original completed/failed artifacts and runtime hashes unchanged. V2 failed before any epoch; new retry stays empty. Base recovery plan and preregistration unchanged.


## V4 Stage-1 bug verification (2026-10-01)

No training or target evaluation. Authorized source-only CUDA anomaly forward/backward diagnostic: pre-fix IndexPutBackward0 fails with CUDABoolType[24]; post-fix passes with finite gradients, same24 source IDs/assets, zero optimizer steps. The two dropout diagnostic draws are forced to exercise the defect; diagnostic objective is feature-square sum. Full regression suite100/100 PASS (64.822s unittest,70.282s process), including exact V1-V3 output/gradient parity on CPU/CUDA, all V4 dropout cases, Tee lifecycle, fingerprint/provenance checks, source guard and Stage2 blocking. Evidence: revision/recovery/v4_fix/. Transformers5.3.0 with actual CLIPImageProcessorFast retained. All25 completed jobs remain immutable; V4/101 retry-1 is planned from epoch0,29 other jobs pending.


## Stage-2 output-isolation recovery (2026-10-01)

No training or real target evaluation. Historical generated B0/101 reports structurally validated and adopted, not recomputed. Independent read-only source snapshot and54 pending reservations created. Artifact-only guarded preflight validated all55 selections with zero target-open events. Final synthetic suite109/109 PASS in14.666s (20.938s process); complete old-vs-isolated Stage-2 synthetic reports are byte-identical. Evidence: revision/recovery/stage2_isolation/final_tests.json and preflight_verification.json.


## Phase-E implementation

Phase-E implementation tested on synthetic fixtures only:121/121 PASS (30.534s). No real report read during implementation. Amendment fe18dfb records prior structural-access disclosure. Implemented sealed-report aggregation with frozen bootstrap/dz/sign-flip functions and the amended paired hierarchical CI. Apply only after this implementation commit. Evidence: phase_e/synthetic_tests.json.


## Phase-E aggregation completed

Applied committed implementation9f196dc after amendmentfe18dfb and121 passing synthetic tests.55 sealed pairs;1521 input hashes rechecked; no raw target access or model execution. Immutable outputs: results/revision/phase_e_v1; aggregate SHA 734a7567c584299edaec620e4bf7cb590a4821b56a223e5d5caf4bfa573cbb34. All eight amended paired intervals include zero: no supported V4 superiority claim. Full results/provenance: phase_e/RESULT_RECORD.md. No report or manuscript edits.
