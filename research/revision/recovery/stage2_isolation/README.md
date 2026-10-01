# Stage-2 output-isolation recovery

Prepared only; no real target execution, no B0/101 rerun, no training. This supersedes all historical Stage-2 --run-dir commands.

## Adopted B0/101

The original B0/101 directory remains unchanged, including all eight incident additions and their creation/modification timestamps. incident_preservation.json compares their hashes against the prior read-only audit. The old exact-tree guard in revision/recovery.py is unchanged and still correctly rejects that contaminated tree.

The two existing report sets were structurally validated from generated outputs only: 57 records and 57 unique group IDs per set; finite numeric fields; complete eligible-query contributions; consistent counts, ranking order and aggregate contributions; image_failures=[] for both. Strict has 12 contributing queries; strict+broad has 17. These counts are structural audit evidence, not new target evaluation. No target scores were used for any implementation choice.

All eight files were byte-copied into results/revision/phase_d_stage2_recovery_v1/B0_101/adopted-001/. The adopted_historical_completion receipt includes all eight hashes, original selection/checkpoint/metadata/config hashes, original timestamps, recorded target identities (one CSV and 448 assets), and child_exit_status=null. The historical child exit remains unknown; the two structurally complete report pairs are adopted without recomputation. Its nine-file tree is sealed by source_locations.json, and copied files are read-only. B0/101 cannot enter the pending-child execution path.

## Source integrity

A separate source snapshot at results/revision/phase_d_stage2_source_snapshots_v1/B0_101 contains the six sealed Stage-1 files, including source audit/log evidence needed to preserve the complete original seal. Files were copied through exclusive byte streams, not links; every hash matches its Stage-1 seal, link count is one and files are read-only. snapshot_manifest.json records every copied file. The other 54 selected source directories remain unchanged.

source_locations.json and its .sha256 seal link to original selection_manifest SHA c6509ddfc9d0c070c9680150f55d53c7e864dcc45bcba23e114226a880ce5f01. The original manifest, completion seals and selected artifacts are not rewritten. The new manifest contains the exact original selections, source locations, full source file inventories, the complete incident tree, adoption pins and 54 initial output reservations.

The only pinned scientific-file transition is revision/pipeline.py: a required output_dir keyword and two output destinations (reservation and report persistence). Its before/after hashes are explicit in the recovery manifest. Checkpoint loading remains against the source directory. Evaluator, grouping, mappings, preprocessing, model/loss, configs, seeds, bootstrap and source-selection rules are unchanged. The archived original pipeline is pipeline_before.py.txt.

## Execution and failure handling

All new execution output is confined to results/revision/phase_d_stage2_recovery_v1/<job_key>/attempt-NNN/. The runner accepts --source-run-dir and --output-dir plus --recovery-manifest. Legacy Stage-2 --run-dir routing is rejected. Each reserved attempt starts with only reservation.json.

Parent and child preflight validate all 55 selected receipt/checkpoint/metadata/config hashes, all exact source trees, scientific hashes, original/recovery manifest seals, incident evidence, adoption and every output reservation/completion. Any failure stops execution before model construction or target access. Preflight never hashes raw target inputs. Actual target hash checking remains in the unchanged evaluation flow after successful preflight.

The worker guard denies writes/removes/renames/chmod to Stage-1 directories, the snapshot and already-sealed/adopted output directories. Target paths and aliases remain denied until preflight succeeds; target writes and worker subprocesses remain denied. During authorized evaluation, target_access.jsonl separately records attempted_open audit events and successful_open events when Python builtins/io/pathlib/os.open returns a handle. Successful open does not mean complete read or decode. This is process-local engineering protection and Python-level access accounting, not an OS-wide forensic ledger.

started.json records command, operational commit, environment, config/seed and selection hashes. completion.json or failure.json is written explicitly. After streams close, output_seal.json pins the entire attempt tree and is marked read-only. The parent records the observed child return code separately in attempt-NNN.exit.json, bound to the output seal hash. A hard kill that leaves an unsealed attempt blocks the campaign and requires an explicit incident audit; it is never overwritten or treated as complete.

A sealed failure stops the campaign. A separate explicit --reserve-retry JOB_KEY command creates the next exclusive attempt with a link to the prior failure seal and unchanged source manifest. It never launches a target process. No retry was reserved or run in this patch. A valid completed/adopted job is always skipped; an adopted B0/101 retry is rejected. Failed attempts remain byte-for-byte preserved.

Only 55 validated strict/strict+broad pairs can produce campaign_complete.json and its SHA seal. This consists of one adopted historical pair and 54 new pairs, not 55 repeated evaluations.

## Verification

Final synthetic suite: 109/109 PASS in 14.666s (20.938s including process startup), final_tests.json and final_tests_stderr.log. Tests cover full old-vs-new Stage-2 synthetic execution with byte-identical report files, source-write and subprocess denial, attempted/successful access recording, malformed reports, all55 preflight before model construction, adopted-job rejection/skipping, sealed failures, explicit new attempts and output tampering. Existing Windows spawn tests now use temporary synthetic campaign trees, not real completed artifacts.

Real-source artifact-only preflight passed: 55 selected sources, one adopted completion, 54 pending reservations, incident exact-tree equality, independent read-only snapshot, zero target-open events. Evidence: preflight_verification.json. No model was constructed during that preflight. No raw Foody CSV/image/geometry was opened at any point during preparation or tests.

## Commands

Read-only preflight after commit:

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/report_phase_d_stage2.py --recovery-manifest research/revision/recovery/stage2_isolation/source_locations.json
```

Exact remaining-job execution command, NOT executed during this patch:

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/report_phase_d_stage2.py --recovery-manifest research/revision/recovery/stage2_isolation/source_locations.json --execute
```

Future metadata-only retry reservation after an explicitly reviewed sealed failure:

```powershell
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/report_phase_d_stage2.py --reserve-retry JOB_KEY
```

## Handoff hashes

- Original selection manifest: c6509ddfc9d0c070c9680150f55d53c7e864dcc45bcba23e114226a880ce5f01
- Recovery source-location manifest: 27c021093b71de11d32fa31e55f222614fcaba0c7f484448df980987066e1138
- Adopted historical completion receipt: 68febe2307f7d50ed6c783f841c8fb610e1313ca06a966b4eda35900311409e8
- Snapshot manifest: 6dc4fa03ee9e45a6d752905c298adf74169db0dd35a496d2859596343871f1d8
