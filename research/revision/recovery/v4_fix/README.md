# V4 Stage-1 implementation-bug recovery (2026-10-01)

Scope: isolated D:/poi_urban_revision only. No training loop, optimizer update, Stage 2, target data access, config/seed/loss/architecture changes, or processor-mode change. Source-only diagnostic backward passes were explicitly authorized.

## Observed evidence

Before patch: 25/55 completed selections verified, 1 interrupted V4/101, 29 pending. All completed receipts, metadata/config/input pins, validation-minimum selections, checkpoint hashes, full artifact trees and existing completion seals were checked. The failed V4 attempt contains only provenance, source_inputs, metadata and stdout/stderr; no checkpoint, history or selection. No completed epoch is recorded. Whether optimizer steps occurred before the failure is not established by these files.

`preserved_artifacts.json` pins all25 completed trees plus the failed V4 attempt; `baseline.json` pins the pre-existing runtime files and base recovery-plan digest. Original V1/105 and V2/101 failed attempts remain covered by previous immutable plans. The base plan and previous Tee extension are not rewritten. The new status is in `campaign_status.json`.

## Exact defect and minimal correction

`revision/encoder.py` indexes features with Boolean views of `available` (notably `parts[0][available[:,0]]`). Autograd saves those views for IndexPutBackward0. Later V4 training dropout assigns `available[:,j]=False`; all columns share storage and a version counter, including the saved geometry mask. The source CUDA diagnostic reproduces `[CUDABoolType [24]]` version1/expected0, with anomaly detection pointing to the geometry IndexPutBackward0.

The only model change is `available = available.clone()` immediately inside the V4 training/dropout branch, after extraction and before mutation. It preserves values, probabilities, random draws and all fusion/loss operations. The saved extraction mask is no longer mutated.

`diagnose_source.py before/after` uses24 actual source-train records from six groups in the failed run's recorded split; local pinned model weights; registered dropout .15. It forces only the two diagnostic dropout scalar draws to0 and1 to exercise text dropout. The diagnostic loss is feature-square sum, not an epoch or training optimization. It constructs no optimizer. Old backward fails; patched backward passes with finite gradients. `before.json`/`after.json` record identical IDs/asset hashes and zero optimizer steps. Powershell-captured stderr logs include NativeCommandError decoration for library warnings; JSON captures the actual backward outcome.

Synthetic regression tests compare the archived pre-fix forward against the new forward with identical states/inputs: exact V1/V2/V3 outputs, every parameter gradient and both input gradients, CPU and CUDA, train/eval modes, including missing modalities. Additional cases cover text/image/both dropout, gated/fixed fusion, and unchanged no-drop/V4-M0 behavior. These are forward/backward fixture tests, not scientific training results.

## Explicit scientific fingerprint transition

`implementation_deviation.json` records the exact encoder before/after SHA-256. Recovery accepts only these literal hashes, rejects any other transition or file drift, and leaves all other55-file baseline pins unchanged (54 unchanged, one explicit replacement). The preregistration commit remains a77dee9ec70615b9e7d5edd6afac35f95ead78d5. New attempt provenance and the final all-source selection manifest must include the deviation digest. Old receipts and checkpoints retain their original code revision and hashes; they are never relabeled as having used patched code.

Affected trigger: V4, V4-G0, V4-D0, V4-H0, V4-F0, all five registered seeds. V4-M0 sets dropout0 and does not execute the mutation; V1/V2/V3 never enter the changed branch; B0/B1 do not use this encoder. Thus none of the25 completed jobs requires rerunning. All remaining30 jobs use the corrected, explicitly recorded code fingerprint, including V4-M0 for consistent campaign provenance.

V4/101 is preserved externally as implementation_bug_before_epoch_1. Next attempt is `results/revision/phase_d_20260930_v1_V4_101_retry-1`, created only at the next authorized launch. It starts epoch0, seed101, split42, registered V4 config/inputs; no failed checkpoint is loaded. Any further nonempty failed attempt blocks automatic retry.

## Independent Tee lifecycle fix

Colorama's `initialise.init` caches the then-current stdout as `orig_stdout`, and its atexit reset uses that cached reference. The old redirect context restored sys.stdout but left the cached Tee pointing at subsequently closed log files. `captured_streams` now restores the original stdout/stderr in a finally block before log closure and detaches secondary log sinks from both Tee objects. Cached library references subsequently forward only to the original streams. Normal write/flush/isatty/delegation behavior during capture is unchanged. Tests exercise actual colorama reset with retained Tee references after log closure on normal and exception paths. No colorama/Transformers/venv edits.

## Processor audit

Actual source model instance: Transformers5.3.0, torch2.6.0+cu124; `transformers.models.clip.processing_clip.CLIPProcessor`, `transformers.models.clip.image_processing_clip_fast.CLIPImageProcessorFast`, `transformers.models.clip.tokenization_clip.CLIPTokenizer`. The existing implicit fast default remains unchanged; no use_fast override is introduced. The exact frozen factory and pinned local cache are unchanged. This runtime observation does not retroactively prove the processor class of prior processes beyond their recorded environment and shared factory/cache.

## Safe commands (training command NOT executed)

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
# Read-only verification:
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py
# Only after authorization to launch:
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py --execute
```

The coordinator checks committed operational code, exact scientific/config/input hashes, preserved attempts and completion seals, skips25 completed jobs, runs V4/101 retry-1 then29 pending jobs, and cannot dispatch Stage2. Target/Foody path and child-command guards remain enforced. A separate Stage2 command remains blocked until all55 source selections and their immutable manifest exist. Training is stopped after this patch commit.

## Verification result

100/100 regression tests PASS in64.822s (70.282s process). Exact command and returncode are in tests.json; full output is in tests_stderr.log. Source-only/Stage2 guard tests pass. Artifact recheck and machine-readable status are in campaign_status.json. No Stage1 campaign launch was performed.
