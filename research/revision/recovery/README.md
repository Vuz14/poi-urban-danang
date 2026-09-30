# Stage-1-only recovery

Run from D:/poi_urban_revision after committing the operational patch. The preregistration remains a77dee9; model/loss/training functions/configs are unchanged. The original combined launcher is disabled.

Read-only status and hash verification (default; no training):

```powershell
Set-Location 'D:\poi_urban_revision'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py
```

Start or re-enter the Stage-1 coordinator after restart:

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py --execute
```

This resumes campaign scheduling, not optimizer state. It checks pristine committed operational code, ancestry of a77dee9, scientific/config/input fingerprints, every preserved artifact and completed receipt, selected checkpoint SHA256, complete source-validation history and minimum-loss/earliest-tie selection. Recorded source asset hashes are checked. Fourteen original completed jobs are skipped; V1/105 retry-1 begins at epoch0, then40 pending jobs execute in registered order. Existing nonempty attempts without a valid selection cause a safe stop. No automatic retry2.

Status: committed campaign_status.json plus append-only results/revision/phase_d_20260930_v1_recovery/status_*.json. Existing original campaign logs are not changed. The source-only Python audit guard rejects Foody/registered target paths and child processes other than the fixed Stage1 runner. This is protection against accidental access, not an adversarial OS sandbox. Each child retains the existing source_only guard during training.

Separate future Stage2 command (not executed by recovery; not executed during this patch):

```powershell
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/report_phase_d_stage2.py --selection-manifest 'D:\poi_urban_revision\results\revision\phase_d_20260930_v1_recovery\selection_manifest.json' --execute
```

The manifest does not exist until all55 source selections pass. It is exclusively created and hash-sealed; later invocations compare rather than overwrite. Every Stage2 CLI call verifies the full manifest before target access and requires its run to be selected. Existing target-attempt markers prohibit automatic repeated reports. The original selection receipts stay unchanged across operational code revisions; compatibility is established with scientific fingerprints, not by editing their recorded commit.

See research/DEVIATION_LOG.md for the interruption and rerun disclosure. No training launched by the patch.

Windows launch fix: see windows_launch_fix/README.md. The recorded empty retry-1 is pre_spawn_blocked and keeps its identity. The command above is unchanged; launch validation now handles Windows serialized audit arguments.

Tee compatibility update: see tee_fix/README.md and tee_fix/attempt_extension.json. V1/105 retry-1 is complete; V2/101 initialization failed before training and is preserved. The effective plan schedules V2/101 retry-1 from epoch0 without rewriting the base campaign manifest.
