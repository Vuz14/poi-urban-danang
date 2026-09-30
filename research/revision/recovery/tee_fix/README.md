# Tee stdout/stderr compatibility recovery

Observed V2/101 failed inside CLIP model initialization when Transformers loading_report called sys.stdout.isatty(). The custom Tee assigned through contextlib.redirect_stdout/redirect_stderr had only write/flush. The preserved run has an AttributeError stack, source_inputs/metadata/provenance/logs, no epoch output, checkpoint, history or selection. Classification: pre_training_logging_compatibility_failure.

Tee now delegates isatty to the primary stream, falling back to False for unavailable/unsupported/closed streams. __getattr__ delegates normal stream capabilities (fileno, encoding, errors, name, writable, etc.) to the same primary stream. write/flush continue writing and flushing every destination; errors from write remain visible. Transformers, the environment and all model/scientific files are unchanged.

V1/105 retry-1 finished successfully before this failure. All15 completed jobs are retained: original14 under base-plan hashes, plus the newly completed V1/105 under its completion seal and additional artifact pins. The failed original V2/101 is never overwritten. A pristine V2/101 retry-1 is reserved, starting epoch0 with config V2, seed101 and split42. No old checkpoint loads.

attempt_extension.json is an explicit operational addition; the existing campaign_status.json is not rewritten. This preserves the base plan hash referenced by completed V1 provenance. The effective coordinator plan replaces only V2/101's attempt path, pins completed/failed artifacts, and includes the extension hash in new provenance and the final selection manifest. No auto-retry of another failure. The original V2 folder is marked failed externally; no files are added to it.

Read-only check:

```powershell
Set-Location 'D:\poi_urban_revision'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py
```

Next explicit Stage1 command after commit (NOT executed by this fix):

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py --execute
```

The coordinator remains Stage1-only; Windows spawn guard, target-path denial and the separately sealed-manifest-gated Stage2 command remain enforced. No training or Stage2 evaluation was executed during this patch.
