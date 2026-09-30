# Windows Stage-1 launch fix

Observed command(job,spec) is a Python argv list. On this Windows interpreter, subprocess.Popen audit event delivers executable=None and a serialized str command line, before CreateProcess. The old list/tuple-only predicate rejects the valid Stage1 command. observation.json records the actual arguments; its probe always raised before OS process creation.

Fix: parse the Windows command line with CommandLineToArgvW, then resolve and compare paths semantically (including case and separators). Require the current sys.executable, -B, exactly the isolated scripts/run_experiment.py, and stage1. Check explicit executable when supplied; Windows None uses the validated argv0. Require exactly six recognized flag/value pairs, reject duplicates/unknowns/shell/target tokens, pin source asset directories and recovery-plan path, and match the registered pending config/seed/run. No shell is accepted. Actual allowed subprocess probes are stopped by a final test audit hook; no runner/training child starts.

The planned V1/105 retry-1 directory remains empty. Existing recovery runtime consists of two status snapshots, fourteen completed seals and a lock file: all17 files are fingerprinted and preserved. The failed launch is classified externally as pre_spawn_blocked, not a failed training run. No retry number increments, no directory deletion/overwrite, and no alteration of the14 completed runs. The same empty retry-1 is eligible at the next explicit launch. Any nonempty incomplete attempt still blocks. Future OS/pre-spawn errors append a status record without writing the attempt directory.

Exact command after this operational commit (NOT run during this fix):

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/recover_phase_d_stage1.py --execute
```

Omit --execute for read-only verification. Scientific registration a77dee9 and all source-selection/model/config/seed behavior remain unchanged. No training or target report was run.
