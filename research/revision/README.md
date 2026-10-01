Current Stage-2 handoff: [output-isolation recovery](recovery/stage2_isolation/README.md). Stage1 is complete55/55; one historical target completion is adopted and54 jobs remain pending. No recovery target execution has started. Historical launch instructions below are superseded.

> Superseded operational policies: Phase B.1 now uses record IDs, duplicate-group-isolated splits, label-separated text and decoded assets. See [current B.1 index](phase_b1/README.md). Earlier rejection of duplicate native IDs and mixed text input below is historical.

# Isolated Phase B implementation

Workspace: `D:/poi_urban_revision`; branch `research/poi-urban-csonet-revision`.
Frozen overlay provenance commit: `97c7a1ebdc6c340f86b7d4c9b5551662613a1abb`.
The 17 allowlisted source files were staged with `core.autocrlf=false`; their Git blobs
were checked against the frozen SHA-256 manifest. The original archive and active tree
were never edited. `overlay_provenance.json` is the exact overlay record.

## Scope and gates

Phase B code is implemented; scientific data readiness is BLOCKED. No training, Foody-data
access, Phase D experiment, manuscript edit, graph edit, push or history rewrite occurred.
The 126-row mapping table has 98 broad proposals and 28 unresolved fallback rows; all 126
need human resolution/approval. There are 799 repeated source native IDs across 1,780 rows.
The loader fails on duplicate IDs and never auto-merges records. No run can start until the
machine gate and its human evidence fields pass. A reviewed versioned input is required to
resolve identity duplicates; changing its hash also requires a new protocol registration.

## Modules

- `revision/grouping.py`: platform/entity IDs, hashed group IDs, strict-majority labels,
  Haversine grouping and explicit frozen Euclidean compatibility route.
- `revision/metrics.py`: self/member overlap exclusions, stable cosine ranking, per-query
  audit, Hit@5, pooled micro Recall@5, class-balanced macro Recall@5, mean-query recall,
  per-class support, cosine silhouette with exact retained IDs.
- `revision/guards.py`: process-wide audit guard for Python file opens, directory enumeration
  and child-process launch while Stage 1 runs. Known target names and explicitly registered
  target aliases are denied before open. This is an accidental-access guard, not a hostile-code
  OS sandbox; ctypes/native direct system calls and pre-opened handles are outside its assurance.
- `revision/data.py`, `revision/encoder.py`: explicit readers, canonical lookup, no enrichment,
  immutable source checks, per-node/per-slot masks, padding excluded from image pooling.
- `revision/pipeline.py`: source-only Stage 1, fixed validation RNG/eval mode, minimum source
  validation loss (earliest exact tie), source receipt and checkpoint hashes, one Stage 2 report.
  Target labels never enter the encoder; generated text still needs a leakage review.
- `revision/statistics.py`: fixed 10,000 within-class query bootstrap, per-class intervals,
  nested seed/query aggregate intervals, paired five-seed V4-vs-V2 exact sign-flip test and dz.
- `configs/revision/*.json`: eleven registered configurations; seeds 101?105, source split 42.
  B0/B1 are configuration/interface specifications only; their execution adapters are deferred
  to Phase D. No baseline/model configuration was chosen from target results.

Candidate universe is frozen after group-label/embedding eligibility. Each query then excludes
itself and every overlapping group. A singleton/no-relevant query is excluded from the query
average but remains a candidate if its group is otherwise eligible. Every such decision is
recorded. Ranked lists contain the entire eligible candidate list; metrics take its first five.
Micro Recall pools retrieved/relevant counts; macro Recall averages within-class query means
across supported classes. Mean-query Recall is also reported to remove denominator ambiguity.

Revised global Haversine groups, strict-majority filtering, canonical masks, deterministic
validation and source split ordering intentionally differ from legacy reproduction. They are
registered protocol changes, not claimed numerical parity. The old source files remain intact
at their overlay hashes; the new runner never imports the historical training entrypoint.

## Exact commands

Run from PowerShell (verification is permitted; experiments remain blocked):

```powershell
Set-Location D:\poi_urban_revision
D:\poi_urban\venv\Scripts\python.exe -B scripts\verify_revision_phase_b.py
D:\poi_urban\venv\Scripts\python.exe -B scripts\run_experiment.py data-gate
```

The second command intentionally returns exit code 2 while the data gate is blocked.
The verification harness writes a fresh timestamped directory with command, source/config
hashes, environment, stdout/stderr, result and elapsed time. Tests are synthetic only; denied
Foody-named fixture paths do not exist. No target dataset is used by these tests.

Future commands, **not authorized or run**, after human gate completion, source snapshot
resolution, updated registration and explicit authorization:

```powershell
D:\poi_urban\venv\Scripts\python.exe -B scripts\run_experiment.py stage1 --config V4 --seed 101 --run-id V4_seed101_SOURCE_APPROVED_001 --image-dir D:\poi_urban\dataset\poi_images_ggmap --geometry-dir D:\poi_urban\dataset\building_images_google_maps
# Historical Stage-2 --run-dir command disabled; see the current handoff above.
```

Every Stage 1 run ID must be new. Stage 2 requires a source receipt, unchanged registry/mapping
and selected checkpoint. Its exclusive report marker prevents repeated target reports, including
automatic retry after a failed attempt. Strict, strict+broad and all-mapping strata use the same
fixed geometric groups. Target labels use exact registered alignment; missing alignment stays
UNRESOLVED. No semantic reranking/target-category bonus is used in evaluation.

No full matrix launcher is supplied in Phase B. B0/B1 remain unexecuted specifications.
Five-seed trainable matrix contains 45 source training runs; none has started.

## Runtime and interpretation limits

The initial 27 synthetic tests took 5.568 s inside unittest (interpreter/library startup adds
several seconds); the final verification record reports actual process wall time. Budget roughly
15?30 s for this small suite on the current environment, not a training benchmark. Data-gate
checking is lightweight. Training/Stage 2 runtime cannot be estimated defensibly from these
fixtures: no source benchmark or pretrained-model execution was authorized. Plan using measured
source-only epoch/encoding timing after approval. B0/B1 execution is not yet implemented.

Five pairs permit only 32 sign flips; the minimum nonzero two-sided exact p-value is 2/32.
Bootstrap query intervals condition on the frozen gallery; they are not uncertainty over a new
city or platform. Correlated nearby groups and taxonomy uncertainty remain limitations.

Final verification: **31/31 PASS**, unittest 3.501 s, process 5.920 s. Source-only audit can be regenerated with `python -B scripts/audit_revision_source.py --output research/revision/source_audit_NEW_ID.json`; existing output paths are refused.

Latest verification supersedes the preceding count: **32/32 PASS**, unittest 3.371 s, process 5.564 s. Stage 2 additionally requires the exact pre-registered target path and SHA-256. Missing pretrained model caches fail before implicit download.


## Stage-1 recovery operational patch

Operational recovery supersedes the historical launch instructions above. See recovery/README.md and ../DEVIATION_LOG.md. Use scripts/recover_phase_d_stage1.py --execute only after the patch commit; it never schedules Stage2. This is campaign continuation with an epoch0 technical rerun, not optimizer resumption.
