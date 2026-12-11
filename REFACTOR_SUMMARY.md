# Phase 0.5 Refactor Summary

Last updated: 2026-07-26 Asia/Saigon.

## What changed

- Current canonical train/test CSVs now live under
  `dataset/processed/current_final/`.
- `config.py` now uses those current-final CSVs.
- Added schema validation, modality masks, and safer image loading to the
  dataset loader.
- Added canonical shared modules under `src/common/`, `src/preprocessing/`, and
  `src/features/`.
- Kept old imports working through compatibility wrappers.
- Added unit/parity tests.

## What did not change

- No GNN was implemented.
- No dataset/checkpoint/result file was deleted.
- Old paper/report clean CSVs were preserved.
- Full V4 model-training parity has been rerun and the checkpoint-policy gap is
  documented.

## Commands executed

- `python scripts\rebuild_clean_dataset_v2.py --run-id 20260726_clean_v2c`
- Generated `dataset/processed/current_final/*.csv`.
- `python -m unittest discover -s tests`
- In-memory syntax compile of touched core files.
- `$env:PYTHONIOENCODING='utf-8'; venv\Scripts\python.exe scripts\run_v4_current_final_baseline.py`
- `$env:PYTHONIOENCODING='utf-8'; python scripts\close_phase_0_5_audit.py`

## Test results

- Unit tests: PASS.
- Schema/current-final checks: PASS.
- Geometry PNG coverage: PASS, 100% for both domains.
- V4 full retraining run: PASS/completed in
  `results/phase_0_5/v4_current_final_20260726_003617`.
- V4 parity analysis: complete. Best source-selected checkpoint is epoch 6 with
  Foody Recall@5 `0.851064` and Silhouette `0.057474`; report-only epochs 1,
  8, and 9 reached Foody Recall@5 `0.893617` but cannot be used for checkpoint
  selection without Foody leakage.
- Frozen baseline archive verification: PASS.
- Data lineage attrition audit: PASS.
- Graph data readiness audit: PASS.

## Compatibility wrappers retained

- `utlis/geo_utils.py`
- `src/data/download_poi_images.py`
- `src/precompute/pds_sampler.py`

## Remaining technical debt

- Move application inference logic out of `app.py`.
- Make `main.py` a thin entrypoint over pipeline modules.
- Convert legacy visualization/report scripts to canonical boundaries.
- Fix or explicitly model Google POI-image availability; the current loader
  path reports Google local POI images as missing because filenames do not match
  `RestaurantID`.

## Graph Phase 1 decision

GO for starting Graph Phase 1 under the corrected protocol:

- Use only real POIs as Phase 1 graph nodes.
- Do not add urban void rows as POI nodes.
- Use epoch 6 as the official corrected-protocol V4 baseline.
- Keep Foody metrics report-only for graph experiments.

## Graph Phase 1C update

Phase 1C repaired the Phase 1B graph protocol before official five-seed runs:

- full-context POI graph topology is built from all real POIs;
- primary 4-class labels are masks only;
- trainers load serialized graph artifacts and manifests;
- retrieval metrics now separate hit@k from standard recall@k;
- the custom attention baseline is reported as `custom_gatv2`;
- official model seeds are `101, 102, 103, 104, 105`, excluding development
  seed `42`.

Current decision: GO for official five-seed Phase 1 only under
`research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md`.

## Graph Phase 1D integrity repair

Phase 1D changes the current decision to NO-GO for official five-seed Phase 1.

The repair adds real human-review gates, coordinate provenance evidence,
sidecar manifest hashing, induction protocol clarification, and a source-only
convergence audit. Technical checks pass, but human category validation and
large coordinate-group duplicate decisions are incomplete.
