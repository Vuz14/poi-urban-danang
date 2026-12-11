# Refactor Plan

Last updated: 2026-07-26 Asia/Saigon.

## Goal

Complete Phase 0.5 without changing scientific behavior silently: one canonical
implementation per behavior, compatibility wrappers for old paths, and parity
evidence before Graph Phase 1.

## Current-to-target map

| Old path | Responsibility | Problem | Canonical path | Compatibility strategy | Tests | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `utlis/geo_utils.py` | Spatial/group helpers | Typo package, duplicated helpers | `src/common/geo.py` | Re-export wrapper | `test_legacy_geo_wrapper_matches_canonical` | Done |
| `src/data/dataset.py` | POI loader | Silent image failures, no schema validation, no modality masks | `src/data/dataset.py` plus `src/data/schemas.py` | Preserve item/collate keys | Dataset fixture test | Done |
| `src/data/download_poi_images.py` | Image download | Network side effects and silent failures | `src/preprocessing/images.py` | CLI wrapper | Import/syntax only | Partial |
| `src/precompute/pds_sampler.py` | Void sampling/master creation | Duplicated PDS and hard-coded outputs | `src/preprocessing/void_sampling.py` plus rebuild script | Compatibility CLI | Preprocess fixture test | Partial |
| `dataset/processed/*.csv` | Data artifacts | Too many competing CSVs | `dataset/processed/current_final/*.csv` | Keep legacy files documented | Data audit checks | Done |
| `research_pipeline/train_agent_*` | Agent baselines | Duplicated feature/ranking utilities | `src/features/agent_representation.py` | Import shared functions | Split/metrics test | Done |
| `main.py` | Training/report orchestration | Root entrypoint has orchestration | future `pipelines/train_baseline.py` | Keep root CLI | Pending | Pending |
| `app.py` | Streamlit demo/retrieval | UI contains inference logic and stale demo CSV | future `src/application/` | Keep Streamlit thin | Pending | Pending |
| `scripts/legacy/main1.py` | Historical monolith | Duplicates active code | Frozen archive plus wrapper | Do not delete yet | Pending | Pending |

## Migration sequence

1. Checkpoint A: shared paths, seeds, schema, geospatial utilities. Status: partial complete.
2. Checkpoint B: deterministic preprocessing and current-final rebuild. Status: partial complete.
3. Checkpoint C: dataset loading, modality masks, feature construction. Status: partial complete.
4. Checkpoint D: split application/training/evaluation/report boundaries. Status: pending.
5. Checkpoint E: legacy deduplication and wrappers. Status: pending.

## Acceptance gates before Graph Phase 1

- Frozen baseline archive verified:
  `backups/phase_0_5_source_backup_20260725_235335.zip`.
- V4 baseline on `current_final` has been rerun in
  `results/phase_0_5/v4_current_final_20260726_003617`.
- Selected-checkpoint parity gap is documented in
  `research/V4_PARITY_ANALYSIS.md`; epoch 6 is accepted as official
  corrected-protocol V4 baseline.
- Data attrition is documented in `research/DATA_LINEAGE_AUDIT.md`.
- Graph readiness is documented in `research/GRAPH_DATA_READINESS.md`.
- Update README with exact commands.
- Keep all tests passing.
- Do not delete legacy data until cleanup approval.
