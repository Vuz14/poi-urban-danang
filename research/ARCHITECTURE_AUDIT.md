# Architecture Audit

Last updated: 2026-07-26 Asia/Saigon.

## Current module map

- `config.py`: legacy global experiment configuration. Now points to
  `dataset/processed/current_final`.
- `main.py`: root training/report orchestration entrypoint.
- `src/encoder/`: multimodal and geometry encoders.
- `src/models/`: legacy losses, group encoder, and non-graph models.
- `src/training/engine.py`: training loop, checkpoint selection, and epoch
  evaluation.
- `src/data/dataset.py`: canonical runtime dataset loader for legacy baseline.
- `src/common/`: new shared path, reproducibility, and geospatial utilities.
- `src/preprocessing/`: new staged preprocessing helpers.
- `src/features/`: shared agent representation feature/ranking utilities.
- `src/precompute/`: compatibility-oriented preprocessing entrypoints.
- `research_pipeline/`: report/evaluation/agent-side research scripts.
- `scripts/legacy/main1.py`: historical monolith duplicating training,
  evaluation, and plotting.
- `app.py`: Streamlit demo; not canonical for model training data.

Machine-readable inventory:

- `research/INVENTORY_PHASE_0_5.json` if present from earlier audit runs.
- `research/REPOSITORY_TREE_PHASE_0_5.txt`.

## Duplicated or overlapping logic found

- `scripts/legacy/main1.py` duplicates active training, evaluation, plotting,
  and config logic.
- `utlis/geo_utils.py` duplicated spatial helpers and had a package-name typo.
  It is now a compatibility wrapper around `src/common/geo.py`.
- `src/precompute/pds_sampler.py`, `src/data/download_poi_images.py`, and
  preprocessing scripts overlapped deterministic preprocessing and image/void
  behavior. Canonical helpers now exist under `src/preprocessing/`.
- `research_pipeline/train_agent_representation_reranker.py` and
  `research_pipeline/train_agent_two_tower_representation.py` duplicated JSONL
  reading, grouped splitting, numeric/text feature construction, and ranking
  metrics. Shared utilities now live in `src/features/agent_representation.py`.
- `app.py` contains business logic and hard-coded paths and should become a
  thin UI over `src/application/` in a later checkpoint.

## Data lineage

Current canonical path:

```text
poi_processed_gmap.csv / poi_processed_foody.csv
+ urban_voids_google_maps.csv / urban_voids_foody.csv
-> rebuild_clean_dataset_v2.py
-> clean_v2 run 20260726_clean_v2c
-> geometry-PNG coverage filter
-> dataset/processed/current_final/*.csv
```

## Schema and path risks

- Legacy files mix numeric IDs as `1` and `1.0`; comparisons now normalize IDs
  during rebuild.
- Google Maps `Global_ID` must preserve previous IDs to keep geometry PNGs
  aligned.
- `app.py` points to `poi_processed_gmap.csv` and has a legacy `result/` typo.
- Some scripts still use hard-coded paths such as `dataset/...`, `reports/...`,
  and external Windows paths.

## Silent exception and side-effect risks

- Several visualization/precompute scripts still have broad `except Exception`
  or `except: pass` paths.
- Road/building preprocessing can call OSMnx/network services when caches are
  missing.
- Image download uses network calls and must remain explicit, never triggered
  from dataset loading/training.

## Leakage and reproducibility risks

- Foody must remain report-only in training loops. Current `engine.py` prints
  that checkpoint selection uses source validation only.
- Domain-analysis scripts still read pre-clean master CSVs and should be
  updated or labeled legacy.
- The expected frozen old-paper archive was missing during this audit.

## Recommended canonical owners

| Behavior | Canonical owner | Compatibility status |
| --- | --- | --- |
| Data path constants | `config.py`, `src/common/paths.py` | Active |
| Dataset loading | `src/data/dataset.py` | Active |
| Schema validation | `src/data/schemas.py` | Active |
| Spatial helpers | `src/common/geo.py` | `utlis/geo_utils.py` wrapper |
| Deterministic preprocessing | `src/preprocessing/` and `pipelines/preprocess.py` | Partial |
| Current clean CSV rebuild | `scripts/rebuild_clean_dataset_v2.py` | Active |
| Agent JSONL/ranking utilities | `src/features/agent_representation.py` | Active |
| Legacy training loop | `src/training/engine.py` | Active |
| Visualization | `research_pipeline/visualization.py` | Legacy-active |
| Streamlit inference | future `src/application/` | Pending |

