# Research Charter

Last updated: 2026-07-26 Asia/Saigon.

## Scope

This repository studies multimodal urban POI representation learning for
zero-shot domain adaptation:

- Train/source domain: Google Maps.
- Locked target/test domain: Foody.
- Current legacy baseline: multimodal encoder V1-V4 plus distance-biased
  building group Transformer.
- Planned research direction: RAT-CrossUrbanGNN after Phase 0.5 gates pass.

## Non-negotiable protocol

- Foody is a locked target/test domain and must not be used for epoch selection,
  hyperparameter tuning, or architecture choice.
- Category labels may be used only for explicitly supervised experiments.
- Synthetic urban voids are weak negatives/candidate sites, not proven bad
  business locations.
- Missing modalities require masks; placeholder images must not be treated as
  observed modalities.
- Dataset, checkpoint, result, and unknown files must not be deleted without a
  separate approved cleanup step and verified backup.

## Current canonical data

New runs should use:

- `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
- `dataset/processed/current_final/master_nodes_foody_clean_current.csv`

See `dataset/CSV_SOURCE_OF_TRUTH.md` and
`dataset/processed/current_final/current_final_manifest.json`.

