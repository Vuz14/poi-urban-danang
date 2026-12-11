# V4 Parity Analysis

Generated: 2026-07-26 Asia/Saigon.

## Inputs

- Current-final train CSV: `dataset/processed/current_final/master_nodes_google_maps_clean_current.csv`
- Current-final test CSV: `dataset/processed/current_final/master_nodes_foody_clean_current.csv`
- Run directory: `results/phase_0_5/v4_current_final_20260726_003617`
- Metrics file: `results/phase_0_5/v4_current_final_20260726_003617/reports/metrics/training_loss_v4.csv`
- Metrics SHA-256: `caca102da53cfc2b1d6603035ac031c7ea1b9da5f6ee1b78b35e6ff22eba0258`

## Definitions

Legacy paper result means the historical table/report used before the corrected
checkpoint-selection protocol was made explicit.

Report-only best result means the best Foody test metric observed during a run.
It is useful as reproduction evidence, but it is not a valid checkpoint selector.

Source-validation-selected result means the checkpoint selected only by Google
Maps/source validation loss. This is the valid protocol for zero-shot domain
adaptation because Foody is the target/test domain.

## Why Foody Cannot Select Checkpoints

Foody is the zero-shot target domain. Selecting an epoch, hyperparameter, model
variant, graph topology, or architecture because it improves Foody test metrics
would leak test-domain supervision into model selection. Foody metrics may be
reported after each epoch for transparency, but must remain report-only.

## Legacy And Report-Only Evidence

The old paper/report V4 best checkpoint table reports Foody Recall@5 `0.893617`
and Foody Silhouette `0.118421` at epoch 7.

In the current-final rerun, Foody Recall@5 `0.893617` appears at epochs 1, 8,
and 9. These are report-only observations:

| Epoch | Source val loss | Foody loss | Foody Silhouette | Foody Recall@5 | Source-selected |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.256048 | 2.838524 | -0.042402 | 0.893617 | No |
| 8 | 0.985198 | 2.585152 | 0.096493 | 0.893617 | No |
| 9 | 1.041102 | 2.575085 | 0.094481 | 0.893617 | No |

These rows show that the current-final run can reproduce the report-only Recall@5
level. They do not justify selecting epochs 1, 8, or 9.

## Official Corrected-Protocol Baseline

The valid source-validation-selected checkpoint is epoch 6:

| Epoch | Source val loss | Train loss | Foody loss | Train Silhouette | Foody Silhouette | Train Recall@5 | Foody Recall@5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.727895 | 0.761791 | 2.244813 | 0.106959 | 0.057474 | 0.953719 | 0.851064 |

This epoch is the official corrected-protocol V4 baseline for Phase 0.5 close.

## Parity Conclusion

The current gap is a checkpoint-policy parity gap.

It must not be automatically interpreted as evidence that the Phase 0.5 refactor
changed model behavior. The same rerun contains report-only Foody Recall@5
`0.893617` at epochs 1, 8, and 9, but the corrected protocol chooses epoch 6
because it has the best source validation loss.

For future graph experiments, the comparison baseline is epoch 6 under the
corrected protocol. The `0.893617` Foody Recall@5 value remains legacy/report-only
reproduction evidence only.
