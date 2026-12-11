# POI Urban Revision Runbook

## Objective and deadline

Produce a defensible revision of the CSoNet 2026 POI-Urban V1-V4 paper by 5 October 2026. This runbook governs only the legacy paper reproduction and revision experiments. The current graph-network work is out of scope.

## Non-negotiable safeguards

1. Do not modify, delete, extract over, or overwrite either frozen legacy archive or its manifest. Known archive names are `backups/paper_v1_code_frozen_2026-07-25.zip` and `backups/phase_0_5_source_backup_20260725_235335.zip`; the known manifest is `backups/frozen_baseline_archive_manifest_20260726.json`.
2. Do not edit or stage files under `src/graph/`, `graph_pipeline/`, or `configs/graph_*.yaml`. Do not run a checkout or reset in the active graph working tree.
3. Do not push, merge, rebase, clean, reset, or remove files. Stop and report if the active worktree is dirty outside an already documented revision worktree.
4. Google Maps `source_train` is the only training source. Choose a checkpoint exclusively by Google Maps `source_val` loss. Foody is report-only: it must never select a checkpoint, seed, hyperparameter, architecture, topology, or stopping point.
5. Create a fresh, non-overwriting run directory for every run. Preserve command, code revision, config, seed, environment, input-data hashes, log, selected checkpoint, metrics, and a short interpretation.

## Phase A: read-only forensic audit

Run these checks before creating a branch or worktree:

```bash
git status --short --branch
git worktree list --porcelain
git branch --show-current
git rev-parse HEAD
git log -1 --decorate --oneline
rg --files -g 'AGENTS.md' -g 'DECISION_LOG.md' -g 'DATA_CARD.md' -g '*manifest*' -g '*phase_0_5*' -g '*paper_v1*'
```

Then record the following in a read-only audit report:

- exact archive and manifest paths, sizes, and SHA-256 values;
- current worktree, branch, HEAD, and all existing worktrees;
- the commit/config/run directory that produced the legacy V1-V4 table;
- the source of every displayed number, including the V4 source-selected Foody Recall@5 of `0.851064` and the two historical silhouette values (`0.0493` in the submitted paper, `0.057474` in a prior corrected-protocol ledger);
- data snapshot paths/hashes and the number of real POIs, void candidates, categories, images, and text fields after each cleaning step;
- the exact code paths that build groups, assign group labels, calculate nearest neighbours, exclude self/overlap, calculate Recall@5, calculate silhouette, and select a checkpoint.

Do not assume the prose describes the code correctly. Trace every result from configuration through evaluator output.

## Phase B: evaluation and data audit gates

The revision cannot run until the following are answered from the frozen code and data.

1. Is each Foody query a POI, a group, or an anchor-centred group? If a group has four POIs with differing labels, state its label rule exactly.
2. Is group creation deterministic after the run seed? Are query and candidate groups allowed to share the same POI? Is the query itself excluded? If overlap is allowed, create an overlap-excluded evaluator before reporting a revised main result.
3. State the precise formula for Recall@5 and its denominator. Report the number of eligible queries and the number removed by exclusions.
4. Verify that only real POIs enter category training, validation, and retrieval. Urban voids may remain a separately documented candidate/negative pool; they are never a semantic POI class.
5. Produce a data card: provenance and collection dates; applicable source terms/permissions; raw-to-cleaned attrition; duplicate coordinate/duplicate record policy; missing-modality rates; canonical mapping provenance; and immutable data hashes.
6. Expand the mapping appendix from the current eight summary rows to all 126 raw Google Maps categories, with `raw_label`, `canonical_group`, `Foody_label`, `mapping_type` (`strict`, `broad`, `weak`, `fallback`), and the rationale. Confirm that Foody labels are evaluation ground truth only, not an input to model selection or inference.

## Phase C: isolated revision workspace

Only after Phase A/B pass:

1. Create a new worktree from the verified legacy baseline and a new branch named `research/poi-urban-csonet-revision`.
2. Place all revision code, configs, reports, and new runs under an isolated revision namespace. Never write into an existing legacy result directory.
3. Commit a pre-registered experiment registry before any Foody evaluation. The registry fixes seed list, source splits, config names, source-only checkpoint rule, evaluator version, and metrics.
4. Add automated guard tests that fail if Foody files are opened by training, tuning, early-stopping, or checkpoint-selection code.

## Phase D: pre-registered experiment matrix

Use five fixed seeds for all trainable configurations. All hyperparameters other than the named ablation switch remain identical to the verified legacy configuration. Each model selects its own checkpoint only by `source_val` loss, then generates one Foody report.

| ID | Configuration | Reviewer purpose |
|---|---|---|
| B0 | Frozen CLIP-text cosine kNN; no training, group encoder, or contrastive loss | Simple text retrieval reference |
| B1 | Simple frozen CLIP text-image fusion with fixed normalized mean pooling; no distance-aware group encoder and no hard-negative weighting | Simple competitive multimodal reference |
| V1 | Geometry only | Reproduce legacy modality comparison |
| V2 | Geometry plus text | Reproduce the strongest source-selected semantic baseline |
| V3 | Geometry plus image | Reproduce legacy modality comparison |
| V4 | Geometry plus text plus image, gated fusion and modality dropout | Full proposed formulation |
| V4-G0 | V4 with BuildingGroupEncoder replaced by simple mean aggregation over the same deterministic group inputs | Isolate spatial group encoder |
| V4-D0 | V4 with identical attention but zeroed Haversine distance bias | Isolate distance bias |
| V4-H0 | V4 with hard-negative weights fixed at 1 while retaining the same negative candidates | Isolate hard-negative weighting |
| V4-F0 | V4 with gated fusion replaced by fixed normalized mean fusion of the same projected modalities | Isolate gated fusion |
| V4-M0 | V4 with modality-dropout probability set to 0 | Isolate modality dropout |

Before implementing B1, check whether text/image and geometry tensors are compatible with its stated scope. If an interface decision is required, make it once in the pre-registered config, document it, and do not choose it based on Foody results.

## Required outputs per configuration

- source-validation-selected epoch and source validation loss;
- Foody Recall@5: mean and SD across five seed-specific selected models;
- 95% stratified bootstrap confidence interval over eligible Foody queries for each selected model, plus an aggregated summary;
- micro and macro Recall@5; per-category support, Recall@5, and uncertainty;
- results on `strict` mappings separately, then `strict + broad`, then all mappings with weak/fallback identified or excluded;
- silhouette and similarity gap as secondary metrics only;
- a paired seed-level comparison of V4 against V2, without selecting or describing the winner based on any single seed/epoch.

## Decision rules for the revised paper

1. The submitted manuscript's 91.49% V4 Foody value is post-hoc across epochs. Remove it from the abstract, conclusion, and main claim. It may appear only as a clearly labelled diagnostic supplement, never as zero-shot model-selection evidence.
2. Until the new five-seed results provide convincing uncertainty-aware evidence, the main claim is: text is the strongest stable modality under this Google Maps-to-Foody protocol; the paper evaluates, rather than proves superiority of, multimodal fusion.
3. If V4 does not outperform V2 within uncertainty, report that directly. The contribution remains the leakage-safe protocol, transparent taxonomy alignment, and component-level evidence.
4. Do not call the result SOTA and do not claim generalisation beyond Da Nang or the Google Maps-to-Foody pair.
5. Treat the legacy silhouette discrepancy as unresolved until both values can be mapped to distinct reproducible evaluator/config/run evidence. Do not substitute either number silently.

## Codex execution task

Act as a reproducibility engineer. Start with Phase A and return a concise audit report containing only observed evidence and unresolved discrepancies. Do not write to the active worktree, graph paths, legacy archives/manifests, legacy result folders, or Git history. Do not run training. After the audit, propose the exact isolated worktree command and the smallest code changes needed for Phase B evaluation tests and the pre-registered Phase D matrix. Wait for approval before creating the worktree or modifying code.
