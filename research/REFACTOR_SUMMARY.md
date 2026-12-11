# Refactor Summary

Last updated: 2026-07-26 Asia/Saigon.

## Phase 0.5 close

Phase 0.5 closed with the frozen baseline archive verified, current-final CSVs
accepted, V4 parity documented, data lineage audited, and tests passing.

Frozen archive:

- `backups/phase_0_5_source_backup_20260725_235335.zip`
- SHA-256: `db95166980b8f44f06424eed67ed8b9448cc42ccf1043134b812e9070537d747`

Official corrected-protocol V4 baseline:

- Run: `results/phase_0_5/v4_current_final_20260726_003617`
- Checkpoint: `models_saved/multimodal_best.pth`
- Checkpoint SHA-256:
  `571aa4bb1a1dff40875055ce0cf86226dba3f4db370f6f5efeae0c71fad91085`
- Selected epoch: `6` by source validation loss.
- Foody Recall@5: `0.851064`, report-only.

## Phase 1A additions

Implemented without deleting legacy data or replacing old results:

- Explicit POI image lookup modes in `src/data/image_lookup.py`.
- Dataset propagation of image availability/key/status fields.
- Image-key audit reports.
- Category Mapping V1.
- POI-only kNN graph construction.
- MLP, GraphSAGE, and GATv2 smoke baselines.
- Legacy and canonical-image V4 embedding extraction artifacts.

Key policy decisions:

- `legacy` image lookup remains the default for old-paper parity.
- `canonical` image lookup is opt-in and must be named in run artifacts.
- Foody remains report-only for all model, checkpoint, topology, and
  architecture decisions.
- Category labels are not used to build graph edges.
- Urban void rows are not POI nodes.

Latest tests:

- `python -m unittest discover -s tests`: PASS (`8` tests).

Recommendation:

- GO for official five-seed Phase 1 experiments on the locked legacy embedding
  protocol.
- Keep canonical-image results as separate evidence until a later documented
  decision adopts or rejects that protocol.

## Phase 1B protocol lock

Phase 1B supersedes the Phase 1A recommendation for new scientific graph
experiments:

- `legacy` remains the old-paper reproduction track.
- `canonical_image` is now the primary new scientific track.
- The official Phase 1 primary graph is POI-only, inductive, `k=10`, uncapped.
- The primary evaluation label set is shared 4-class.
- Foody remains report-only.
- Single-seed development is complete, but no superiority claim is allowed
  until the official five-seed experiment is run and analyzed.

## Phase 1C protocol repair

Phase 1C supersedes the Phase 1B official-run gate with a repaired full-context
graph protocol:

- Graph topology uses all real POIs in each split/domain.
- Primary 4-class labels are masks only.
- Out-of-primary POIs remain unlabeled context nodes.
- Training/evaluation load serialized graph artifacts and manifests.
- Retrieval metrics now distinguish hit@k, standard recall@k, full MRR, and
  legacy hit metric values.
- The custom graph attention baseline is reported as `custom_gatv2`.

Key artifacts:

- `configs/graph_phase1_official.yaml`
- `research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md`
- `research/GRAPH_PHASE1C_RESULTS.md`
- `research/GRAPH_PHASE1C_READINESS.md`
- `results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json`
- `results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json`
- `results/phase_1c/phase1c_artifact_verification.json`

Current recommendation:

- GO for official five-seed Phase 1 under the repaired Phase 1C protocol.
- Do not claim graph superiority from the single development seed.

## Phase 1D integrity repair

Phase 1D supersedes Phase 1C readiness with a stricter NO-GO gate:

- Category validation now requires a real human-completed review sheet.
- Coordinate duplicate decisions for large groups require human evidence.
- Manifest hashes use sidecar `.sha256` files instead of embedded self-hashes.
- The heuristic duplicate-collapse output is no longer called verified.
- Source-only convergence audit shows MLP, GraphSAGE, and CustomGATv2 all
  early-stop before `max_epochs=100`.

Current recommendation:

- NO-GO for official five-seed Phase 1 until
  `results/phase_1d/phase1d_artifact_verification.json` reports
  `all_passed=true`.
