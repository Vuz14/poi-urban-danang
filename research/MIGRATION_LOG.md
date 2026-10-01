# Revision Phase B migration

No legacy modules were moved or edited after the frozen overlay. Added an isolated revision package, runner, synthetic tests, data card, mapping-review table and registry. Legacy Euclidean grouping is available only through the explicit compatibility option. Graph paths were excluded from overlay and staging. New encoder consumes per-node and per-image masks; historical encoder remains byte-identical to the frozen archive.

## Phase B.1

Phase B.1: added revision/text_policy.py, identity.py, assets.py, cohorts.py, audit_b1.py and scripts/audit_revision_phase_b1.py. Revised data.py/pipeline.py wire label-free text, record-based identity, grouped split, null assets/masks and strict-primary eligibility. Added synthetic B.1 tests and a versioned mapping/evidence packet under research/revision/phase_b1. Frozen source overlay and graph paths unchanged. No data rows modified or deleted. Existing Phase B artifacts are retained as historical evidence.


## Phase B.2

Added revision/audit_b2.py and metadata audit/read-only split checker scripts with synthetic regression tests. Production training/data/model code unchanged. All input rows/coordinates and B.1 split preserved. v1 audit retained but superseded by v2 Foody numeric-serialization candidate matching. No graph/legacy/archive/manuscript edits.


## Phase B.3

B.3 adds conditional protocol checker, frozen CLIP baseline implementation, text review-span exclusions, matrix orchestrator and fixed aggregate analyzer. Legacy/graph files unchanged. Training checkpoints omit frozen CLIP copies only and verify pinned weights. Earlier B.1/B.2 blocked gate decisions remain historical artifacts.


## Stage-1 recovery operational patch

Added revision/recovery.py and source-only/explicit-target wrappers. Runner supports pristine recovery reservations and a mandatory complete-selection manifest for Stage2; old combined launcher disabled. No pipeline/model/loss/config edits. Original source artifacts and receipts remain unchanged.


## Stage-2 output-isolation recovery (2026-10-01)

Added revision/stage2_recovery.py for operational adoption, exact preflight, isolated outputs, receipts/seals and explicit retry reservations. Runner Stage2 now requires separate source/output arguments; legacy --run-dir route disabled. Pipeline changes only output_dir signature and two write destinations. Windows launch tests use synthetic trees. No evaluator, grouping, preprocessing or model changes.


## Phase-E implementation

Added revision/phase_e.py, scripts/aggregate_phase_e.py and synthetic Phase-E tests. Original statistics/evaluator/pipeline/Stage2 code unchanged. New exclusive aggregate outputs, exact reconciliation and input/output SHA manifests; no training/data/model path.
