Codex command — senior repository refactor

Read AGENTS.md and all mandatory research files before making changes. Execute Phase 0.5: controlled repository refactor and preprocessing consolidation as a senior ML/research software engineer.

Do not perform a blind rewrite and do not pause merely to ask for approval. Work in reversible checkpoints, keep all user changes, and stop only the failing checkpoint if behavior parity cannot be demonstrated.

Objective

Reorganize the complete repository into a maintainable, testable research codebase; remove active duplication; consolidate overlapping preprocessing; establish one canonical implementation per behavior; and preserve the ability to reproduce the old-paper baseline exactly from the frozen archive and through compatibility entrypoints.

Known issues to verify, not assume

scripts/legacy/main1.py appears to duplicate training, evaluation, and visualization logic already present elsewhere.

utlis/geo_utils.py has a directory-name typo and appears to overlap spatial/group helpers in src/training/engine.py and evaluation/legacy files.

Preprocessing is scattered across src/precompute/, src/data/download_poi_images.py, cleaning/enrichment agents, and standalone scripts.

The two research_pipeline/train_agent_* scripts appear to duplicate JSONL reading, feature construction, grouped split, and ranking metrics.

Root entrypoints contain orchestration or business logic that should live in modules.

Broad exception handling and hidden current-working-directory assumptions may hide data loss or irreproducibility.

Verify every point from source before changing it.

Mandatory execution sequence

1. Protect and inventory

Inspect git status; do not discard or overwrite user changes.

Verify the checksum of backups/paper_v1_code_frozen_2026-07-25.zip against its manifest.

Create a new timestamped backup of the current working tree and a SHA-256 manifest. Exclude datasets, model weights, caches, virtual environments, existing backups, and generated experiment outputs, but document every exclusion.

Record the Git commit hash. If unavailable, record a deterministic file-hash manifest.

Enumerate every Python file, entrypoint, function, class, config source, import edge, input path, output path, external-service call, and side effect.

Trace these complete flows:

Google Maps/Foody ingestion.

Cleaning and entity resolution.

Image download and image validation.

Building-footprint extraction/cropping.

Road-network preparation.

Urban-void sampling.

Dataset loading and multimodal masks.

Legacy training.

Evaluation/model selection.

Visualization/report generation.

Application inference/reranking.

Write research/ARCHITECTURE_AUDIT.md with:

current module map;

duplicated/near-duplicated logic;

data lineage;

schema inconsistencies;

hard-coded paths/configs;

silent exception paths;

leakage and reproducibility risks;

dead, legacy, experimental, and production-used files;

recommended canonical owner for every duplicated behavior.

2. Establish tests before movement

Create a minimal synthetic fixture dataset that contains Google/Foody-style rows, missing modalities, duplicate coordinates, one invalid record, image placeholders, and tiny road/building examples where practical.

Add tests for imports, schema validation, path independence, deterministic preprocessing, modality masks, duplicate detection, spatial-distance helpers, dataset outputs, and legacy smoke execution.

Capture golden/parity outputs for behavior that will be moved. Use explicit numerical tolerances.

Do not use the locked Foody test set for selecting or validating the refactor.

3. Design and record the target architecture

Create research/REFACTOR_PLAN.md before moving modules.

Include a table with: old path, responsibility, problems, canonical new path, compatibility strategy, tests, migration status, and deletion eligibility.

Use the target boundaries specified in AGENTS.md, unless a better design is justified in the plan.

Preserve thin root or old-path entrypoints where users may already call them.

4. Implement checkpoint A — foundations

Centralize configuration, repository-root discovery, paths, structured logging, seeds, environment capture, and common schemas.

Remove reliance on current working directory.

Introduce typed configuration objects or validated YAML loading without embedding experiment settings across modules.

Create canonical geospatial utilities. Resolve utlis through a compatibility wrapper and deprecation notice; do not instantly break old imports.

Replace silent/bare exception handling in touched code with typed errors, counters, and summaries.

Run and record all tests.

5. Implement checkpoint B — preprocessing consolidation

Create one staged preprocessing package with explicit modules for:

cleaning/normalization;

entity resolution;

image acquisition and validation;

building footprints;

road network;

void/candidate sampling;

schema validation;

manifests and provenance.

Separate deterministic local processing from network/LLM enrichment.

External calls must be explicit, cached, retry-bounded, versioned, and never triggered from dataset loading or training.

Provide one thin orchestration command, preferably:

python -m pipelines.preprocess --config configs/preprocess.yaml

Every stage must write to a new versioned output directory and create a manifest containing input hashes, config hash, code revision, counts before/after, rejected rows by reason, missingness, and output hashes.

Keep compatibility wrappers for old preprocessing scripts until parity tests pass and README migration notes exist.

Run and record all tests.

6. Implement checkpoint C — data and feature boundaries

Make one canonical dataset schema and loader for Google Maps, Foody, candidate/void points, images, geometry, roads, and cross-platform IDs.

Fix defects only with tests and record them separately from pure moves. Preserve a switch or fixture demonstrating original legacy behavior where scientifically necessary.

Implement per-node modality availability masks; placeholders must not count as observations.

Move reusable feature construction out of training scripts.

Run and record all tests.

7. Implement checkpoint D — training, evaluation, and application separation

Keep models free of filesystem and reporting side effects.

Keep training loops separate from model definition, evaluation, visualization, and report generation.

Create one canonical evaluation implementation and enforce train/validation/locked-test roles.

Ensure Foody test is never used for epoch selection, hyperparameter tuning, or architecture choice.

Consolidate duplicated ranking utilities used by research_pipeline/train_agent_*.

Make main.py, app.py, and scripts thin entrypoints that call importable services.

Run and record all tests.

8. Implement checkpoint E — legacy deduplication

Preserve scripts/legacy/main1.py in the immutable backup.

In the working tree, remove active duplicate implementations only after canonical replacements and parity tests exist.

Old paths must temporarily re-export or call canonical implementations with clear deprecation comments.

Never delete a file solely because static search says it is unused; check documentation, CLI usage, imports, and outputs.

Run and record all tests.

9. Documentation and evidence

Create or update:

research/MIGRATION_LOG.md;

research/PROJECT_STATE.md;

research/DECISION_LOG.md for behavioral fixes;

README architecture and exact commands;

preprocessing data-lineage documentation;

a generated repository tree after refactor.

MIGRATION_LOG.md must list each moved/deprecated file, old and new imports, compatibility status, tests, behavior changes, and unresolved risks.

Add a concise REFACTOR_SUMMARY.md containing:

what changed;

what did not change;

files retained only for compatibility;

commands executed;

test results;

parity evidence;

remaining technical debt;

whether Phase 1 GNN work is safe to begin.

Hard constraints

Do not alter or replace the frozen old-paper archive.

Do not delete datasets, checkpoints, results, logs, or unknown user files.

Do not use destructive Git commands.

Do not mix the new GNN implementation into this refactor unless required only to preserve an existing import stub.

Do not change scientific behavior silently.

Do not call a refactor successful when tests do not pass.

Do not keep two active canonical implementations of the same behavior.

Do not overwrite previous audits, backups, experiment runs, or manifests.

Completion response

Return a concise report with:

backup path and checksum;

architecture problems found;

old-to-new module map;

preprocessing pipeline command;

tests and parity results;

defects fixed versus code only moved;

compatibility wrappers retained;

unresolved risks;

exact files I should send to ChatGPT for scientific review;

a clear GO / CONDITIONAL GO / NO-GO decision for starting Graph Phase 1.