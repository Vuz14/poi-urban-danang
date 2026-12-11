AGENTS.md — POI Urban Da Nang Research Rules

Mandatory first reads

Before editing code, read in order:

research/PROJECT_STATE.md

research/RESEARCH_CHARTER.md

research/DECISION_LOG.md

research/EXPERIMENT_LOG.md

research/DATA_AUDIT_REPORT.md

research/ARCHITECTURE_AUDIT.md if it exists

research/REFACTOR_PLAN.md if it exists

research/MIGRATION_LOG.md if it exists

Non-negotiable rules

The pre-refactor frozen baseline source archive is
backups/phase_0_5_source_backup_20260725_235335.zip.

Its verification manifest is
backups/frozen_baseline_archive_manifest_20260726.json.

Never overwrite, delete, or silently modify that archive or its manifests.

Do not perform ad-hoc style-only refactors of the legacy baseline. A repository-wide refactor is allowed only through the controlled protocol in Senior repository refactor protocol below.

New graph work belongs in src/graph/, graph_pipeline/, and configs/graph_*.yaml until the controlled refactor establishes a documented replacement structure.

If a legacy bug blocks a fair baseline, document it in research/DECISION_LOG.md, fix it in a separate commit, and keep a switch to reproduce the original behavior.

Never use Foody test metrics to select epochs, tune hyperparameters, or choose architecture.

Every experiment must run through scripts/run_experiment.py and must create a unique run directory. Never overwrite a previous run.

Every result must include: command, config snapshot, seed, code revision, environment, stdout/stderr, metrics, and a short interpretation.

Use at least 5 random seeds for final comparisons; report mean, standard deviation, 95% bootstrap confidence intervals, and paired significance/effect-size analysis when comparing methods.

Do not claim “fully novel” or “first ever” unless research/NOVELTY_MATRIX.md has been updated with a reproducible literature search and no direct prior match is found.

Treat categories as labels only when the experiment is explicitly supervised. Do not use category labels to construct supposedly unsupervised groups or graph edges.

Do not label synthetic urban voids as proven bad business locations. They are unlabeled candidate sites or weak negatives only.

Missing modalities require per-node masks. Placeholder images must not be treated as real observations.

Dataset provenance, collection date, source license/terms, cleaning steps, and limitations must be recorded in research/DATA_CARD.md before paper submission.

Never delete user data, experiment outputs, model checkpoints, or unknown files merely because they appear unused.

Never use git reset --hard, git clean -fd, force-push, or destructive mass deletion.

Locked research direction

The method is a Graph Neural Network (GNN) applied to urban POI data. “Urban” is the application domain, not the neural-network type.

Working method name:RAT-CrossUrbanGNN — Reliability-Aware Topology-Consistent Cross-Platform Heterogeneous Graph Neural Network.

Core objects:

Nodes: POI, building, road segment, region, category, platform, candidate site.

Edges: spatial proximity, road access/connectivity, containment, category relation, high-confidence cross-platform same-place relation.

Directed edges are used only where direction has real semantics, especially one-way roads and typed source→target relations.

Core research hypothesis:A reliability-aware heterogeneous GNN with cross-platform topology consistency will generalize from Google Maps to Foody better than the frozen multimodal distance-biased Transformer baseline, especially under missing/noisy modalities.

Development phases

Phase 0: freeze baseline, audit data, repair evaluation leakage without changing original snapshot.

Phase 0.5: controlled repository refactor and preprocessing consolidation, with behavior-parity tests.

Phase 1: POI-only kNN/radius graph using frozen V4 node embeddings; GraphSAGE and GATv2 baselines.

Phase 2: heterogeneous POI–building–road–region graph with HGT/HeteroConv.

Phase 3: reliability-aware message weighting and cross-platform topology-consistency loss.

Phase 4: candidate-site ranking only after reliable evaluation labels or a clearly described weak-supervision protocol exist.

Do not skip phases. A more complex phase is accepted only after it outperforms the preceding phase under the locked evaluation protocol.

Senior repository refactor protocol

A repository-wide cleanup must be behavior-preserving, evidence-backed, and reversible. It is not permission for a blind rewrite.

Required order

Protect the current state

Inspect git status and preserve all user changes.

Create a timestamped source backup and SHA-256 manifest under backups/ without replacing previous backups.

Record the current commit hash or, if Git metadata is unavailable, a file manifest with hashes.

Map before moving

Inventory every Python entrypoint, module, function, class, config source, input artifact, output artifact, and import relationship.

Trace the end-to-end flows for data collection, cleaning, image download, building crop, road preprocessing, void sampling, dataset loading, training, evaluation, visualization, reporting, and application inference.

Detect duplicated functions, near-duplicated pipelines, inconsistent schemas, hidden side effects, hard-coded paths, broad exception handling, typo-based paths, and test/data leakage risks.

Write findings to research/ARCHITECTURE_AUDIT.md before structural edits.

Design one source of truth

Write research/REFACTOR_PLAN.md with the current-to-target module map and migration sequence.

Establish one canonical implementation for each behavior. Old paths may remain only as thin compatibility wrappers during migration.

Keep raw data immutable. Preprocessing stages must read from one stage and write versioned outputs to the next stage.

Add safety tests first

Add import smoke tests, schema tests, deterministic preprocessing tests, and golden/parity tests for legacy behavior using a tiny fixture dataset.

Capture baseline commands and outputs before changing implementation.

Refactor in small checkpoints

Checkpoint A: shared configuration, path handling, logging, seeds, schemas, and common utilities.

Checkpoint B: consolidate all preprocessing and data-quality validation.

Checkpoint C: consolidate dataset loading and feature preparation.

Checkpoint D: separate model, training, evaluation, visualization, report generation, and application service boundaries.

Checkpoint E: reduce legacy duplication and retain compatibility wrappers.

Run tests after every checkpoint; stop the checkpoint and restore the last valid state if parity fails.

Document migration evidence

Append every moved/deprecated module, compatibility wrapper, behavior change, test result, and unresolved risk to research/MIGRATION_LOG.md.

Update README commands and architecture diagrams.

Required target boundaries

Use these boundaries unless research/REFACTOR_PLAN.md documents a stronger alternative:

src/
├── common/             # config, paths, logging, reproducibility
├── data/               # schemas, I/O, validation, datasets
├── preprocessing/      # cleaning, enrichment, images, buildings, roads, void sampling
├── features/           # reusable feature construction
├── models/             # legacy and reusable non-graph models
├── training/           # training loops only
├── evaluation/         # metrics and evaluation protocol only
├── visualization/      # plots only
├── application/        # app/query/reranking services
└── graph/               # new graph research implementation

pipelines/              # thin orchestration entrypoints
scripts/                # thin CLI wrappers, audits, backups, experiment runner
configs/                # versioned YAML/TOML configs, no hidden hard-coded experiment settings
tests/                  # unit, integration, parity, and smoke tests
research/               # architecture, decisions, experiments, audits, migration evidence

Repository-specific consolidation requirements

Treat scripts/legacy/main1.py as a historical monolith. Do not keep duplicated training, evaluation, and plotting logic active in parallel. Preserve it in the frozen backup and replace the working path with documented wrappers or canonical imports.

Consolidate overlapping spatial/group helpers currently spread across utlis/geo_utils.py, src/training/engine.py, evaluators, and legacy scripts. Correct the utlis naming typo through a compatibility package or wrapper before eventual deprecation.

Consolidate preprocessing currently spread across src/precompute/, src/data/download_poi_images.py, and cleaning/enrichment agents into one staged preprocessing package and one orchestrated pipeline.

Separate deterministic preprocessing from network/LLM enrichment. Cache and version all external enrichment outputs; never call external services implicitly from dataset loading or model training.

Consolidate repeated JSONL reading, feature construction, grouped splitting, and ranking metrics in research_pipeline/train_agent_* scripts into shared modules without changing their outputs.

Keep main.py and app.py as thin entrypoints. Business logic must live in importable modules.

Replace bare except: and silent except Exception: continue with typed handling, counters, structured logs, and explicit failure summaries.

Centralize paths and configuration; no module may silently depend on the current working directory.

Add schema validation for Google Maps, Foody, void samples, images, building footprints, roads, and cross-platform matches.

Do not implement the new GNN while Phase 0.5 refactor tests are failing.

Refactor acceptance gates

The refactor is accepted only when:

The frozen old-paper archive is unchanged and its checksum still matches.

All new tests pass.

Legacy smoke/parity outputs are unchanged within documented numerical tolerance, except separately approved bug fixes.

Preprocessing can be run end-to-end from a single documented command and produces a versioned manifest.

There is one canonical implementation per behavior, with old imports routed through temporary wrappers.

No Foody test leakage is introduced.

ARCHITECTURE_AUDIT.md, REFACTOR_PLAN.md, and MIGRATION_LOG.md are complete.

The repository has a concise README showing the exact commands for audit, preprocess, legacy baseline, graph experiments, evaluation, and report generation.

Definition of done for each task

Code runs or tests pass.

No old result is overwritten.

research/EXPERIMENT_LOG.md is appended for experimental work.

research/DECISION_LOG.md is updated when scope/method/evaluation changes.

research/MIGRATION_LOG.md is updated for structural work.

New assumptions and known limitations are explicitly recorded.
