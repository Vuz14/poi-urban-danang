from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BundleSpec:
    phase: str
    output_dir: str
    bundle_name: str
    required_files: tuple[str, ...]
    required_globs: tuple[str, ...]


PHASE1B_REQUIRED_FILES = (
    "AGENTS.md",
    "configs/category_mapping_v1.yaml",
    "configs/graph_phase1b.yaml",
    "research/PROJECT_STATE.md",
    "research/DECISION_LOG.md",
    "research/EXPERIMENT_LOG.md",
    "research/GRAPH_PHASE1_PROTOCOL.md",
    "research/POI_IMAGE_KEY_AUDIT.md",
    "research/CATEGORY_MAPPING_V1.md",
    "research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md",
    "research/GRAPH_DISTANCE_AUDIT.md",
    "research/graph_distance_audit.csv",
    "research/GRAPH_PHASE1B_LABEL_SETS.md",
    "research/category_mapping_manual_audit_v1.csv",
    "research/GRAPH_PHASE1B_RESULTS.md",
    "research/GRAPH_PHASE1B_READINESS.md",
    "results/phase_1b/embedding_tracks/legacy/embedding_manifest.json",
    "results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json",
    "results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json",
    "results/phase_1b/splits/source_inductive_seed42_v1/train_node_ids.txt",
    "results/phase_1b/splits/source_inductive_seed42_v1/validation_node_ids.txt",
    "results/phase_1b/splits/source_inductive_seed42_v1/heldout_source_test_node_ids.txt",
    "results/phase_1b/label_sets/primary_4class_v1/label_set_manifest.json",
    "results/phase_1b/label_sets/primary_4class_v1/node_membership.csv",
    "results/phase_1b/label_sets/exploratory_shared8_v1/label_set_manifest.json",
    "results/phase_1b/label_sets/exploratory_shared8_v1/node_membership.csv",
    "results/phase_1b/distance_audit_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/graph_build_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_train_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_validation_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_heldout_test_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/target_foody_report_only_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_train_k5_audit_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_train_k15_audit_manifest.json",
    "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_train_k10_capped_ablation_manifest.json",
    "results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/phase1b_development_results.json",
    "results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/linear_probe_coefficients.npz",
    "results/phase_1b/phase1b_artifact_verification.json",
    "graph_pipeline/prepare_phase1b_protocol.py",
    "graph_pipeline/audit_phase1b_distances.py",
    "graph_pipeline/build_phase1b_graphs.py",
    "graph_pipeline/run_phase1b_development.py",
    "scripts/verify_phase1b_artifacts.py",
    "scripts/package_chatgpt_review_bundle.py",
    "src/graph/data/phase1b.py",
    "src/graph/evaluation/metrics.py",
    "src/graph/models/mlp_baseline.py",
    "src/graph/models/graphsage.py",
    "src/graph/models/gatv2.py",
    "tests/test_phase_0_5_refactor.py",
)

PHASE1B_REQUIRED_GLOBS = (
    "results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/*_predictions.csv",
    "results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/*_training_curve.csv",
    "results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/*_representation.npz",
)

PHASE1C_REQUIRED_FILES = (
    "AGENTS.md",
    "configs/category_mapping_v1.yaml",
    "configs/graph_phase1_official.yaml",
    "research/PROJECT_STATE.md",
    "research/DECISION_LOG.md",
    "research/EXPERIMENT_LOG.md",
    "research/MIGRATION_LOG.md",
    "research/REFACTOR_SUMMARY.md",
    "research/GRAPH_PHASE1_PROTOCOL.md",
    "research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md",
    "research/GRAPH_PHASE1B_RESULTS.md",
    "research/GRAPH_PHASE1B_READINESS.md",
    "research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md",
    "research/GRAPH_PHASE1C_RESULTS.md",
    "research/GRAPH_PHASE1C_READINESS.md",
    "research/ZERO_DISTANCE_EDGE_AUDIT.md",
    "research/zero_distance_coordinate_groups.csv",
    "research/CATEGORY_MAPPING_V1.md",
    "research/CATEGORY_MAPPING_MANUAL_VALIDATION.md",
    "research/category_mapping_manual_validation_rows.csv",
    "research/category_mapping_manual_validation_summary.csv",
    "results/phase_1b/review_bundle/phase1b_chatgpt_review_bundle_manifest.json",
    "results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json",
    "results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json",
    "results/phase_1b/label_sets/primary_4class_v1/label_set_manifest.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json",
    "results/phase_1c/source_snapshot/source_snapshot_manifest.json",
    "results/phase_1c/source_snapshot/source_tree_manifest.csv",
    "results/phase_1c/zero_distance_audit_manifest.json",
    "results/phase_1c/category_mapping_manual_validation_manifest.json",
    "results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json",
    "results/phase_1c/phase1c_artifact_verification.json",
    "graph_pipeline/build_phase1c_graphs.py",
    "graph_pipeline/audit_phase1c_zero_distance.py",
    "graph_pipeline/validate_phase1c_category_mapping.py",
    "graph_pipeline/run_phase1c_validation.py",
    "scripts/create_phase1c_source_snapshot.py",
    "scripts/verify_phase1c_artifacts.py",
    "scripts/package_chatgpt_review_bundle.py",
    "src/graph/data/phase1c.py",
    "src/graph/evaluation/metrics.py",
    "src/graph/models/mlp_baseline.py",
    "src/graph/models/graphsage.py",
    "src/graph/models/gatv2.py",
    "tests/test_phase_0_5_refactor.py",
)

PHASE1C_REQUIRED_GLOBS = (
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/*.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/*.npz",
    "results/phase_1c/zero_distance/*.npz",
    "results/phase_1c/validation/canonical_image_full_context_seed42_v2/*_predictions.csv",
    "results/phase_1c/validation/canonical_image_full_context_seed42_v2/*_training_curve.csv",
    "results/phase_1c/validation/canonical_image_full_context_seed42_v2/*_representation.npz",
    "results/phase_1c/validation/canonical_image_full_context_seed42_v2/*_best.pt",
)

PHASE1D_REQUIRED_FILES = (
    "AGENTS.md",
    "configs/category_mapping_v1.yaml",
    "configs/graph_phase1_official.yaml",
    "configs/graph_phase1d_convergence_audit.yaml",
    "research/PROJECT_STATE.md",
    "research/RESEARCH_CHARTER.md",
    "research/DECISION_LOG.md",
    "research/EXPERIMENT_LOG.md",
    "research/MIGRATION_LOG.md",
    "research/REFACTOR_SUMMARY.md",
    "research/GRAPH_PHASE1_OFFICIAL_PROTOCOL.md",
    "research/GRAPH_PHASE1C_RESULTS.md",
    "research/GRAPH_PHASE1C_READINESS.md",
    "research/GRAPH_PHASE1D_RESULTS.md",
    "research/GRAPH_PHASE1D_READINESS.md",
    "research/CATEGORY_MAPPING_HUMAN_VALIDATION.md",
    "research/category_mapping_human_review_sheet_v1.csv",
    "research/COORDINATE_PROVENANCE_AUDIT.md",
    "research/coordinate_provenance_groups.csv",
    "research/coordinate_provenance_group_summary.csv",
    "research/ZERO_DISTANCE_VARIANT_REPAIR.md",
    "research/MANIFEST_HASH_MIGRATION.md",
    "research/GRAPH_INDUCTION_ABLATION.md",
    "results/phase_1d/category_review_sheet_manifest.json",
    "results/phase_1d/category_review_sheet_manifest.json.sha256",
    "results/phase_1d/coordinate_provenance_manifest.json",
    "results/phase_1d/coordinate_provenance_manifest.json.sha256",
    "results/phase_1d/zero_distance_variant_manifest.json",
    "results/phase_1d/zero_distance_variant_manifest.json.sha256",
    "results/phase_1d/induction_variants/induction_variant_manifest.json",
    "results/phase_1d/induction_variants/induction_variant_manifest.json.sha256",
    "results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json",
    "results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json.sha256",
    "results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json",
    "results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json.sha256",
    "results/phase_1d/phase1d_artifact_verification.json",
    "results/phase_1d/phase1d_artifact_verification.json.sha256",
    "graph_pipeline/export_category_mapping_review_sheet.py",
    "graph_pipeline/summarize_completed_category_review.py",
    "graph_pipeline/audit_phase1d_coordinate_provenance.py",
    "graph_pipeline/repair_phase1d_zero_distance_variants.py",
    "graph_pipeline/build_phase1d_induction_variants.py",
    "graph_pipeline/run_phase1d_convergence_audit.py",
    "scripts/write_phase1d_manifest_sidecars.py",
    "scripts/verify_phase1d_artifacts.py",
    "scripts/package_chatgpt_review_bundle.py",
    "src/graph/data/manifest_hashing.py",
    "src/graph/data/phase1c.py",
    "src/graph/evaluation/metrics.py",
    "src/graph/models/graphsage.py",
    "src/graph/models/gatv2.py",
    "src/graph/models/mlp_baseline.py",
    "tests/test_phase_0_5_refactor.py",
)

PHASE1D_REQUIRED_GLOBS = (
    "results/phase_1b/embedding_tracks/*/embedding_manifest.json.sha256",
    "results/phase_1b/splits/source_inductive_seed42_v1/*.sha256",
    "results/phase_1b/label_sets/*/label_set_manifest.json.sha256",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/*.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/*.json.sha256",
    "results/phase_1d/induction_variants/train_reference_inductive/*.json",
    "results/phase_1d/induction_variants/train_reference_inductive/*.json.sha256",
    "results/phase_1d/convergence/source_only_seed42_max100_patience10/*_convergence_curve.csv",
)

SPECS = {
    "phase1b": BundleSpec(
        phase="phase1b",
        output_dir="results/phase_1b/review_bundle",
        bundle_name="phase1b_chatgpt_review_bundle.zip",
        required_files=PHASE1B_REQUIRED_FILES,
        required_globs=PHASE1B_REQUIRED_GLOBS,
    ),
    "phase1c": BundleSpec(
        phase="phase1c",
        output_dir="results/phase_1c/review_bundle",
        bundle_name="phase1c_chatgpt_review_bundle.zip",
        required_files=PHASE1C_REQUIRED_FILES,
        required_globs=PHASE1C_REQUIRED_GLOBS,
    ),
    "phase1d": BundleSpec(
        phase="phase1d",
        output_dir="results/phase_1d/review_bundle",
        bundle_name="phase1d_chatgpt_review_bundle.zip",
        required_files=PHASE1D_REQUIRED_FILES,
        required_globs=PHASE1D_REQUIRED_GLOBS,
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def git_dirty_status() -> str:
    try:
        return subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def collect_required(spec: BundleSpec) -> tuple[list[Path], list[str]]:
    paths: list[Path] = []
    missing: list[str] = []
    for item in spec.required_files:
        path = PROJECT_ROOT / item
        if path.exists() and path.is_file():
            paths.append(path)
        else:
            missing.append(item)
    for pattern in spec.required_globs:
        matches = sorted(PROJECT_ROOT.glob(pattern))
        if matches:
            paths.extend(path for path in matches if path.is_file())
        else:
            missing.append(pattern)
    unique = sorted({path.resolve() for path in paths}, key=lambda path: path.as_posix())
    return unique, missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the official ChatGPT review bundle for a research phase.")
    parser.add_argument("--phase", choices=sorted(SPECS), default="phase1d", help="Research phase to package.")
    parser.add_argument("--allow-missing", action="store_true", help="Create a draft bundle even when required files are missing.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the existing review bundle for the selected phase.")
    args = parser.parse_args()

    spec = SPECS[args.phase]
    files, missing = collect_required(spec)
    if missing and not args.allow_missing:
        raise SystemExit("Missing required files; rerun with --allow-missing only for drafts:\n" + "\n".join(missing))

    bundle_dir = PROJECT_ROOT / spec.output_dir
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = bundle_dir / spec.bundle_name
    if bundle_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Bundle already exists: {bundle_path}. Use --overwrite only if deliberately refreshing the same phase bundle."
        )

    entries = [
        {
            "path": rel(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in files
    ]
    manifest = {
        "schema_version": "chatgpt_review_bundle_v2",
        "phase": spec.phase,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "git_dirty_status": git_dirty_status(),
        "bundle_policy": "one_review_bundle_per_research_phase",
        "allow_missing": bool(args.allow_missing),
        "missing_required": missing,
        "missing_required_count": len(missing),
        "file_count": len(entries) + 1,
        "files": entries,
    }

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
        for path in files:
            archive.write(path, rel(path))

    bundle_sha256 = sha256_file(bundle_path)
    sidecar = {
        **manifest,
        "bundle_path": rel(bundle_path),
        "bundle_sha256": bundle_sha256,
        "bundle_bytes": bundle_path.stat().st_size,
    }
    sidecar_path = bundle_dir / f"{spec.phase}_chatgpt_review_bundle_manifest.json"
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({
        "bundle_path": rel(bundle_path),
        "bundle_sha256": bundle_sha256,
        "file_count": manifest["file_count"],
        "missing_required": len(missing),
        "sidecar_manifest": rel(sidecar_path),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
