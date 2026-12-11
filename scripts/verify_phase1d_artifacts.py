from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.manifest_hashing import load_json, read_sha256_sidecar, sha256_file
from src.graph.data.phase1b import repo_path, write_json


def record(name: str, passed: bool, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"check": name, "status": "PASS" if passed else "FAIL", **(details or {})}


def contains_self_hash(value: Any) -> bool:
    if isinstance(value, dict):
        if any(key in value for key in ("manifest_sha256", "self_sha256", "content_sha256")):
            return True
        return any(contains_self_hash(child) for child in value.values())
    if isinstance(value, list):
        return any(contains_self_hash(child) for child in value)
    return False


def sidecar_ok(path: Path) -> bool:
    sidecar = path.with_name(path.name + ".sha256")
    return sidecar.exists() and read_sha256_sidecar(path) == sha256_file(path)


def main() -> None:
    checks: list[dict[str, Any]] = []
    category_manifest = load_json(repo_path("human_review/category_review_manifest.json"))
    sheet_path = repo_path(category_manifest["review_sheet"]["path"])
    sheet = pd.read_csv(sheet_path, dtype=str).fillna("")
    reviewer_columns = [
        "reviewer_canonical_label",
        "error_type",
        "reviewer_id",
        "reviewed_at",
        "notes",
    ]
    blank_review_cells = int(sheet[reviewer_columns].apply(lambda col: col.astype(str).str.strip().eq("").sum()).sum())
    checks.append(record(
        "category_review_sheet_has_no_auto_filled_reviewer_labels",
        category_manifest.get("auto_generated_reviewer_fields") is False,
    ))
    checks.append(record(
        "human_category_validation_complete",
        category_manifest.get("status") == "completed_human_review" and blank_review_cells == 0,
        {"blank_review_cells": blank_review_cells, "review_status": category_manifest.get("status")},
    ))
    auto_ids = sheet["reviewer_id"].str.lower().isin(["auto", "script", "codex", "model"]) if "reviewer_id" in sheet else pd.Series([], dtype=bool)
    checks.append(record("category_reviewer_ids_not_automated", not bool(auto_ids.any()), {"automated_reviewer_rows": int(auto_ids.sum()) if len(auto_ids) else 0}))

    coord = load_json(repo_path("results/phase_1d/coordinate_provenance_manifest.json"))
    checks.append(record(
        "coordinate_provenance_explains_unique_coordinate_count",
        coord.get("source_train_pois") == 3450 and coord.get("unique_coordinates") == 1597 and coord.get("coordinate_groups_ge_2") == 435,
    ))
    coord_review_manifest = load_json(repo_path("human_review/coordinate_review_manifest.json"))
    coord_review = pd.read_csv(repo_path(coord_review_manifest["review_sheet"]["path"]), dtype=str).fillna("")
    coord_required = ["group_interpretation", "reviewer_id", "reviewed_at", "notes"]
    large_review_missing = int(coord_review[coord_required].apply(lambda col: col.astype(str).str.strip().eq("").sum()).sum())
    checks.append(record(
        "large_coordinate_groups_have_human_duplicate_decision",
        coord_review_manifest.get("status") == "completed_human_review" and large_review_missing == 0 and len(coord_review) == 5,
        {"blank_large_group_review_cells": large_review_missing, "review_status": coord_review_manifest.get("status"), "group_rows": int(len(coord_review))},
    ))

    variants = load_json(repo_path("results/phase_1d/zero_distance_variant_manifest.json"))
    active = variants["active_variants"]
    active_shas = [item["sha256"] for item in active.values()]
    checks.append(record("active_graph_variants_have_unique_sha", len(active_shas) == len(set(active_shas))))
    checks.append(record("no_active_verified_duplicate_without_human_evidence", "verified_duplicate_collapsed_graph" not in active))
    checks.append(record(
        "edge_attribute_ablation_not_claimed_when_models_ignore_edge_attr",
        variants.get("edge_attribute_ablation_active") is False,
    ))

    migration = load_json(repo_path("results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json"))
    sidecar_failures = []
    self_hash_failures = []
    for item in migration["managed_manifests"]:
        path = repo_path(item["path"])
        if not sidecar_ok(path):
            sidecar_failures.append(item["path"])
        if path.suffix == ".json" and contains_self_hash(load_json(path)):
            self_hash_failures.append(item["path"])
    checks.append(record("manifest_sidecar_hashes_match_files", not sidecar_failures, {"failures": sidecar_failures}))
    checks.append(record("managed_manifests_have_no_embedded_self_hash", not self_hash_failures, {"failures": self_hash_failures}))

    graph_manifest = load_json(repo_path("results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json"))
    graph_path = repo_path(graph_manifest["output"]["path"])
    checks.append(record("training_graph_binary_hash_matches_manifest", sha256_file(graph_path) == graph_manifest["output"]["sha256"]))
    config_hash = sha256_file(repo_path("configs/graph_phase1_official.yaml"))
    checks.append(record("official_config_hash_matches_graph_manifest", config_hash == graph_manifest["config"]["sha256"]))
    source_snapshot = load_json(repo_path("results/phase_1d_close/source_snapshot/source_snapshot_manifest.json"))
    checks.append(record("source_snapshot_binary_hash_matches_manifest", sha256_file(repo_path(source_snapshot["snapshot_zip"]["path"])) == source_snapshot["snapshot_zip"]["sha256"]))
    checks.append(record("source_snapshot_is_phase1d_close", source_snapshot.get("schema_version") == "phase1d_close_source_snapshot_v1"))

    official_config = repo_path("configs/graph_phase1_official.yaml").read_text(encoding="utf-8")
    checks.append(record("official_config_excludes_development_seed", "official_model_seeds: [101, 102, 103, 104, 105]" in official_config and "development_seed: 42" in official_config))
    checks.append(record("official_config_uses_convergence_budget", "max_epochs: 100" in official_config and "patience: 10" in official_config))

    convergence = load_json(repo_path("results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json"))
    touched = {name: item["touched_max_epoch"] for name, item in convergence["models"].items()}
    checks.append(record("convergence_audit_source_only_no_foody", convergence.get("foody_loaded") is False))
    checks.append(record("no_model_blocked_by_max_epoch", not any(touched.values()), {"touched_max_epoch": touched}))

    induction = load_json(repo_path("results/phase_1d/induction_variants/induction_variant_manifest.json"))
    checks.append(record(
        "induction_protocols_named_and_source_selected",
        induction.get("primary_protocol_name") == "split_isolated_inductive"
        and induction.get("secondary_source_only_variant") == "train_reference_inductive"
        and induction.get("selection_policy") == "source_validation_only",
    ))
    packet = repo_path("results/phase_1d_close/human_review_packet.zip")
    checks.append(record("human_review_packet_exists", packet.exists()))

    all_passed = all(check["status"] == "PASS" for check in checks)
    payload = {
        "schema_version": "phase1d_artifact_verification_v1",
        "all_passed": all_passed,
        "official_five_seed_gate": "GO" if all_passed else "NO-GO",
        "checks": checks,
    }
    write_json("results/phase_1d/phase1d_artifact_verification.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
