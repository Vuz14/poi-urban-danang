from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import load_json, repo_path, sha256_file, write_json


def check(condition: bool, name: str, details: dict | None = None) -> dict:
    if not condition:
        raise AssertionError(name)
    return {"check": name, "status": "PASS", **(details or {})}


def main() -> None:
    checks = []
    graph_manifest_path = "results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json"
    graph_manifest = load_json(graph_manifest_path)
    graph_path = repo_path(graph_manifest["output"]["path"])
    checks.append(check(sha256_file(graph_path) == graph_manifest["output"]["sha256"], "training_graph_hash_matches_manifest"))
    graph = np.load(graph_path, allow_pickle=True)
    checks.append(check(len(graph["node_ids"]) == 3450 and int(graph["supervision_mask"].sum()) == 2426, "full_context_graph_uses_masks_not_node_filtering", {"nodes": 3450, "supervision_nodes": 2426}))
    checks.append(check(graph_manifest["category_filter_controls_node_existence"] is False and graph_manifest["edge_construction_uses_category"] is False, "category_not_used_for_topology_or_node_existence"))

    results_path = "results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json"
    results = load_json(results_path)
    checks.append(check(results["training_graph_sha256"] == graph_manifest["output"]["sha256"], "validation_run_uses_manifested_training_graph"))
    checks.append(check(results["official_seeds_exclude_development_seed"] is True and 42 not in results["official_model_seeds"], "official_seeds_exclude_development_seed"))
    checks.append(check("custom_gatv2" in results["metrics"]["task_a_classification"], "corrected_custom_gatv2_present"))
    retrieval = results["metrics"]["task_b_retrieval"]["frozen_v4"]["source_validation"]
    checks.append(check(retrieval["schema"] == "phase1c_retrieval_metrics_v2" and "mrr_full" in retrieval and "macro_hit_at_5" in retrieval, "retrieval_metrics_schema_v2_present"))

    zero = load_json("results/phase_1c/zero_distance_audit_manifest.json")
    checks.append(check(zero["coordinate_groups_ge_2"] > 0 and zero["zero_distance_edge_rate"] > 0.0, "zero_distance_audit_complete"))
    category = load_json("results/phase_1c/category_mapping_manual_validation_manifest.json")
    checks.append(check(category["mapping_changed"] is False, "category_mapping_validation_complete_no_silent_v1_change"))
    source = load_json("results/phase_1c/source_snapshot/source_snapshot_manifest.json")
    checks.append(check(bool(source["snapshot_zip"]["sha256"]) and bool(source["source_tree_manifest"]["sha256"]), "source_snapshot_locked"))

    payload = {
        "schema_version": "phase1c_artifact_verification_v1",
        "all_passed": True,
        "checks": checks,
        "verified_files": {
            "training_graph_manifest_sha256": sha256_file(repo_path(graph_manifest_path)),
            "training_graph_sha256": graph_manifest["output"]["sha256"],
            "validation_results_sha256": sha256_file(repo_path(results_path)),
            "zero_distance_manifest_sha256": sha256_file(repo_path("results/phase_1c/zero_distance_audit_manifest.json")),
            "category_validation_manifest_sha256": sha256_file(repo_path("results/phase_1c/category_mapping_manual_validation_manifest.json")),
            "source_snapshot_sha256": source["snapshot_zip"]["sha256"],
        },
    }
    write_json("results/phase_1c/phase1c_artifact_verification.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
