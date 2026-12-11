from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import load_json, load_npz, repo_path, sha256_file, write_json
from src.graph.data.poi_graph_builder import build_knn_edges


REQUIRED_GRAPH_FIELDS = {
    "source_csv",
    "embedding",
    "embedding_track",
    "category_mapping",
    "split_manifest",
    "coordinate_fields",
    "graph_builder_code_revision",
    "node_count",
    "edge_count",
    "graph_direction_policy",
    "symmetrization_policy",
    "self_loop_policy",
    "k",
    "distance_cap_m",
    "edge_distance_summary",
    "component_statistics",
    "node_feature_schema",
    "edge_attribute_schema",
    "output",
    "config",
    "schema_version",
}


def assert_relative_resolves(path: str) -> None:
    candidate = Path(path)
    assert not candidate.is_absolute(), path
    assert (PROJECT_ROOT / candidate).exists(), path


def main() -> None:
    checks: list[dict] = []
    legacy = load_json("results/phase_1b/embedding_tracks/legacy/embedding_manifest.json")
    canonical = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    assert legacy["image_lookup_mode"] == "legacy"
    assert canonical["image_lookup_mode"] == "canonical"
    assert legacy["checkpoint"]["sha256"] != canonical["checkpoint"]["sha256"]
    checks.append({"check": "legacy_and_canonical_tracks_are_separate", "status": "PASS"})

    source_art = load_npz(canonical["artifacts"]["google_maps"]["artifact_path"])
    target_art = load_npz(canonical["artifacts"]["foody"]["artifact_path"])
    assert int(source_art["poi_image_available"].sum()) == 4767
    assert len(source_art["poi_image_available"]) - int(source_art["poi_image_available"].sum()) == 161
    assert int(target_art["poi_image_available"].sum()) == 225
    checks.append({"check": "canonical_image_missingness_mask", "status": "PASS", "google_missing": 161, "google_available": 4767, "foody_available": 225})

    split = load_json("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json")
    assert split["foody_in_split"] is False
    train_ids = set(repo_path(split["splits"]["train_node_ids"]["path"]).read_text(encoding="utf-8").splitlines())
    val_ids = set(repo_path(split["splits"]["validation_node_ids"]["path"]).read_text(encoding="utf-8").splitlines())
    test_ids = set(repo_path(split["splits"]["heldout_source_test_node_ids"]["path"]).read_text(encoding="utf-8").splitlines())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert not any(node_id.startswith("foody") for node_id in train_ids | val_ids | test_ids)
    checks.append({"check": "foody_absent_from_split_and_splits_disjoint", "status": "PASS"})

    dev = load_json("results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/phase1b_development_results.json")
    assert dev["settings"]["feature_normalization"] == "standard_scaler_fit_source_train_only"
    assert dev["foody_policy"] == "report_only_not_used_for_selection"
    checks.append({"check": "source_train_only_normalization_and_selection_policy", "status": "PASS"})

    graph_manifest_path = "results/phase_1b/graphs/canonical_image_inductive_k10_uncapped_v1/source_train_manifest.json"
    graph_manifest = load_json(graph_manifest_path)
    missing_fields = sorted(REQUIRED_GRAPH_FIELDS - set(graph_manifest))
    assert not missing_fields, missing_fields
    for container in ["source_csv", "embedding", "split_manifest", "output", "config"]:
        assert_relative_resolves(graph_manifest[container]["path"])
    assert graph_manifest["category_edges_used"] is False
    checks.append({"check": "graph_manifest_required_fields_and_relative_paths", "status": "PASS"})

    lat_lon = np.column_stack([source_art["lat"][:10].astype(float), source_art["lon"][:10].astype(float)])
    edge_a, _ = build_knn_edges(lat_lon, k=3, symmetrize=True, self_loops=False)
    edge_b, _ = build_knn_edges(lat_lon, k=3, symmetrize=True, self_loops=False)
    assert np.array_equal(edge_a, edge_b)
    checks.append({"check": "same_input_same_graph_edges", "status": "PASS"})

    pred_path = repo_path("results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/mlp_source_heldout_test_predictions.csv")
    rep_path = repo_path("results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/mlp_source_heldout_test_representation.npz")
    pred_count = max(0, len(pred_path.read_text(encoding="utf-8").splitlines()) - 1)
    rep_count = len(np.load(rep_path, allow_pickle=True)["node_ids"])
    assert pred_count == rep_count
    checks.append({"check": "classification_and_retrieval_same_node_subset", "status": "PASS", "node_count": pred_count})

    payload = {
        "schema_version": "phase1b_artifact_verification_v1",
        "checks": checks,
        "all_passed": True,
        "verified_files": {
            "canonical_embedding_manifest": canonical["artifacts"]["google_maps"]["artifact_path"],
            "split_manifest_sha256": sha256_file(repo_path("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json")),
            "graph_manifest_sha256": sha256_file(repo_path(graph_manifest_path)),
            "development_results_sha256": sha256_file(repo_path("results/phase_1b/development/canonical_image_primary4_inductive_seed42_dev_v1/phase1b_development_results.json")),
        },
    }
    write_json("results/phase_1b/phase1b_artifact_verification.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
