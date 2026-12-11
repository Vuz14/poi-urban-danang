from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import load_json, load_npz, rel_path, repo_path, sha256_file, write_json
from src.graph.data.phase1c import (
    build_full_context_graph_arrays,
    git_dirty_status,
    git_revision,
    graph_stats,
    save_full_context_graph,
    split_ids,
    subset_by_ids,
)


def main() -> None:
    out_dir = repo_path("results/phase_1c/graphs/full_context_canonical_image_k10_v1")
    out_dir.mkdir(parents=True, exist_ok=False)
    embedding_manifest = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    split_manifest_path = "results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json"
    split_manifest = load_json(split_manifest_path)
    source = load_npz(embedding_manifest["artifacts"]["google_maps"]["artifact_path"])
    foody = load_npz(embedding_manifest["artifacts"]["foody"]["artifact_path"])
    specs = [
        ("source_train_full_context", "google_maps", subset_by_ids(source, split_ids(split_manifest["split_id"], "source_train")), "source_train"),
        ("source_validation_full_context", "google_maps", subset_by_ids(source, split_ids(split_manifest["split_id"], "source_validation")), "source_validation"),
        ("source_heldout_test_full_context", "google_maps", subset_by_ids(source, split_ids(split_manifest["split_id"], "source_heldout_test")), "source_heldout_test"),
        ("foody_report_only_full_context", "foody", foody, "foody_report_only"),
    ]
    manifests = {}
    for graph_id, domain, artifact, mask_role in specs:
        arrays = build_full_context_graph_arrays(artifact, mask_role)
        graph_path = out_dir / f"{graph_id}.npz"
        graph_sha = save_full_context_graph(graph_path, arrays)
        manifest = {
            "schema_version": "phase1c_full_context_graph_manifest_v1",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "graph_id": graph_id,
            "domain": domain,
            "graph_protocol": "full_context_real_pois_with_primary4_masks",
            "node_existence_policy": "all_real_pois_in_split_or_domain",
            "category_filter_controls_node_existence": False,
            "edge_construction_uses_category": False,
            "supervision_mask_policy": "primary4_training_nodes_only" if mask_role == "source_train" else "none",
            "evaluation_mask_policy": "primary4_nodes_only",
            "graph_topology": {"k": 10, "distance_cap_m": None, "symmetrize": True, "self_loops": False},
            "input_csv": embedding_manifest["input_csvs"][domain],
            "embedding": {
                "path": embedding_manifest["artifacts"][domain]["artifact_path"],
                "sha256": embedding_manifest["artifacts"][domain]["artifact_sha256"],
            },
            "split_manifest": {"path": rel_path(split_manifest_path), "sha256": sha256_file(repo_path(split_manifest_path))},
            "category_mapping": embedding_manifest["category_mapping"],
            "code_revision": git_revision(),
            "git_dirty_status": git_dirty_status(),
            "config": {"path": rel_path("configs/graph_phase1_official.yaml"), "sha256": sha256_file(repo_path("configs/graph_phase1_official.yaml"))},
            "node_schema": {
                "node_ids": "string",
                "x": "float32 canonical V4 embedding",
                "canonical_label": "string",
                "y": "int64 primary4 index or -1 for unlabeled context",
                "supervision_mask": "bool",
                "evaluation_mask": "bool",
                "modality_masks": ["poi_image_available", "text_available", "geom_image_available"],
                "co_location_group_size": "int64",
            },
            "edge_schema": {
                "edge_index": "int64 [2, num_edges]",
                "edge_attr[:,0]": "distance_m",
                "edge_attr[:,1]": "bearing_degrees",
                "edge_attr[:,2]": "is_zero_distance",
                "edge_attr[:,3]": "co_location_group_size",
            },
            "stats": graph_stats(arrays),
            "output": {"path": rel_path(graph_path), "sha256": graph_sha},
        }
        manifest["manifest_sha256"] = write_json(out_dir / f"{graph_id}_manifest.json", manifest)
        write_json(out_dir / f"{graph_id}_manifest.json", manifest)
        manifests[graph_id] = manifest
    summary = {
        "schema_version": "phase1c_full_context_graph_build_summary_v1",
        "run_id": "full_context_canonical_image_k10_v1",
        "graphs": manifests,
    }
    write_json(out_dir / "graph_build_manifest.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
