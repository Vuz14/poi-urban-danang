from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.graph_schema import POIGraph, save_graph_npz
from src.graph.data.phase1b import build_subset_edges, load_json, load_npz, rel_path, repo_path, sha256_file, write_json


def split_ids(split_id: str, split_name: str) -> list[str]:
    filename = {
        "source_train": "train_node_ids.txt",
        "source_validation": "validation_node_ids.txt",
        "source_heldout_test": "heldout_source_test_node_ids.txt",
    }[split_name]
    return repo_path(f"results/phase_1b/splits/{split_id}/{filename}").read_text(encoding="utf-8").splitlines()


def subset_artifact(artifact: dict, ids: list[str] | None) -> dict:
    if ids is None:
        return artifact
    lookup = {str(node_id): idx for idx, node_id in enumerate(artifact["node_id"].tolist())}
    idx = np.asarray([lookup[node_id] for node_id in ids], dtype=np.int64)
    return {key: values[idx] for key, values in artifact.items() if len(values) == len(artifact["node_id"])}


def graph_from_subset(domain: str, artifact: dict, k: int, cap: float | None) -> tuple[POIGraph, dict]:
    edge_index, edge_attr, stats = build_subset_edges(
        artifact["lat"],
        artifact["lon"],
        k=k,
        symmetrize=True,
        self_loops=False,
        distance_cap_m=cap,
    )
    labels = [str(v) for v in artifact["canonical_label"].tolist()]
    label_to_idx = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    graph = POIGraph(
        x=__import__("torch").tensor(artifact["embedding"], dtype=__import__("torch").float32),
        edge_index=__import__("torch").tensor(edge_index, dtype=__import__("torch").long),
        edge_attr=__import__("torch").tensor(edge_attr, dtype=__import__("torch").float32),
        y=__import__("torch").tensor([label_to_idx[label] for label in labels], dtype=__import__("torch").long),
        node_ids=[str(v) for v in artifact["node_id"].tolist()],
        labels=labels,
        domain=domain,
    )
    return graph, stats


def main() -> None:
    split_id = "source_inductive_seed42_v1"
    track = "canonical_image"
    embedding_manifest_path = "results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json"
    split_manifest_path = f"results/phase_1b/splits/{split_id}/split_manifest.json"
    embedding_manifest = load_json(embedding_manifest_path)
    split_manifest = load_json(split_manifest_path)
    source_art = load_npz(embedding_manifest["artifacts"]["google_maps"]["artifact_path"])
    target_art = load_npz(embedding_manifest["artifacts"]["foody"]["artifact_path"])
    distance_audit = load_json("results/phase_1b/distance_audit_manifest.json")
    cap = distance_audit["source_derived_capped_variant"]["distance_cap_m"]

    run_id = "canonical_image_inductive_k10_uncapped_v1"
    out_dir = repo_path(f"results/phase_1b/graphs/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=False)
    graph_specs = [
        ("source_train", "google_maps", subset_artifact(source_art, split_ids(split_id, "source_train")), 10, None),
        ("source_validation", "google_maps", subset_artifact(source_art, split_ids(split_id, "source_validation")), 10, None),
        ("source_heldout_test", "google_maps", subset_artifact(source_art, split_ids(split_id, "source_heldout_test")), 10, None),
        ("target_foody_report_only", "foody", target_art, 10, None),
        ("source_train_k5_audit", "google_maps", subset_artifact(source_art, split_ids(split_id, "source_train")), 5, None),
        ("source_train_k15_audit", "google_maps", subset_artifact(source_art, split_ids(split_id, "source_train")), 15, None),
        ("source_train_k10_capped_ablation", "google_maps", subset_artifact(source_art, split_ids(split_id, "source_train")), 10, cap),
    ]
    manifests = {}
    for name, domain, artifact, k, cap_value in graph_specs:
        graph, stats = graph_from_subset(domain, artifact, k, cap_value)
        graph_path = out_dir / f"{name}.npz"
        save_graph_npz(graph, graph_path)
        manifest = {
            "schema_version": "phase1b_graph_manifest_v2",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "graph_id": name,
            "embedding_track": track,
            "domain": domain,
            "source_csv": embedding_manifest["input_csvs"][domain],
            "embedding": {
                "path": embedding_manifest["artifacts"][domain]["artifact_path"],
                "sha256": embedding_manifest["artifacts"][domain]["artifact_sha256"],
            },
            "category_mapping": embedding_manifest["category_mapping"],
            "split_manifest": {"path": rel_path(split_manifest_path), "sha256": sha256_file(repo_path(split_manifest_path))},
            "coordinate_fields": ["lat", "lon"],
            "graph_builder_code_revision": embedding_manifest["code_revision"],
            "node_count": graph.num_nodes,
            "edge_count": graph.num_edges,
            "graph_direction_policy": "directed_edges_after_optional_symmetrization",
            "symmetrization_policy": "symmetrized",
            "self_loop_policy": "no_self_loops",
            "k": k,
            "distance_cap_m": cap_value,
            "edge_distance_summary": {key: value for key, value in stats.items() if key.startswith("edge_distance")},
            "component_statistics": {key: value for key, value in stats.items() if key in {"components", "largest_component_nodes", "largest_component_ratio"}},
            "node_feature_schema": {
                "x": "float32 V4 embedding",
                "node_id": "string",
                "canonical_label": "string",
                "modality_masks": ["poi_image_available", "text_available", "geom_image_available"],
            },
            "edge_attribute_schema": {"edge_attr[:,0]": "distance_m", "edge_attr[:,1]": "bearing_degrees"},
            "output": {"path": rel_path(graph_path), "sha256": sha256_file(graph_path)},
            "config": {"path": rel_path("configs/graph_phase1b.yaml"), "sha256": sha256_file(repo_path("configs/graph_phase1b.yaml"))},
            "induction_protocol": "inductive" if name.startswith("source_") or name.startswith("target_") else "unknown",
            "foody_policy": "report_only" if domain == "foody" else "not_applicable",
            "category_edges_used": False,
        }
        manifest["manifest_sha256"] = write_json(out_dir / f"{name}_manifest.json", manifest)
        write_json(out_dir / f"{name}_manifest.json", manifest)
        manifests[name] = manifest
    summary = {
        "schema_version": "phase1b_graph_build_summary_v1",
        "run_id": run_id,
        "embedding_track": track,
        "split_manifest": {"path": rel_path(split_manifest_path), "sha256": sha256_file(repo_path(split_manifest_path))},
        "graphs": manifests,
    }
    write_json(out_dir / "graph_build_manifest.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
