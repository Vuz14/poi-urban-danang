from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import load_json, load_npz, rel_path, repo_path, sha256_file, write_csv, write_json
from src.graph.data.poi_graph_builder import EARTH_RADIUS_M, build_knn_edges, component_stats


def load_split_ids(split_id: str, name: str) -> list[str]:
    filename = {
        "train": "train_node_ids.txt",
        "validation": "validation_node_ids.txt",
        "heldout_source_test": "heldout_source_test_node_ids.txt",
    }[name]
    return repo_path(f"results/phase_1b/splits/{split_id}/{filename}").read_text(encoding="utf-8").splitlines()


def subset_lat_lon(artifact: dict, node_ids: list[str]) -> np.ndarray:
    lookup = {str(node_id): idx for idx, node_id in enumerate(artifact["node_id"].tolist())}
    idx = np.asarray([lookup[node_id] for node_id in node_ids], dtype=np.int64)
    return np.column_stack([artifact["lat"][idx].astype(np.float64), artifact["lon"][idx].astype(np.float64)])


def rank_distances(lat_lon: np.ndarray, k: int) -> np.ndarray:
    tree = BallTree(np.radians(lat_lon), metric="haversine")
    distances_rad, _ = tree.query(np.radians(lat_lon), k=min(k + 1, len(lat_lon)))
    distances_m = distances_rad[:, 1:] * EARTH_RADIUS_M
    if distances_m.shape[1] < k:
        pad = np.full((len(lat_lon), k - distances_m.shape[1]), np.nan)
        distances_m = np.concatenate([distances_m, pad], axis=1)
    return distances_m


def summarize_edges(lat_lon: np.ndarray, k: int, cap: float | None = None) -> dict:
    edge_index, edge_attr = build_knn_edges(lat_lon, k=k, symmetrize=True, self_loops=False, distance_cap_m=cap)
    distances = edge_attr[:, 0] if len(edge_attr) else np.asarray([], dtype=float)
    return {
        "edge_count": int(edge_index.shape[1]),
        "distance_cap_m": cap,
        "component_count": component_stats(len(lat_lon), edge_index)["components"],
        "largest_component_ratio": component_stats(len(lat_lon), edge_index)["largest_component_ratio"],
        "edge_distance_m_median": float(np.median(distances)) if len(distances) else 0.0,
        "edge_distance_m_p95": float(np.percentile(distances, 95)) if len(distances) else 0.0,
        "edge_distance_m_max": float(np.max(distances)) if len(distances) else 0.0,
    }


def main() -> None:
    split_id = "source_inductive_seed42_v1"
    embedding_manifest = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    source_art = load_npz(embedding_manifest["artifacts"]["google_maps"]["artifact_path"])
    train_lat_lon = subset_lat_lon(source_art, load_split_ids(split_id, "train"))
    val_lat_lon = subset_lat_lon(source_art, load_split_ids(split_id, "validation"))

    rows = []
    thresholds = [250, 500, 1000, 2000, 5000]
    for k in [5, 10, 15]:
        distances = rank_distances(train_lat_lon, k)
        for rank in range(1, k + 1):
            values = distances[:, rank - 1]
            values = values[~np.isnan(values)]
            row = {
                "domain": "google_maps",
                "split": "source_train",
                "k": k,
                "neighbor_rank": rank,
                "median_m": float(np.median(values)),
                "p90_m": float(np.percentile(values, 90)),
                "p95_m": float(np.percentile(values, 95)),
                "p99_m": float(np.percentile(values, 99)),
                "max_m": float(np.max(values)),
            }
            for threshold in thresholds:
                row[f"directed_neighbor_distances_gt_{threshold}m"] = int(np.sum(values > threshold))
            rows.append(row)

    audit_csv_sha = write_csv("research/graph_distance_audit.csv", pd.DataFrame(rows))
    k10_train = rank_distances(train_lat_lon, 10)
    k10_val = rank_distances(val_lat_lon, 10)
    source_validation_cap = float(np.nanpercentile(k10_val, 95))
    summary = {
        "schema_version": "phase1b_distance_audit_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "split_id": split_id,
        "embedding_track": "canonical_image",
        "audit_csv": {"path": "research/graph_distance_audit.csv", "sha256": audit_csv_sha},
        "baseline_predeclared": {"k": 10, "distance_cap_m": None, "policy": "uncapped"},
        "source_derived_capped_variant": {
            "k": 10,
            "distance_cap_m": source_validation_cap,
            "selection_source": "google_source_validation_p95_neighbor_distance",
            "foody_used": False,
        },
        "graph_stats_uncapped": {str(k): summarize_edges(train_lat_lon, k) for k in [5, 10, 15]},
        "graph_stats_capped_k10": summarize_edges(train_lat_lon, 10, cap=source_validation_cap),
    }
    write_json("results/phase_1b/distance_audit_manifest.json", summary)
    md = f"""# Graph Distance Audit

Generated: {summary['created_at']} Asia/Saigon.

Scope: Google source-training nodes only from split `{split_id}`.

Baseline predeclared graph: `k=10`, uncapped.

Source-derived capped variant:

- Cap: `{source_validation_cap:.3f}` meters.
- Source: Google validation P95 kNN neighbor distance.
- Foody used for cap selection: `False`.

The canonical graph builder is the source of truth for component statistics.
The earlier readiness estimate reported Google k=5 as `78/839`, while the
canonical builder gives `79/829` on the full canonical graph because the final
builder symmetrizes directed kNN edges deterministically, removes self-loops,
and computes components from the serialized edge set rather than the earlier
rough readiness estimate.

Manifest: `results/phase_1b/distance_audit_manifest.json`.
CSV: `research/graph_distance_audit.csv`.
"""
    repo_path("research/GRAPH_DISTANCE_AUDIT.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
