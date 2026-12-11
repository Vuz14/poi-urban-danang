from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.graph.data.poi_graph_builder import build_knn_edges, component_stats, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def rel_path(path: str | Path) -> str:
    return str(repo_path(path).relative_to(PROJECT_ROOT)).replace("\\", "/")


def write_json(path: str | Path, payload: dict[str, Any]) -> str:
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return sha256_file(path)


def write_lines(path: str | Path, values: list[str]) -> str:
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + "\n", encoding="utf-8")
    return sha256_file(path)


def write_csv(path: str | Path, frame: pd.DataFrame) -> str:
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return sha256_file(path)


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(repo_path(path), allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(repo_path(path).read_text(encoding="utf-8"))


def sha256_json_payload(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def stable_three_way_split(
    node_ids: list[str],
    labels: list[str],
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[str]] = {}
    for node_id, label in zip(node_ids, labels):
        buckets.setdefault(str(label), []).append(str(node_id))
    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for label in sorted(buckets):
        ids = np.asarray(sorted(buckets[label]), dtype=object)
        ids = ids[rng.permutation(len(ids))].tolist()
        if len(ids) < 3:
            train.extend(ids)
            continue
        test_n = min(len(ids) - 2, max(1, int(round(len(ids) * test_fraction))))
        val_n = min(len(ids) - test_n - 1, max(1, int(round(len(ids) * val_fraction))))
        test.extend(ids[:test_n])
        val.extend(ids[test_n : test_n + val_n])
        train.extend(ids[test_n + val_n :])
    for values in (train, val, test):
        values.sort()
    return {"train": train, "validation": val, "heldout_source_test": test}


def index_by_node_id(node_ids: np.ndarray) -> dict[str, int]:
    return {str(node_id): idx for idx, node_id in enumerate(node_ids.tolist())}


def subset_arrays(artifact: dict[str, np.ndarray], node_ids: list[str]) -> dict[str, np.ndarray]:
    lookup = index_by_node_id(artifact["node_id"])
    indices = np.asarray([lookup[node_id] for node_id in node_ids], dtype=np.int64)
    return {key: values[indices] for key, values in artifact.items() if len(values) == len(artifact["node_id"])}


def graph_edge_summary(edge_attr: np.ndarray) -> dict[str, float | int]:
    if edge_attr.size == 0:
        return {"edge_distance_m_min": 0.0, "edge_distance_m_median": 0.0, "edge_distance_m_p90": 0.0, "edge_distance_m_p95": 0.0, "edge_distance_m_p99": 0.0, "edge_distance_m_max": 0.0}
    distances = edge_attr[:, 0].astype(float)
    return {
        "edge_distance_m_min": float(np.min(distances)),
        "edge_distance_m_median": float(np.median(distances)),
        "edge_distance_m_p90": float(np.percentile(distances, 90)),
        "edge_distance_m_p95": float(np.percentile(distances, 95)),
        "edge_distance_m_p99": float(np.percentile(distances, 99)),
        "edge_distance_m_max": float(np.max(distances)),
    }


def build_subset_edges(
    lat: np.ndarray,
    lon: np.ndarray,
    k: int,
    symmetrize: bool,
    self_loops: bool,
    distance_cap_m: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    lat_lon = np.column_stack([lat.astype(np.float64), lon.astype(np.float64)])
    edge_index, edge_attr = build_knn_edges(
        lat_lon,
        k=k,
        symmetrize=symmetrize,
        self_loops=self_loops,
        distance_cap_m=distance_cap_m,
    )
    stats = {
        **component_stats(len(lat_lon), edge_index),
        **graph_edge_summary(edge_attr),
    }
    return edge_index, edge_attr, stats


PRIMARY_4_CLASSES = ["restaurant_general", "quick_food_snack", "cafe_dessert", "bar_pub"]
EXPLORATORY_SHARED_8_CLASSES = [
    "asian_specialty",
    "bakery",
    "bar_pub",
    "cafe_dessert",
    "quick_food_snack",
    "restaurant_general",
    "retail_food",
    "vegetarian",
]
