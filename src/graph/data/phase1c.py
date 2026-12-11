from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.graph.data.phase1b import PRIMARY_4_CLASSES, load_json, load_npz, rel_path, repo_path, sha256_file, write_json
from src.graph.data.poi_graph_builder import build_knn_edges, component_stats


def git_dirty_status() -> str:
    try:
        out = subprocess.check_output(["git", "status", "--short"], cwd=repo_path("."), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_path("."), text=True).strip()
    except Exception:
        return "unknown"


def split_ids(split_id: str, split_name: str) -> list[str]:
    filename = {
        "source_train": "train_node_ids.txt",
        "source_validation": "validation_node_ids.txt",
        "source_heldout_test": "heldout_source_test_node_ids.txt",
    }[split_name]
    return repo_path(f"results/phase_1b/splits/{split_id}/{filename}").read_text(encoding="utf-8").splitlines()


def subset_by_ids(artifact: dict[str, np.ndarray], ids: list[str] | None) -> dict[str, np.ndarray]:
    if ids is None:
        return artifact
    lookup = {str(node_id): idx for idx, node_id in enumerate(artifact["node_id"].tolist())}
    idx = np.asarray([lookup[node_id] for node_id in ids], dtype=np.int64)
    return {key: values[idx] for key, values in artifact.items() if len(values) == len(artifact["node_id"])}


def co_location_group_sizes(lat: np.ndarray, lon: np.ndarray, decimals: int = 7) -> np.ndarray:
    coords = [f"{round(float(a), decimals):.{decimals}f},{round(float(b), decimals):.{decimals}f}" for a, b in zip(lat, lon)]
    counts = pd.Series(coords).value_counts().to_dict()
    return np.asarray([counts[key] for key in coords], dtype=np.int64)


def build_full_context_graph_arrays(artifact: dict[str, np.ndarray], mask_role: str) -> dict[str, np.ndarray]:
    edge_index, edge_attr_base = build_knn_edges(
        np.column_stack([artifact["lat"].astype(np.float64), artifact["lon"].astype(np.float64)]),
        k=10,
        symmetrize=True,
        self_loops=False,
        distance_cap_m=None,
    )
    labels = np.asarray([str(v) for v in artifact["canonical_label"].tolist()], dtype=object)
    label_to_idx = {label: idx for idx, label in enumerate(PRIMARY_4_CLASSES)}
    primary_mask = np.asarray([label in label_to_idx for label in labels], dtype=bool)
    y = np.asarray([label_to_idx.get(label, -1) for label in labels], dtype=np.int64)
    group_sizes = co_location_group_sizes(artifact["lat"], artifact["lon"])
    if edge_index.shape[1]:
        src = edge_index[0]
        dst = edge_index[1]
        is_zero = np.isclose(edge_attr_base[:, 0], 0.0, atol=1e-6).astype(np.float32)
        edge_group = np.maximum(group_sizes[src], group_sizes[dst]).astype(np.float32)
        edge_attr = np.column_stack([edge_attr_base.astype(np.float32), is_zero, edge_group]).astype(np.float32)
    else:
        edge_attr = np.empty((0, 4), dtype=np.float32)
    supervision_mask = primary_mask.copy() if mask_role == "source_train" else np.zeros_like(primary_mask, dtype=bool)
    evaluation_mask = primary_mask.copy()
    return {
        "x": artifact["embedding"].astype(np.float32),
        "edge_index": edge_index.astype(np.int64),
        "edge_attr": edge_attr,
        "node_ids": np.asarray([str(v) for v in artifact["node_id"].tolist()], dtype=object),
        "canonical_label": labels,
        "y": y,
        "supervision_mask": supervision_mask,
        "evaluation_mask": evaluation_mask,
        "poi_image_available": artifact["poi_image_available"].astype(bool),
        "text_available": artifact["text_available"].astype(bool),
        "geom_image_available": artifact["geom_image_available"].astype(bool),
        "lat": artifact["lat"].astype(np.float32),
        "lon": artifact["lon"].astype(np.float32),
        "co_location_group_size": group_sizes,
    }


def save_full_context_graph(path: str | Path, arrays: dict[str, np.ndarray]) -> str:
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return sha256_file(path)


def load_full_context_graph(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(repo_path(path), allow_pickle=True)
    return {key: data[key] for key in data.files}


def graph_stats(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    edge_attr = arrays["edge_attr"]
    zero_edges = int(np.sum(edge_attr[:, 2] > 0.5)) if len(edge_attr) else 0
    distances = edge_attr[:, 0] if len(edge_attr) else np.asarray([], dtype=np.float32)
    return {
        "node_count": int(len(arrays["node_ids"])),
        "edge_count": int(arrays["edge_index"].shape[1]),
        "supervision_nodes": int(arrays["supervision_mask"].sum()),
        "evaluation_nodes": int(arrays["evaluation_mask"].sum()),
        "unlabeled_context_nodes": int((~arrays["evaluation_mask"]).sum()),
        "zero_distance_edges": zero_edges,
        "zero_distance_edge_rate": float(zero_edges / len(edge_attr)) if len(edge_attr) else 0.0,
        "edge_distance_m_median": float(np.median(distances)) if len(distances) else 0.0,
        "edge_distance_m_p95": float(np.percentile(distances, 95)) if len(distances) else 0.0,
        "edge_distance_m_max": float(np.max(distances)) if len(distances) else 0.0,
        **component_stats(len(arrays["node_ids"]), arrays["edge_index"]),
    }


def write_graph_manifest(path: str | Path, manifest: dict[str, Any]) -> str:
    return write_json(path, manifest)
