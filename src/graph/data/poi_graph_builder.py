from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree

from src.graph.data.graph_schema import POIGraph, save_graph_npz

EARTH_RADIUS_M = 6_371_000.0


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def real_pois(frame: pd.DataFrame) -> pd.DataFrame:
    if "Source" not in frame.columns:
        return frame.reset_index(drop=True)
    clean = frame[~frame["Source"].astype(str).str.contains("void", case=False, na=False)].reset_index(drop=True)
    assert not clean["Source"].astype(str).str.contains("void", case=False, na=False).any()
    return clean


def bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def build_knn_edges(
    lat_lon: np.ndarray,
    k: int,
    symmetrize: bool = True,
    self_loops: bool = False,
    distance_cap_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(lat_lon) == 0:
        return np.empty((2, 0), dtype=np.int64), np.empty((0, 2), dtype=np.float32)
    query_k = min(k + 1, len(lat_lon))
    tree = BallTree(np.radians(lat_lon), metric="haversine")
    distances_rad, indices = tree.query(np.radians(lat_lon), k=query_k)
    edges: dict[tuple[int, int], tuple[float, float]] = {}
    for src in range(len(lat_lon)):
        for dist_rad, dst in zip(distances_rad[src], indices[src]):
            dst = int(dst)
            if src == dst and not self_loops:
                continue
            distance_m = float(dist_rad * EARTH_RADIUS_M)
            if distance_cap_m is not None and distance_m > distance_cap_m:
                continue
            bearing = bearing_degrees(lat_lon[src, 0], lat_lon[src, 1], lat_lon[dst, 0], lat_lon[dst, 1])
            edges[(src, dst)] = (distance_m, bearing)
            if symmetrize and (self_loops or src != dst):
                reverse_bearing = bearing_degrees(lat_lon[dst, 0], lat_lon[dst, 1], lat_lon[src, 0], lat_lon[src, 1])
                edges[(dst, src)] = (distance_m, reverse_bearing)
    ordered = sorted(edges)
    edge_index = np.asarray(ordered, dtype=np.int64).T if ordered else np.empty((2, 0), dtype=np.int64)
    edge_attr = np.asarray([edges[key] for key in ordered], dtype=np.float32) if ordered else np.empty((0, 2), dtype=np.float32)
    return edge_index, edge_attr


def component_stats(num_nodes: int, edge_index: np.ndarray) -> dict[str, int | float]:
    adjacency = [[] for _ in range(num_nodes)]
    for src, dst in edge_index.T.tolist():
        adjacency[int(src)].append(int(dst))
        adjacency[int(dst)].append(int(src))
    seen = [False] * num_nodes
    sizes: list[int] = []
    for node in range(num_nodes):
        if seen[node]:
            continue
        queue: deque[int] = deque([node])
        seen[node] = True
        size = 0
        while queue:
            cur = queue.popleft()
            size += 1
            for nxt in adjacency[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    queue.append(nxt)
        sizes.append(size)
    largest = max(sizes) if sizes else 0
    return {
        "components": len(sizes),
        "largest_component_nodes": largest,
        "largest_component_ratio": float(largest / num_nodes) if num_nodes else 0.0,
    }


def load_embedding_npz(path: str | Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def build_graph_from_embedding_artifact(
    embedding_path: str | Path,
    domain: str,
    k: int,
    symmetrize: bool = True,
    self_loops: bool = False,
    distance_cap_m: float | None = None,
) -> tuple[POIGraph, dict[str, Any]]:
    embedding_path = Path(embedding_path)
    artifact = load_embedding_npz(embedding_path)
    lat_lon = np.column_stack([artifact["lat"].astype(np.float64), artifact["lon"].astype(np.float64)])
    edge_index, edge_attr = build_knn_edges(lat_lon, k, symmetrize=symmetrize, self_loops=self_loops, distance_cap_m=distance_cap_m)
    labels = [str(v) for v in artifact["canonical_label"].tolist()]
    unique_labels = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    graph = POIGraph(
        x=torch.tensor(artifact["embedding"], dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        y=torch.tensor([unique_labels[label] for label in labels], dtype=torch.long),
        node_ids=[str(v) for v in artifact["node_id"].tolist()],
        labels=labels,
        domain=domain,
    )
    assert graph.edge_index.numel() == 0 or int(graph.edge_index.max()) < graph.num_nodes
    if not self_loops and graph.edge_index.numel() > 0:
        assert not torch.any(graph.edge_index[0] == graph.edge_index[1])
    cfg = {
        "embedding_path": str(embedding_path),
        "embedding_sha256": sha256_file(embedding_path),
        "domain": domain,
        "k": k,
        "symmetrize": symmetrize,
        "self_loops": self_loops,
        "distance_cap_m": distance_cap_m,
    }
    manifest = {
        **cfg,
        "config_sha256": config_hash(cfg),
        "node_count": graph.num_nodes,
        "edge_count": graph.num_edges,
        **component_stats(graph.num_nodes, edge_index),
    }
    return graph, manifest


def save_graph_with_manifest(graph: POIGraph, graph_path: str | Path, manifest: dict[str, Any], manifest_path: str | Path) -> None:
    graph_path = Path(graph_path)
    manifest_path = Path(manifest_path)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    save_graph_npz(graph, graph_path)
    manifest["graph_path"] = str(graph_path)
    manifest["graph_sha256"] = sha256_file(graph_path)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
