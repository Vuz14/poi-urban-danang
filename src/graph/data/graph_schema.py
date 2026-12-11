from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class POIGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    y: torch.Tensor
    node_ids: list[str]
    labels: list[str]
    domain: str

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def save_graph_npz(graph: POIGraph, path: str | Path) -> None:
    np.savez_compressed(
        path,
        x=graph.x.detach().cpu().numpy(),
        edge_index=graph.edge_index.detach().cpu().numpy(),
        edge_attr=graph.edge_attr.detach().cpu().numpy(),
        y=graph.y.detach().cpu().numpy(),
        node_ids=np.asarray(graph.node_ids, dtype=object),
        labels=np.asarray(graph.labels, dtype=object),
        domain=np.asarray([graph.domain], dtype=object),
    )


def load_graph_npz(path: str | Path) -> POIGraph:
    data = np.load(path, allow_pickle=True)
    return POIGraph(
        x=torch.tensor(data["x"], dtype=torch.float32),
        edge_index=torch.tensor(data["edge_index"], dtype=torch.long),
        edge_attr=torch.tensor(data["edge_attr"], dtype=torch.float32),
        y=torch.tensor(data["y"], dtype=torch.long),
        node_ids=[str(v) for v in data["node_ids"].tolist()],
        labels=[str(v) for v in data["labels"].tolist()],
        domain=str(data["domain"][0]),
    )
