from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.graph.data.graph_schema import POIGraph
from src.graph.evaluation.metrics import classification_scores


@dataclass
class TrainResult:
    train_loss: float
    val_loss: float
    train_micro_f1: float
    val_micro_f1: float
    train_macro_f1: float
    val_macro_f1: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_supervised_smoke(
    model: torch.nn.Module,
    graph: POIGraph,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 3,
    lr: float = 1e-3,
    seed: int = 42,
) -> TrainResult:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    x = graph.x.to(device)
    edge_index = graph.edge_index.to(device)
    edge_attr = graph.edge_attr.to(device)
    y = graph.y.to(device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, edge_index, edge_attr)
        loss = F.cross_entropy(logits[train_t], y[train_t])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        train_loss = F.cross_entropy(logits[train_t], y[train_t]).item()
        val_loss = F.cross_entropy(logits[val_t], y[val_t]).item() if len(val_t) else 0.0
        pred = logits.argmax(dim=1).detach().cpu().numpy()
    y_np = graph.y.detach().cpu().numpy()
    train_scores = classification_scores(y_np[train_idx], pred[train_idx])
    val_scores = classification_scores(y_np[val_idx], pred[val_idx]) if len(val_idx) else {"micro_f1": 0.0, "macro_f1": 0.0}
    return TrainResult(
        train_loss=float(train_loss),
        val_loss=float(val_loss),
        train_micro_f1=train_scores["micro_f1"],
        val_micro_f1=val_scores["micro_f1"],
        train_macro_f1=train_scores["macro_f1"],
        val_macro_f1=val_scores["macro_f1"],
    )
