from __future__ import annotations

import json
import random
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import PRIMARY_4_CLASSES, repo_path, sha256_file, write_csv, write_json
from src.graph.data.phase1c import git_dirty_status, git_revision, load_full_context_graph
from src.graph.evaluation.metrics import detailed_classification_report
from src.graph.models.gatv2 import CustomGATv2
from src.graph.models.graphsage import GraphSAGE
from src.graph.models.mlp_baseline import MLPBaseline


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_source_graphs() -> dict[str, dict[str, np.ndarray]]:
    root = repo_path("results/phase_1c/graphs/full_context_canonical_image_k10_v1")
    return {
        "source_train": load_full_context_graph(root / "source_train_full_context.npz"),
        "source_validation": load_full_context_graph(root / "source_validation_full_context.npz"),
        "source_heldout_test": load_full_context_graph(root / "source_heldout_test_full_context.npz"),
    }


def normalize_graphs(graphs: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    scaler = StandardScaler().fit(graphs["source_train"]["x"])
    normalized = {}
    for name, graph in graphs.items():
        item = dict(graph)
        item["x"] = scaler.transform(graph["x"]).astype(np.float32)
        normalized[name] = item
    return normalized


def tensors(graph: dict[str, np.ndarray], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(graph["x"], dtype=torch.float32, device=device),
        torch.tensor(graph["edge_index"], dtype=torch.long, device=device),
        torch.tensor(graph["edge_attr"], dtype=torch.float32, device=device),
        torch.tensor(graph["y"], dtype=torch.long, device=device),
        torch.tensor(graph["supervision_mask"], dtype=torch.bool, device=device),
        torch.tensor(graph["evaluation_mask"], dtype=torch.bool, device=device),
    )


def model_factory(name: str, in_dim: int, hidden_dim: int, out_dim: int, heads: int = 2) -> torch.nn.Module:
    if name == "mlp":
        return MLPBaseline(in_dim, hidden_dim, out_dim)
    if name == "graphsage":
        return GraphSAGE(in_dim, hidden_dim, out_dim)
    if name == "custom_gatv2":
        return CustomGATv2(in_dim, hidden_dim, out_dim, heads=heads)
    raise ValueError(name)


def class_weights(y: np.ndarray, mask: np.ndarray, mode: str, device: str) -> torch.Tensor | None:
    if mode != "class_weighted":
        return None
    labels = y[mask]
    counts = np.bincount(labels, minlength=len(PRIMARY_4_CLASSES)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def report(model: torch.nn.Module, graph: dict[str, np.ndarray], device: str) -> dict:
    model.eval()
    x, edge_index, edge_attr, y, _, eval_mask = tensors(graph, device)
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
    mask_np = eval_mask.cpu().numpy()
    pred = logits.argmax(dim=1).cpu().numpy()
    return detailed_classification_report(y.cpu().numpy()[mask_np], pred[mask_np], PRIMARY_4_CLASSES)


def train_one(name: str, graphs: dict[str, dict[str, np.ndarray]], params: dict, seed: int, out_dir: Path) -> dict:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_factory(
        name,
        graphs["source_train"]["x"].shape[1],
        int(params["hidden_dim"]),
        len(PRIMARY_4_CLASSES),
        heads=int(params.get("heads", 2)),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(params["lr"]), weight_decay=1e-4)
    train_x, train_edge, train_attr, train_y, train_mask, _ = tensors(graphs["source_train"], device)
    weights = class_weights(graphs["source_train"]["y"], graphs["source_train"]["supervision_mask"].astype(bool), params["loss_weighting"], device)
    best_state = None
    best_score = -1.0
    best_epoch = 0
    stale = 0
    curves = []
    stopped_epoch = int(params["max_epochs"])
    for epoch in range(1, int(params["max_epochs"]) + 1):
        model.train()
        opt.zero_grad()
        logits = model(train_x, train_edge, train_attr)
        loss = F.cross_entropy(logits[train_mask], train_y[train_mask], weight=weights)
        loss.backward()
        opt.step()
        val_report = report(model, graphs["source_validation"], device)
        curves.append({
            "epoch": epoch,
            "train_loss": float(loss.item()),
            "source_validation_macro_f1": float(val_report["macro_f1"]),
            "source_validation_micro_f1": float(val_report["micro_f1"]),
        })
        if val_report["macro_f1"] > best_score:
            best_score = float(val_report["macro_f1"])
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(params["patience"]):
            stopped_epoch = epoch
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    curve_sha = write_csv(out_dir / f"{name}_convergence_curve.csv", pd.DataFrame(curves))
    test_report = report(model, graphs["source_heldout_test"], device)
    return {
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "max_epochs": int(params["max_epochs"]),
        "patience": int(params["patience"]),
        "touched_max_epoch": bool(stopped_epoch >= int(params["max_epochs"])),
        "source_validation_macro_f1": best_score,
        "source_heldout_test_macro_f1_at_best": float(test_report["macro_f1"]),
        "curve_csv": {"path": str((out_dir / f"{name}_convergence_curve.csv").relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": curve_sha},
    }


def main() -> None:
    config_path = repo_path("configs/graph_phase1d_convergence_audit.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(config["development_seed"])
    run_id = "source_only_seed42_max100_patience10"
    out_dir = repo_path(f"results/phase_1d/convergence/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs = normalize_graphs(load_source_graphs())
    results = {}
    for name in ["mlp", "graphsage", "custom_gatv2"]:
        results[name] = train_one(name, graphs, config["models"][name], seed, out_dir)
    payload = {
        "schema_version": "phase1d_source_only_convergence_audit_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "seed": seed,
        "foody_loaded": False,
        "selection_policy": "source_validation_only",
        "config": {"path": "configs/graph_phase1d_convergence_audit.yaml", "sha256": sha256_file(config_path)},
        "git_revision": git_revision(),
        "git_dirty_status": git_dirty_status(),
        "models": results,
        "all_models_early_stopped_before_max_epoch": all(not item["touched_max_epoch"] for item in results.values()),
    }
    write_json(out_dir / "phase1d_convergence_audit_results.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
