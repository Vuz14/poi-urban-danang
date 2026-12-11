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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import PRIMARY_4_CLASSES, load_json, repo_path, sha256_file, write_csv, write_json
from src.graph.data.phase1c import git_dirty_status, git_revision, load_full_context_graph
from src.graph.evaluation.metrics import clustering_scores, detailed_classification_report, retrieval_scores
from src.graph.models.gatv2 import CustomGATv2
from src.graph.models.graphsage import GraphSAGE
from src.graph.models.mlp_baseline import MLPBaseline


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graphs() -> dict[str, dict[str, np.ndarray]]:
    root = repo_path("results/phase_1c/graphs/full_context_canonical_image_k10_v1")
    return {
        "source_train": load_full_context_graph(root / "source_train_full_context.npz"),
        "source_validation": load_full_context_graph(root / "source_validation_full_context.npz"),
        "source_heldout_test": load_full_context_graph(root / "source_heldout_test_full_context.npz"),
        "foody_report_only": load_full_context_graph(root / "foody_report_only_full_context.npz"),
    }


def normalize_graphs(graphs: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    scaler = StandardScaler().fit(graphs["source_train"]["x"])
    out = {}
    for name, graph in graphs.items():
        copied = dict(graph)
        copied["x"] = scaler.transform(graph["x"]).astype(np.float32)
        out[name] = copied
    return out


def tensors(graph: dict[str, np.ndarray], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(graph["x"], dtype=torch.float32, device=device),
        torch.tensor(graph["edge_index"], dtype=torch.long, device=device),
        torch.tensor(graph["edge_attr"], dtype=torch.float32, device=device),
        torch.tensor(graph["y"], dtype=torch.long, device=device),
        torch.tensor(graph["supervision_mask"], dtype=torch.bool, device=device),
        torch.tensor(graph["evaluation_mask"], dtype=torch.bool, device=device),
    )


def model_factory(name: str, in_dim: int, hidden_dim: int, out_dim: int) -> torch.nn.Module:
    if name == "mlp":
        return MLPBaseline(in_dim, hidden_dim, out_dim)
    if name == "graphsage":
        return GraphSAGE(in_dim, hidden_dim, out_dim)
    if name == "custom_gatv2":
        return CustomGATv2(in_dim, hidden_dim, out_dim, heads=2)
    raise ValueError(name)


def class_weights(y: np.ndarray, mask: np.ndarray, mode: str, device: str) -> torch.Tensor | None:
    if mode != "class_weighted":
        return None
    labels = y[mask]
    counts = np.bincount(labels, minlength=len(PRIMARY_4_CLASSES)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def report_for_graph(model, graph: dict[str, np.ndarray], device: str) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    x, edge_index, edge_attr, y, _, eval_mask = tensors(graph, device)
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        rep = model.encode(x, edge_index, edge_attr) if hasattr(model, "encode") else logits
    mask_np = eval_mask.cpu().numpy()
    pred = logits.argmax(dim=1).cpu().numpy()
    report = detailed_classification_report(y.cpu().numpy()[mask_np], pred[mask_np], PRIMARY_4_CLASSES)
    return report, pred, rep.cpu().numpy().astype(np.float32)


def save_predictions(path: Path, graph: dict[str, np.ndarray], pred: np.ndarray) -> str:
    mask = graph["evaluation_mask"].astype(bool)
    frame = pd.DataFrame({
        "node_id": graph["node_ids"][mask],
        "true_label": graph["canonical_label"][mask],
        "pred_label": [PRIMARY_4_CLASSES[int(v)] for v in pred[mask]],
    })
    return write_csv(path, frame)


def retrieval_for_rep(name: str, reps: dict[str, np.ndarray], graphs: dict[str, dict[str, np.ndarray]], out_dir: Path) -> dict:
    payload = {}
    for split, rep in reps.items():
        mask = graphs[split]["evaluation_mask"].astype(bool)
        labels = [str(v) for v in graphs[split]["canonical_label"][mask].tolist()]
        emb = rep[mask]
        payload[split] = {**retrieval_scores(emb, labels), **clustering_scores(emb, labels)}
        np.savez_compressed(out_dir / f"{name}_{split}_representation.npz", embedding=emb, node_ids=graphs[split]["node_ids"][mask], labels=np.asarray(labels, dtype=object))
    return payload


def train_neural(name: str, graphs: dict[str, dict[str, np.ndarray]], params: dict, seed: int, out_dir: Path) -> tuple[torch.nn.Module, dict]:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_factory(name, graphs["source_train"]["x"].shape[1], int(params["hidden_dim"]), len(PRIMARY_4_CLASSES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(params["lr"]), weight_decay=1e-4)
    train_x, train_edge, train_attr, train_y, train_mask, _ = tensors(graphs["source_train"], device)
    weights = class_weights(graphs["source_train"]["y"], graphs["source_train"]["supervision_mask"].astype(bool), params["loss_weighting"], device)
    best_state = None
    best_score = -1.0
    best_epoch = 0
    stale = 0
    curves = []
    for epoch in range(1, int(params["max_epochs"]) + 1):
        model.train()
        opt.zero_grad()
        logits = model(train_x, train_edge, train_attr)
        loss = F.cross_entropy(logits[train_mask], train_y[train_mask], weight=weights)
        loss.backward()
        opt.step()
        val_report, _, _ = report_for_graph(model, graphs["source_validation"], device)
        curves.append({"epoch": epoch, "train_loss": float(loss.item()), "val_macro_f1": val_report["macro_f1"], "val_micro_f1": val_report["micro_f1"]})
        if val_report["macro_f1"] > best_score:
            best_score = val_report["macro_f1"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(params["patience"]):
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / f"{name}_best.pt")
    write_csv(out_dir / f"{name}_training_curve.csv", pd.DataFrame(curves))
    return model, {"best_epoch": best_epoch, "best_source_validation_macro_f1": best_score, **params}


def main() -> None:
    config_path = repo_path("configs/graph_phase1_official.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(config["development_seed"])
    out_dir = repo_path("results/phase_1c/validation/canonical_image_full_context_seed42_v2")
    out_dir.mkdir(parents=True, exist_ok=False)
    graphs = normalize_graphs(load_graphs())
    metrics = {"task_a_classification": {}, "task_b_retrieval": {}}

    set_seed(seed)
    train = graphs["source_train"]
    train_mask = train["supervision_mask"].astype(bool)
    linear = LogisticRegression(max_iter=int(config["models"]["linear_probe"]["max_iter"]), class_weight=None, random_state=seed)
    linear.fit(train["x"][train_mask], train["y"][train_mask])
    linear_reps = {}
    for split, graph in graphs.items():
        pred = linear.predict(graph["x"])
        eval_mask = graph["evaluation_mask"].astype(bool)
        metrics["task_a_classification"].setdefault("linear_probe", {})[split] = detailed_classification_report(graph["y"][eval_mask], pred[eval_mask], PRIMARY_4_CLASSES)
        save_predictions(out_dir / f"linear_probe_{split}_predictions.csv", graph, pred)
        linear_reps[split] = linear.decision_function(graph["x"]).astype(np.float32)
    np.savez_compressed(out_dir / "linear_probe_coefficients.npz", coef=linear.coef_, intercept=linear.intercept_)
    metrics["task_b_retrieval"]["frozen_v4"] = retrieval_for_rep("frozen_v4", {split: graph["x"] for split, graph in graphs.items()}, graphs, out_dir)

    for model_name in ["mlp", "graphsage", "custom_gatv2"]:
        model, best = train_neural(model_name, graphs, config["models"][model_name], seed, out_dir)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        reps = {}
        model_metrics = {"locked_hyperparameters": best}
        for split, graph in graphs.items():
            report, pred, rep = report_for_graph(model, graph, device)
            model_metrics[split] = report
            reps[split] = rep
            save_predictions(out_dir / f"{model_name}_{split}_predictions.csv", graph, pred)
        metrics["task_a_classification"][model_name] = model_metrics
        metrics["task_b_retrieval"][model_name] = retrieval_for_rep(model_name, reps, graphs, out_dir)

    source_snapshot = load_json("results/phase_1c/source_snapshot/source_snapshot_manifest.json")
    graph_manifest = load_json("results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json")
    payload = {
        "schema_version": "phase1c_validation_results_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_id": "canonical_image_full_context_seed42_v2",
        "model_seed": seed,
        "official_model_seeds": config["official_model_seeds"],
        "official_seeds_exclude_development_seed": seed not in config["official_model_seeds"],
        "protocol": "full_context_graph_with_primary4_masks",
        "config": {"path": "configs/graph_phase1_official.yaml", "sha256": sha256_file(config_path)},
        "source_snapshot": source_snapshot["snapshot_zip"],
        "source_tree_manifest_sha256": source_snapshot["source_tree_manifest"]["sha256"],
        "git_revision": git_revision(),
        "git_dirty_status": git_dirty_status(),
        "graph_manifest": {"path": "results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json", "sha256": sha256_file(repo_path("results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json"))},
        "training_graph_sha256": graph_manifest["output"]["sha256"],
        "embedding_sha256": graph_manifest["embedding"]["sha256"],
        "split_sha256": graph_manifest["split_manifest"]["sha256"],
        "category_mapping_sha256": graph_manifest["category_mapping"]["sha256"],
        "dataset_sizes": {split: {"nodes": int(len(graph["node_ids"])), "evaluation_nodes": int(graph["evaluation_mask"].sum()), "supervision_nodes": int(graph["supervision_mask"].sum())} for split, graph in graphs.items()},
        "metrics": metrics,
    }
    write_json(out_dir / "phase1c_validation_results.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
