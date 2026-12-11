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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import PRIMARY_4_CLASSES, build_subset_edges, load_json, load_npz, rel_path, repo_path, sha256_file, write_csv, write_json
from src.graph.evaluation.metrics import clustering_scores, detailed_classification_report, retrieval_scores
from src.graph.models.gatv2 import GATv2
from src.graph.models.graphsage import GraphSAGE
from src.graph.models.mlp_baseline import MLPBaseline


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split_ids(split_id: str, name: str) -> list[str]:
    filename = {
        "train": "train_node_ids.txt",
        "validation": "validation_node_ids.txt",
        "heldout_source_test": "heldout_source_test_node_ids.txt",
    }[name]
    return repo_path(f"results/phase_1b/splits/{split_id}/{filename}").read_text(encoding="utf-8").splitlines()


def domain_subset(artifact: dict, ids: list[str] | None, allowed_labels: list[str], scaler: StandardScaler | None = None) -> dict:
    node_ids = np.asarray([str(v) for v in artifact["node_id"].tolist()], dtype=object)
    labels = np.asarray([str(v) for v in artifact["canonical_label"].tolist()], dtype=object)
    keep = np.isin(labels, allowed_labels)
    if ids is not None:
        keep &= np.isin(node_ids, np.asarray(ids, dtype=object))
    idx = np.where(keep)[0]
    label_to_idx = {label: pos for pos, label in enumerate(allowed_labels)}
    x = artifact["embedding"][idx].astype(np.float32)
    if scaler is not None:
        x = scaler.transform(x).astype(np.float32)
    edge_index, edge_attr, edge_stats = build_subset_edges(
        artifact["lat"][idx],
        artifact["lon"][idx],
        k=10,
        symmetrize=True,
        self_loops=False,
        distance_cap_m=None,
    )
    return {
        "x": x,
        "y": np.asarray([label_to_idx[str(label)] for label in labels[idx]], dtype=np.int64),
        "labels": labels[idx].tolist(),
        "node_ids": node_ids[idx].tolist(),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_stats": edge_stats,
    }


def tensors(data: dict, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(data["x"], dtype=torch.float32, device=device),
        torch.tensor(data["edge_index"], dtype=torch.long, device=device),
        torch.tensor(data["edge_attr"], dtype=torch.float32, device=device),
        torch.tensor(data["y"], dtype=torch.long, device=device),
    )


def model_factory(name: str, in_dim: int, hidden_dim: int, out_dim: int) -> torch.nn.Module:
    if name == "mlp":
        return MLPBaseline(in_dim, hidden_dim, out_dim)
    if name == "graphsage":
        return GraphSAGE(in_dim, hidden_dim, out_dim)
    if name == "gatv2":
        return GATv2(in_dim, hidden_dim, out_dim)
    raise ValueError(name)


def class_weights(y: np.ndarray, out_dim: int, mode: str, device: str) -> torch.Tensor | None:
    if mode == "unweighted":
        return None
    counts = np.bincount(y, minlength=out_dim).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def predict_model(model: torch.nn.Module, data: dict, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x, edge_index, edge_attr, _ = tensors(data, device)
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        embedding = model.encode(x, edge_index, edge_attr) if hasattr(model, "encode") else logits
    return logits.argmax(dim=1).cpu().numpy(), embedding.cpu().numpy().astype(np.float32)


def train_neural(model_name: str, train: dict, val: dict, settings: dict, out_dim: int, out_dir: Path) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = None
    all_trials = []
    for hidden_dim in settings["hidden_dims"]:
        for lr in settings["learning_rates"]:
            for weight_mode in settings["loss_weighting"]:
                set_seed(settings["seed"])
                model = model_factory(model_name, train["x"].shape[1], hidden_dim, out_dim).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
                train_x, train_edge, train_attr, train_y = tensors(train, device)
                val_x, val_edge, val_attr, val_y = tensors(val, device)
                weights = class_weights(train["y"], out_dim, weight_mode, device)
                best_state = None
                best_score = -1.0
                best_epoch = 0
                stale = 0
                curves = []
                for epoch in range(1, settings["max_epochs"] + 1):
                    model.train()
                    opt.zero_grad()
                    logits = model(train_x, train_edge, train_attr)
                    loss = F.cross_entropy(logits, train_y, weight=weights)
                    loss.backward()
                    opt.step()
                    model.eval()
                    with torch.no_grad():
                        val_logits = model(val_x, val_edge, val_attr)
                        val_loss = F.cross_entropy(val_logits, val_y, weight=weights).item()
                    val_pred = val_logits.argmax(dim=1).detach().cpu().numpy()
                    val_report = detailed_classification_report(val["y"], val_pred, PRIMARY_4_CLASSES)
                    curve = {
                        "epoch": epoch,
                        "train_loss": float(loss.item()),
                        "val_loss": float(val_loss),
                        "val_macro_f1": val_report["macro_f1"],
                        "val_micro_f1": val_report["micro_f1"],
                    }
                    curves.append(curve)
                    if val_report["macro_f1"] > best_score:
                        best_score = val_report["macro_f1"]
                        best_epoch = epoch
                        best_state = deepcopy(model.state_dict())
                        stale = 0
                    else:
                        stale += 1
                    if stale >= settings["patience"]:
                        break
                trial = {
                    "model": model_name,
                    "hidden_dim": hidden_dim,
                    "lr": lr,
                    "loss_weighting": weight_mode,
                    "best_val_macro_f1": best_score,
                    "best_epoch": best_epoch,
                    "curve": curves,
                    "state_dict": best_state,
                }
                all_trials.append(trial)
                if best is None or trial["best_val_macro_f1"] > best["best_val_macro_f1"]:
                    best = trial
    assert best is not None and best["state_dict"] is not None
    model = model_factory(model_name, train["x"].shape[1], best["hidden_dim"], out_dim).to(device)
    model.load_state_dict(best["state_dict"])
    curve_frame = pd.DataFrame(best["curve"])
    write_csv(out_dir / f"{model_name}_training_curve.csv", curve_frame)
    torch.save(best["state_dict"], out_dir / f"{model_name}_best.pt")
    return {"model": model, "best_trial": {key: value for key, value in best.items() if key not in {"state_dict", "curve"}}, "all_trials": [{key: value for key, value in trial.items() if key not in {"state_dict", "curve"}} for trial in all_trials]}


def save_predictions(path: Path, data: dict, pred: np.ndarray) -> str:
    frame = pd.DataFrame({"node_id": data["node_ids"], "true_label": data["labels"], "pred_label": [PRIMARY_4_CLASSES[int(v)] for v in pred]})
    return write_csv(path, frame)


def eval_representation(name: str, embeddings: dict[str, np.ndarray], datasets: dict[str, dict], out_dir: Path) -> dict:
    out = {}
    for split_name, emb in embeddings.items():
        labels = datasets[split_name]["labels"]
        out[split_name] = {
            **retrieval_scores(emb, labels),
            **clustering_scores(emb, labels),
        }
        np.savez_compressed(out_dir / f"{name}_{split_name}_representation.npz", embedding=emb, node_ids=np.asarray(datasets[split_name]["node_ids"], dtype=object), labels=np.asarray(labels, dtype=object))
    return out


def main() -> None:
    settings = {
        "seed": 42,
        "max_epochs": 25,
        "patience": 5,
        "learning_rates": [0.001, 0.0005],
        "hidden_dims": [128],
        "loss_weighting": ["unweighted", "class_weighted"],
        "selection_metric": "source_validation_macro_f1",
        "feature_normalization": "standard_scaler_fit_source_train_only",
    }
    run_id = "canonical_image_primary4_inductive_seed42_dev_v1"
    out_dir = repo_path(f"results/phase_1b/development/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    split_manifest = load_json("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json")
    source = load_npz(manifest["artifacts"]["google_maps"]["artifact_path"])
    foody = load_npz(manifest["artifacts"]["foody"]["artifact_path"])

    raw_train = domain_subset(source, load_split_ids(split_manifest["split_id"], "train"), PRIMARY_4_CLASSES)
    scaler = StandardScaler().fit(raw_train["x"])
    datasets = {
        "source_train": domain_subset(source, load_split_ids(split_manifest["split_id"], "train"), PRIMARY_4_CLASSES, scaler),
        "source_validation": domain_subset(source, load_split_ids(split_manifest["split_id"], "validation"), PRIMARY_4_CLASSES, scaler),
        "source_heldout_test": domain_subset(source, load_split_ids(split_manifest["split_id"], "heldout_source_test"), PRIMARY_4_CLASSES, scaler),
        "foody_report_only": domain_subset(foody, None, PRIMARY_4_CLASSES, scaler),
    }
    out_dim = len(PRIMARY_4_CLASSES)
    metrics = {"task_a_classification": {}, "task_b_retrieval": {}}

    linear_results = {}
    best_linear = None
    for weight_mode in settings["loss_weighting"]:
        clf = LogisticRegression(max_iter=1000, class_weight="balanced" if weight_mode == "class_weighted" else None, random_state=settings["seed"], multi_class="auto")
        clf.fit(datasets["source_train"]["x"], datasets["source_train"]["y"])
        val_pred = clf.predict(datasets["source_validation"]["x"])
        val_report = detailed_classification_report(datasets["source_validation"]["y"], val_pred, PRIMARY_4_CLASSES)
        trial = {"loss_weighting": weight_mode, "source_validation_macro_f1": val_report["macro_f1"], "classifier": clf}
        if best_linear is None or trial["source_validation_macro_f1"] > best_linear["source_validation_macro_f1"]:
            best_linear = trial
    assert best_linear is not None
    linear_results["best_trial"] = {"loss_weighting": best_linear["loss_weighting"], "source_validation_macro_f1": best_linear["source_validation_macro_f1"]}
    for split_name, data in datasets.items():
        pred = best_linear["classifier"].predict(data["x"])
        metrics["task_a_classification"].setdefault("linear_probe", {})[split_name] = detailed_classification_report(data["y"], pred, PRIMARY_4_CLASSES)
        save_predictions(out_dir / f"linear_probe_{split_name}_predictions.csv", data, pred)
    np.savez_compressed(out_dir / "linear_probe_coefficients.npz", coef=best_linear["classifier"].coef_, intercept=best_linear["classifier"].intercept_)
    metrics["task_a_classification"]["linear_probe"]["best_trial"] = linear_results["best_trial"]

    frozen_reps = {split_name: data["x"] for split_name, data in datasets.items()}
    metrics["task_b_retrieval"]["frozen_v4"] = eval_representation("frozen_v4", frozen_reps, datasets, out_dir)

    for model_name in ["mlp", "graphsage", "gatv2"]:
        trained = train_neural(model_name, datasets["source_train"], datasets["source_validation"], settings, out_dim, out_dir)
        model = trained["model"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_metrics = {}
        reps = {}
        for split_name, data in datasets.items():
            pred, rep = predict_model(model, data, device)
            model_metrics[split_name] = detailed_classification_report(data["y"], pred, PRIMARY_4_CLASSES)
            save_predictions(out_dir / f"{model_name}_{split_name}_predictions.csv", data, pred)
            reps[split_name] = rep
        model_metrics["best_trial"] = trained["best_trial"]
        model_metrics["all_trials"] = trained["all_trials"]
        metrics["task_a_classification"][model_name] = model_metrics
        metrics["task_b_retrieval"][model_name] = eval_representation(model_name, reps, datasets, out_dir)

    payload = {
        "schema_version": "phase1b_development_results_v1",
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "embedding_track": "canonical_image",
        "checkpoint": manifest["checkpoint"],
        "split_manifest": {"path": rel_path("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json"), "sha256": sha256_file(repo_path("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json"))},
        "label_set": "primary_4class_v1",
        "protocol": "inductive_source_only_development",
        "foody_policy": "report_only_not_used_for_selection",
        "settings": settings,
        "dataset_sizes": {name: len(data["node_ids"]) for name, data in datasets.items()},
        "metrics": metrics,
    }
    write_json(out_dir / "phase1b_development_results.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
