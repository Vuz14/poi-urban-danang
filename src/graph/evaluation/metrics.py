from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


def classification_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def detailed_classification_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    per_class = {
        class_names[idx]: {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx in range(len(class_names))
    }
    return {
        **classification_scores(y_true, y_pred),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).astype(int).tolist(),
        "class_names": class_names,
    }


def legacy_hit_metric_v1(embeddings: np.ndarray, labels: list[str], ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    """Phase 1A/1B compatibility: old `recall_at_k` was actually hit@k."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=object)
    if len(embeddings) < 2:
        return {f"recall_at_{k}": 0.0 for k in ks} | {"mrr": 0.0} | {f"ndcg_at_{k}": 0.0 for k in ks}
    max_k = min(max(ks) + 1, len(embeddings))
    nn = NearestNeighbors(n_neighbors=max_k, metric="cosine")
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)
    out: dict[str, float] = {}
    reciprocal_ranks = []
    for k in ks:
        hits = 0
        ndcg_values = []
        for idx in range(len(labels_arr)):
            neighbors = [j for j in indices[idx].tolist() if j != idx][:k]
            rel = np.asarray([1.0 if labels_arr[j] == labels_arr[idx] else 0.0 for j in neighbors], dtype=np.float32)
            hits += int(rel.max() > 0) if len(rel) else 0
            gains = rel / np.log2(np.arange(2, len(rel) + 2))
            ideal_count = min(k, int(np.sum(labels_arr == labels_arr[idx]) - 1))
            ideal = np.ones(ideal_count, dtype=np.float32) / np.log2(np.arange(2, ideal_count + 2))
            ndcg_values.append(float(gains.sum() / ideal.sum()) if ideal.sum() > 0 else 0.0)
        out[f"recall_at_{k}"] = float(hits / len(labels_arr))
        out[f"ndcg_at_{k}"] = float(np.mean(ndcg_values)) if ndcg_values else 0.0
    for idx in range(len(labels_arr)):
        neighbors = [j for j in indices[idx].tolist() if j != idx]
        rank = next((rank + 1 for rank, j in enumerate(neighbors) if labels_arr[j] == labels_arr[idx]), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
    out["mrr"] = float(np.mean(reciprocal_ranks))
    return out


def retrieval_scores(embeddings: np.ndarray, labels: list[str], ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=object)
    out: dict[str, float] = {
        "schema": "phase1c_retrieval_metrics_v2",
        "hit_at_5": 0.0,
        "hit_at_10": 0.0,
        "macro_hit_at_5": 0.0,
        "macro_hit_at_10": 0.0,
        "recall_at_5_standard": 0.0,
        "recall_at_10_standard": 0.0,
        "mrr_full": 0.0,
        "mrr_at_10": 0.0,
        "ndcg_at_5": 0.0,
        "ndcg_at_10": 0.0,
    }
    if len(embeddings) < 2:
        out["per_class"] = {}
        out["chance_baseline"] = {}
        return out
    nn = NearestNeighbors(n_neighbors=len(embeddings), metric="cosine")
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)
    class_metrics: dict[str, dict[str, float]] = {}
    labels_unique = sorted({str(label) for label in labels_arr.tolist()})
    per_query = []
    for idx in range(len(labels_arr)):
        neighbors = [j for j in indices[idx].tolist() if j != idx]
        relevant_total = int(np.sum(labels_arr == labels_arr[idx]) - 1)
        row = {"label": str(labels_arr[idx]), "relevant_total": relevant_total}
        for k in ks:
            top = neighbors[:k]
            rel = np.asarray([1.0 if labels_arr[j] == labels_arr[idx] else 0.0 for j in top], dtype=np.float32)
            hit = float(rel.max() > 0) if len(rel) and relevant_total > 0 else 0.0
            standard_recall = float(rel.sum() / relevant_total) if relevant_total > 0 else 0.0
            gains = rel / np.log2(np.arange(2, len(rel) + 2))
            ideal_count = min(k, relevant_total)
            ideal = np.ones(ideal_count, dtype=np.float32) / np.log2(np.arange(2, ideal_count + 2))
            row[f"hit_at_{k}"] = hit
            row[f"recall_at_{k}_standard"] = standard_recall
            row[f"ndcg_at_{k}"] = float(gains.sum() / ideal.sum()) if ideal.sum() > 0 else 0.0
        rank_full = next((rank + 1 for rank, j in enumerate(neighbors) if labels_arr[j] == labels_arr[idx]), None)
        row["mrr_full"] = 1.0 / rank_full if rank_full else 0.0
        row["mrr_at_10"] = 1.0 / rank_full if rank_full and rank_full <= 10 else 0.0
        per_query.append(row)
    for metric in ["hit_at_5", "hit_at_10", "recall_at_5_standard", "recall_at_10_standard", "mrr_full", "mrr_at_10", "ndcg_at_5", "ndcg_at_10"]:
        out[metric] = float(np.mean([row[metric] for row in per_query]))
    for label in labels_unique:
        rows = [row for row in per_query if row["label"] == label]
        class_metrics[label] = {
            metric: float(np.mean([row[metric] for row in rows])) if rows else 0.0
            for metric in ["hit_at_5", "hit_at_10", "recall_at_5_standard", "recall_at_10_standard", "mrr_full", "mrr_at_10", "ndcg_at_5", "ndcg_at_10"]
        }
    out["macro_hit_at_5"] = float(np.mean([vals["hit_at_5"] for vals in class_metrics.values()])) if class_metrics else 0.0
    out["macro_hit_at_10"] = float(np.mean([vals["hit_at_10"] for vals in class_metrics.values()])) if class_metrics else 0.0
    counts = {label: int(np.sum(labels_arr == label)) for label in labels_unique}
    n_minus_self = max(1, len(labels_arr) - 1)
    out["chance_baseline"] = {
        label: {
            "hit_at_5_random": float(1.0 - max(0.0, 1.0 - (counts[label] - 1) / n_minus_self) ** min(5, n_minus_self)),
            "hit_at_10_random": float(1.0 - max(0.0, 1.0 - (counts[label] - 1) / n_minus_self) ** min(10, n_minus_self)),
        }
        for label in labels_unique
    }
    out["per_class"] = class_metrics
    out["legacy_hit_metric_v1"] = legacy_hit_metric_v1(embeddings, labels, ks)
    return out


def clustering_scores(embeddings: np.ndarray, labels: list[str]) -> dict[str, float]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=object)
    unique = np.unique(labels_arr)
    silhouette = 0.0
    nmi = 0.0
    ari = 0.0
    if len(unique) > 1 and len(unique) < len(labels_arr):
        try:
            silhouette = float(silhouette_score(embeddings, labels_arr, metric="cosine"))
        except ValueError:
            silhouette = 0.0
        try:
            clusters = KMeans(n_clusters=len(unique), random_state=42, n_init=10).fit_predict(embeddings)
            nmi = float(normalized_mutual_info_score(labels_arr, clusters))
            ari = float(adjusted_rand_score(labels_arr, clusters))
        except ValueError:
            nmi = 0.0
            ari = 0.0
    return {
        "silhouette": silhouette,
        "nmi": nmi,
        "ari": ari,
    }
