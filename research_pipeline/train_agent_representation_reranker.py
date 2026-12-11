"""Train and visualize a grounded agent reranker from backend exports.

This is the research-side bridge for Danang UrbanAgent AI:

1. Backend exports grounded user/persona/POI pairs to
   D:/POI-urban-danang-BE/data/training/agent_representation_pairs_v1.jsonl.
2. This script trains a lightweight representation reranker in poi_urban.
3. It writes metrics and figures that can be used in reports and PISI slides.

The model here is intentionally classical and transparent. It is the first
research baseline before moving to a PyTorch contrastive encoder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import FunctionTransformer

from src.features.agent_representation import (
    build_joint_text,
    grouped_train_test_split,
    is_pair_record,
    numeric_features,
    ranking_metrics,
    read_jsonl,
)

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


DEFAULT_INPUT = Path("D:/POI-urban-danang-BE/data/training/agent_representation_pairs_v1.jsonl")
DEFAULT_OUTPUT_DIR = Path("results/agent_representation")


def build_text(record: dict[str, Any]) -> str:
    return build_joint_text(record)


def make_feature_union(records_for_shape: list[dict[str, Any]]) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "text",
                TfidfVectorizer(
                    preprocessor=build_text,
                    token_pattern=r"(?u)\b\w\w+\b",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=6000,
                ),
            ),
            (
                "numeric",
                FunctionTransformer(lambda rows: numeric_features(list(rows)), validate=False),
            ),
        ]
    )


def evaluate(records: list[dict[str, Any]], labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = ranking_metrics(records, labels, scores)
    if len(set(labels.tolist())) > 1:
        metrics["roc_auc"] = float(roc_auc_score(labels, scores))
        metrics["average_precision"] = float(average_precision_score(labels, scores))
    else:
        metrics["roc_auc"] = 0.0
        metrics["average_precision"] = 0.0
    return metrics


def plot_metrics(metrics: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = ["roc_auc", "average_precision", "recall_at_5", "precision_at_5", "mrr"]
    values = [float(metrics["test"].get(key, 0.0)) for key in keys]

    if plt is None:
        width = 980
        height = 520
        chart_x = 90
        chart_y = 90
        chart_w = 820
        chart_h = 330
        bar_w = 112
        gap = 52
        colors = ["#2563eb", "#0891b2", "#059669", "#d97706", "#7c3aed"]
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#f8fafc"/>',
            '<text x="42" y="48" fill="#0f172a" font-family="Arial, sans-serif" font-size="24" font-weight="800">Danang UrbanAgent Representation Reranker</text>',
            '<text x="42" y="74" fill="#475569" font-family="Arial, sans-serif" font-size="14">Test metrics from grounded backend export</text>',
            f'<line x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" stroke="#334155" stroke-width="1"/>',
        ]
        for tick in [0, 0.25, 0.5, 0.75, 1.0]:
            y = chart_y + chart_h - tick * chart_h
            lines.append(f'<line x1="{chart_x}" y1="{y}" x2="{chart_x + chart_w}" y2="{y}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4 5"/>')
            lines.append(f'<text x="42" y="{y + 4}" fill="#64748b" font-family="Arial, sans-serif" font-size="12">{tick:.2f}</text>')
        for index, (key, value) in enumerate(zip(keys, values)):
            x = chart_x + index * (bar_w + gap) + 24
            bar_h = max(value, 0.0) * chart_h
            y = chart_y + chart_h - bar_h
            lines.append(f'<rect x="{x}" y="{y}" width="{bar_w}" height="{bar_h}" rx="8" fill="{colors[index]}"/>')
            lines.append(f'<text x="{x + bar_w / 2}" y="{y - 10}" fill="#0f172a" font-family="Arial, sans-serif" font-size="13" font-weight="700" text-anchor="middle">{value:.3f}</text>')
            lines.append(f'<text x="{x + bar_w / 2}" y="{chart_y + chart_h + 30}" fill="#334155" font-family="Arial, sans-serif" font-size="12" text-anchor="middle">{key}</text>')
        lines.append('</svg>')
        (output_dir / "agent_representation_metrics.svg").write_text("\n".join(lines), encoding="utf-8")
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#2563eb", "#0891b2", "#059669", "#d97706", "#7c3aed"]
    ax.bar(keys, values, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_title("Danang UrbanAgent Representation Reranker - Test Metrics", fontsize=14, weight="bold")
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    for idx, value in enumerate(values):
        ax.text(idx, min(value + 0.035, 1.02), f"{value:.3f}", ha="center", fontsize=10, weight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "agent_representation_metrics.png", dpi=180)
    plt.close(fig)


def train(input_path: Path, output_dir: Path) -> dict[str, Any]:
    print(f"[1/6] Reading grounded training pairs from {input_path}")
    raw_records = read_jsonl(input_path)
    records = [record for record in raw_records if is_pair_record(record) and record.get("label") in {0, 1}]
    if len(records) < 8:
        raise ValueError(f"Need at least 8 labeled pair records, got {len(records)}.")

    labels = np.asarray([int(record["label"]) for record in records], dtype=np.int64)
    print(f"[2/6] Building grouped train/test split from {len(records)} pair records")
    train_records, test_records, y_train, y_test = grouped_train_test_split(records, labels)

    print(f"[3/6] Fitting TF-IDF + numeric feature union")
    feature_union = make_feature_union(train_records)
    x_train = feature_union.fit_transform(train_records)
    x_test = feature_union.transform(test_records)

    print(f"[4/6] Training logistic reranker: train={len(train_records)} test={len(test_records)}")
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(x_train, y_train)

    print("[5/6] Evaluating grouped holdout metrics")
    train_scores = model.predict_proba(x_train)[:, 1]
    test_scores = model.predict_proba(x_test)[:, 1]

    metrics = {
        "train": evaluate(train_records, y_train, train_scores),
        "test": evaluate(test_records, y_test, test_scores),
        "data": {
            "input_file": str(input_path),
            "raw_records": len(raw_records),
            "pair_records": len(records),
            "positive_records": int(labels.sum()),
            "negative_records": int((labels == 0).sum()),
            "train_records": len(train_records),
            "test_records": len(test_records),
        },
        "model": {
            "type": "tfidf_numeric_logistic_regression",
            "purpose": "research baseline before PyTorch contrastive fine-tuning",
            "split": "grouped_by_sample_or_query",
        },
    }

    print(f"[6/6] Writing metrics and figure to {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "agent_representation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_metrics(metrics, output_dir)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    metrics = train(args.input, args.output_dir)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
