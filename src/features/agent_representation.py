from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing training export: {path}. Run `npm run export:representation-data` in backend first."
        )
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def is_pair_record(record: dict[str, Any]) -> bool:
    return record.get("record_type") in {"query_positive_poi", "query_negative_poi", "persona_memory_positive"}


def query_text(record: dict[str, Any]) -> str:
    context = record.get("query_context") or {}
    return " | ".join(
        [
            str(record.get("query") or ""),
            str(record.get("target_role") or ""),
            json.dumps(context, ensure_ascii=False, sort_keys=True),
        ]
    )


def poi_text(record: dict[str, Any]) -> str:
    poi = record.get("poi") or {}
    return " | ".join(
        [
            str(poi.get("name") or ""),
            str(poi.get("category") or ""),
            str(poi.get("district") or ""),
            str(poi.get("semantic_text") or ""),
        ]
    )


def build_joint_text(record: dict[str, Any]) -> str:
    poi = record.get("poi") or {}
    context = record.get("query_context") or {}
    pieces = [
        str(record.get("query") or ""),
        str(record.get("target_role") or ""),
        str(poi.get("name") or ""),
        str(poi.get("category") or ""),
        str(poi.get("district") or ""),
        str(poi.get("semantic_text") or ""),
        json.dumps(context, ensure_ascii=False, sort_keys=True),
    ]
    return " | ".join(piece for piece in pieces if piece)


def poi_numeric(record: dict[str, Any]) -> list[float]:
    poi = record.get("poi") or {}
    numeric = poi.get("numeric_features") or {}
    rating = float(numeric.get("rating") or 0.0)
    review_count = float(numeric.get("review_count") or 0.0)
    return [
        rating / 5.0 if rating <= 5 else rating / 10.0,
        math.log1p(max(review_count, 0.0)) / 10.0,
        1.0 if record.get("record_type") == "persona_memory_positive" else 0.0,
    ]


def numeric_features(records: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([poi_numeric(record) for record in records], dtype=np.float32)


def group_key(record: dict[str, Any]) -> str:
    return str(record.get("sample_id") or record.get("persona_id") or record.get("query") or "unknown")


def grouped_train_test_split(
    records: list[dict[str, Any]],
    labels: np.ndarray,
    test_size: float = 0.35,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[group_key(record)].append(index)

    rng = np.random.default_rng(seed)
    group_names = np.asarray(sorted(groups))
    rng.shuffle(group_names)

    target_test_records = max(1, int(len(records) * test_size))
    test_indices: list[int] = []
    train_indices: list[int] = []
    for name in group_names:
        bucket = groups[str(name)]
        if len(test_indices) < target_test_records:
            test_indices.extend(bucket)
        else:
            train_indices.extend(bucket)

    if not train_indices or not test_indices:
        raise ValueError("Grouped split failed; need more synthetic groups.")

    return (
        [records[index] for index in train_indices],
        [records[index] for index in test_indices],
        labels[train_indices],
        labels[test_indices],
    )


def ranking_metrics(records: list[dict[str, Any]], labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for record, label, score in zip(records, labels, scores):
        grouped[group_key(record)].append((int(label), float(score)))

    recall_at_5: list[float] = []
    precision_at_5: list[float] = []
    mrr: list[float] = []
    for items in grouped.values():
        positives = sum(label for label, _ in items)
        if positives <= 0:
            continue
        ranked = sorted(items, key=lambda item: item[1], reverse=True)
        top5 = ranked[:5]
        hits = sum(label for label, _ in top5)
        recall_at_5.append(hits / positives)
        precision_at_5.append(hits / max(len(top5), 1))
        first_hit_rank = next((idx + 1 for idx, (label, _) in enumerate(ranked) if label == 1), None)
        mrr.append(0.0 if first_hit_rank is None else 1.0 / first_hit_rank)

    return {
        "recall_at_5": float(np.mean(recall_at_5)) if recall_at_5 else 0.0,
        "precision_at_5": float(np.mean(precision_at_5)) if precision_at_5 else 0.0,
        "mrr": float(np.mean(mrr)) if mrr else 0.0,
    }

