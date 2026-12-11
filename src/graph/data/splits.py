from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np


def stratified_indices(labels: list[str], val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    buckets: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        buckets.setdefault(str(label), []).append(idx)
    train, val = [], []
    for label in sorted(buckets):
        values = buckets[label][:]
        rng.shuffle(values)
        if len(values) <= 1:
            train.extend(values)
            continue
        val_count = min(len(values) - 1, max(1, int(round(len(values) * val_fraction))))
        val.extend(values[:val_count])
        train.extend(values[val_count:])
    rng.shuffle(train)
    rng.shuffle(val)
    return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


def save_split(path: str | Path, labels: list[str], val_fraction: float, seed: int, source_domain: str) -> dict:
    train, val = stratified_indices(labels, val_fraction, seed)
    payload = {
        "source_domain": source_domain,
        "seed": seed,
        "val_fraction": val_fraction,
        "train_indices": train.tolist(),
        "val_indices": val.tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["split_sha256"] = hashlib.sha256(encoded).hexdigest()
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return payload
