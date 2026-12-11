from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


SELF_HASH_KEYS = {"manifest_sha256", "self_sha256", "content_sha256"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def strip_self_hash_fields(value: Any) -> tuple[Any, list[str]]:
    removed: list[str] = []
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in SELF_HASH_KEYS:
                removed.append(key)
                continue
            stripped, child_removed = strip_self_hash_fields(item)
            removed.extend(f"{key}.{child}" for child in child_removed)
            out[key] = stripped
        return out, removed
    if isinstance(value, list):
        out_list = []
        for idx, item in enumerate(value):
            stripped, child_removed = strip_self_hash_fields(item)
            removed.extend(f"{idx}.{child}" for child in child_removed)
            out_list.append(stripped)
        return out_list, removed
    return value, removed


def write_sha256_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def read_sha256_sidecar(path: Path) -> str:
    text = path.with_name(path.name + ".sha256").read_text(encoding="utf-8").strip()
    return text.split()[0]
