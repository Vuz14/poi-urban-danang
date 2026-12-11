from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.common.reproducibility import capture_environment


def sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    manifest = dict(payload)
    manifest["environment"] = capture_environment().to_dict()
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

