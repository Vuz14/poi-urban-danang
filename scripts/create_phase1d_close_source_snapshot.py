from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "phase_1d_close" / "source_snapshot"
EXCLUDE_PREFIXES = {".git", "dataset", "results", "backups", "venv", "__pycache__", "reports_data"}
INCLUDE_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".txt", ".csv"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> str:
    try:
        return subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def include(path: Path) -> bool:
    rel = path.relative_to(PROJECT_ROOT)
    if rel.parts and rel.parts[0] in EXCLUDE_PREFIXES:
        return False
    return path.is_file() and path.suffix.lower() in INCLUDE_SUFFIXES


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted([path for path in PROJECT_ROOT.rglob("*") if include(path)], key=lambda p: p.as_posix())
    manifest_csv = OUT_DIR / "source_tree_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "sha256", "bytes"])
        writer.writeheader()
        for path in files:
            writer.writerow({"path": path.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    snapshot_zip = OUT_DIR / "phase1d_close_source_snapshot.zip"
    with zipfile.ZipFile(snapshot_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(manifest_csv, "source_tree_manifest.csv")
        for path in files:
            archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    config = PROJECT_ROOT / "configs" / "graph_phase1_official.yaml"
    payload = {
        "schema_version": "phase1d_close_source_snapshot_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_revision": git_revision(),
        "git_dirty_status": git_dirty(),
        "official_config": {"path": "configs/graph_phase1_official.yaml", "sha256": sha256_file(config)},
        "source_tree_manifest": {
            "path": "results/phase_1d_close/source_snapshot/source_tree_manifest.csv",
            "sha256": sha256_file(manifest_csv),
            "file_count": len(files),
        },
        "snapshot_zip": {
            "path": "results/phase_1d_close/source_snapshot/phase1d_close_source_snapshot.zip",
            "sha256": sha256_file(snapshot_zip),
            "bytes": snapshot_zip.stat().st_size,
        },
    }
    manifest_json = OUT_DIR / "source_snapshot_manifest.json"
    manifest_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (OUT_DIR / "source_snapshot_manifest.json.sha256").write_text(
        f"{sha256_file(manifest_json)}  source_snapshot_manifest.json\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
