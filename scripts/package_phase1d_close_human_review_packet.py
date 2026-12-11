from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "phase_1d_close"
PACKET_PATH = OUT_DIR / "human_review_packet.zip"
REQUIRED = [
    "human_review/category_mapping_review_sheet.csv",
    "human_review/CATEGORY_REVIEW_INSTRUCTIONS.md",
    "human_review/coordinate_large_group_review_sheet.csv",
    "human_review/COORDINATE_REVIEW_INSTRUCTIONS.md",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = [PROJECT_ROOT / path for path in REQUIRED]
    missing = [rel(path) for path in files if not path.exists()]
    if missing:
        raise SystemExit("Missing human review packet files:\n" + "\n".join(missing))
    entries = [{"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size} for path in files]
    manifest = {
        "schema_version": "phase1d_close_human_review_packet_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "packet_policy": "reviewer_controlled_fields_blank; human_review_required_before_official_five_seed",
        "category_review_sheet": "human_review/category_mapping_review_sheet.csv",
        "coordinate_review_sheet": "human_review/coordinate_large_group_review_sheet.csv",
        "category_review_rows": sum(1 for _ in (PROJECT_ROOT / "human_review/category_mapping_review_sheet.csv").open("r", encoding="utf-8")) - 1,
        "coordinate_group_rows": sum(1 for _ in (PROJECT_ROOT / "human_review/coordinate_large_group_review_sheet.csv").open("r", encoding="utf-8")) - 1,
        "files": entries,
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    with zipfile.ZipFile(PACKET_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, rel(path))
        archive.writestr("human_review/review_packet_manifest.json", manifest_bytes)
    packet_manifest = {
        **manifest,
        "packet_path": rel(PACKET_PATH),
        "packet_sha256": sha256_file(PACKET_PATH),
        "packet_bytes": PACKET_PATH.stat().st_size,
    }
    sidecar = OUT_DIR / "human_review_packet_manifest.json"
    sidecar.write_text(json.dumps(packet_manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    (OUT_DIR / "human_review_packet_manifest.json.sha256").write_text(
        f"{sha256_file(sidecar)}  human_review_packet_manifest.json\n",
        encoding="utf-8",
    )
    print(json.dumps(packet_manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
