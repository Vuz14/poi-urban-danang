from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import repo_path, sha256_file, write_csv, write_json


ALLOWED_INTERPRETATIONS = [
    "verified_duplicate_records",
    "distinct_co_located_businesses",
    "coordinate_assignment_artifact",
    "mixed_group",
    "unresolved",
]
LARGE_GROUP_SIZES = [211, 77, 74, 54, 49]


def compact_values(values: pd.Series, limit: int = 8) -> str:
    unique = []
    for value in values.astype(str).tolist():
        if value and value not in unique:
            unique.append(value)
        if len(unique) >= limit:
            break
    return " | ".join(unique)


def main() -> None:
    human_dir = repo_path("human_review")
    human_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.read_csv(repo_path("research/coordinate_provenance_groups.csv"), dtype=str).fillna("")
    detail["group_size_int"] = detail["group_size"].astype(int)
    rows = []
    for size in LARGE_GROUP_SIZES:
        group = detail[detail["group_size_int"] == size].copy()
        if group.empty:
            raise SystemExit(f"Missing requested large coordinate group size: {size}")
        coord_key = group.iloc[0]["coord_key"]
        rows.append({
            "coord_key": coord_key,
            "group_size": size,
            "representative_poi_names": compact_values(group["poi_name"]),
            "representative_original_categories": compact_values(group["original_category"]),
            "representative_canonical_categories": compact_values(group["canonical_category"]),
            "name_similarity_group_mean": group.iloc[0]["name_similarity_group_mean"],
            "same_category_rate": group["original_category"].value_counts(normalize=True).max(),
            "earliest_confirmed_data_stage": "dataset/processed/poi_processed_gmap.csv",
            "group_interpretation": "",
            "evidence": group.iloc[0]["decision_evidence"].replace("Root cause", "Earliest confirmed stage"),
            "reviewer_id": "",
            "reviewed_at": "",
            "notes": "",
        })
    sheet = pd.DataFrame(rows)
    sheet_sha = write_csv("human_review/coordinate_large_group_review_sheet.csv", sheet)
    instructions = """# Coordinate Group Review Instructions

Review one row per large duplicate-coordinate group.

Fill these reviewer-controlled fields:

- `group_interpretation`: must be one of
  `verified_duplicate_records`, `distinct_co_located_businesses`,
  `coordinate_assignment_artifact`, `mixed_group`, or `unresolved`.
- `reviewer_id`: stable human reviewer identifier.
- `reviewed_at`: review timestamp, ISO-like date/time preferred.
- `notes`: short evidence note. Required for every reviewed group.

Do not collapse nodes in this sheet. This is a review artifact only.

Use `earliest_confirmed_data_stage` rather than claiming root cause. The audit
currently confirms duplicates at `dataset/processed/poi_processed_gmap.csv`;
it does not prove whether the issue originated at crawl/raw source.
"""
    (human_dir / "COORDINATE_REVIEW_INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")
    manifest = {
        "schema_version": "phase1d_close_coordinate_review_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "pending_human_review",
        "review_sheet": {
            "path": "human_review/coordinate_large_group_review_sheet.csv",
            "sha256": sheet_sha,
            "group_count": int(len(sheet)),
        },
        "allowed_interpretations": ALLOWED_INTERPRETATIONS,
        "large_group_sizes": LARGE_GROUP_SIZES,
        "policy": "one row per large group; reviewer fields intentionally blank; no automatic node collapse",
    }
    write_json("human_review/coordinate_review_manifest.json", manifest)
    write_json("results/phase_1d_close/coordinate_review_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
