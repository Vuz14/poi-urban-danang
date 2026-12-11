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


ALLOWED_INTERPRETATIONS = {
    "verified_duplicate_records",
    "distinct_co_located_businesses",
    "coordinate_assignment_artifact",
    "mixed_group",
    "unresolved",
}


def fail(errors: list[str]) -> None:
    payload = {
        "schema_version": "phase1d_close_coordinate_review_summary_status_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "FAILED_PRECONDITION",
        "errors": errors,
    }
    write_json("results/phase_1d_close/coordinate_review_summary_status.json", payload)
    raise SystemExit("Coordinate group review is not complete:\n" + "\n".join(errors))


def main() -> None:
    sheet_path = repo_path("human_review/coordinate_large_group_review_sheet.csv")
    sheet = pd.read_csv(sheet_path, dtype=str).fillna("")
    errors: list[str] = []
    required = ["coord_key", "group_size", "group_interpretation", "reviewer_id", "reviewed_at", "notes"]
    for column in required:
        if column not in sheet.columns:
            errors.append(f"missing required column: {column}")
        elif sheet[column].astype(str).str.strip().eq("").any():
            errors.append(f"blank required column: {column}")
    invalid = sorted(set(sheet.loc[~sheet["group_interpretation"].isin(ALLOWED_INTERPRETATIONS), "group_interpretation"])) if "group_interpretation" in sheet.columns else []
    invalid = [value for value in invalid if value]
    if invalid:
        errors.append("invalid interpretations: " + ",".join(invalid))
    duplicated = sheet["coord_key"].duplicated().sum() if "coord_key" in sheet.columns else 0
    if duplicated:
        errors.append(f"duplicate coordinate group decisions: {duplicated}")
    if "coord_key" not in sheet.columns or sheet["coord_key"].nunique() != 5:
        errors.append("exactly five large coordinate groups must be reviewed")
    if errors:
        fail(errors)

    sheet["group_size_int"] = sheet["group_size"].astype(int)
    summary = (
        sheet.groupby("group_interpretation")["group_size_int"]
        .agg(group_count="count", affected_poi_count="sum")
        .reset_index()
    )
    sheet_sha = write_csv("human_review/coordinate_large_group_review_sheet.csv", sheet.drop(columns=["group_size_int"]))
    summary_sha = write_csv("human_review/coordinate_group_review_summary.csv", summary)
    manifest = {
        "schema_version": "phase1d_close_coordinate_review_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed_human_review",
        "review_sheet": {
            "path": "human_review/coordinate_large_group_review_sheet.csv",
            "sha256": sheet_sha,
            "group_count": int(len(sheet)),
        },
        "summary_csv": {"path": "human_review/coordinate_group_review_summary.csv", "sha256": summary_sha},
        "affected_pois_by_interpretation": summary.to_dict("records"),
        "policy": "review-only; no automatic node collapse",
    }
    write_json("human_review/coordinate_review_manifest.json", manifest)
    write_json("results/phase_1d_close/coordinate_review_manifest.json", manifest)
    for rel in [
        "human_review/coordinate_review_manifest.json",
        "human_review/coordinate_large_group_review_sheet.csv",
        "human_review/coordinate_group_review_summary.csv",
        "results/phase_1d_close/coordinate_review_manifest.json",
    ]:
        path = repo_path(rel)
        path.with_name(path.name + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
