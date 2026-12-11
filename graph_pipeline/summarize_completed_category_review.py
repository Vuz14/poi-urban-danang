from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.category_mapping import load_category_mapping
from src.graph.data.phase1b import repo_path, sha256_file, write_csv, write_json


REQUIRED_REVIEW_COLUMNS = [
    "reviewer_canonical_label",
    "error_type",
    "reviewer_id",
    "reviewed_at",
    "notes",
]


def wilson(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = success / total
    denom = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return (centre - margin) / denom, (centre + margin) / denom


def fail(errors: list[str]) -> None:
    payload = {
        "schema_version": "phase1d_category_review_summary_status_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "FAILED_PRECONDITION",
        "errors": errors,
    }
    write_json("results/phase_1d/category_review_summary_status.json", payload)
    raise SystemExit("Category review sheet is not complete:\n" + "\n".join(errors))


def main() -> None:
    sheet_path = repo_path("human_review/category_mapping_review_sheet.csv")
    sheet = pd.read_csv(sheet_path, dtype=str).fillna("")
    errors: list[str] = []
    missing_columns = [column for column in REQUIRED_REVIEW_COLUMNS if column not in sheet.columns]
    if missing_columns:
        errors.append("missing required columns: " + ",".join(missing_columns))
    for column in REQUIRED_REVIEW_COLUMNS:
        if column in sheet.columns and sheet[column].astype(str).str.strip().eq("").any():
            errors.append(f"blank required reviewer column: {column}")
    mapping = load_category_mapping("configs/category_mapping_v1.yaml")
    taxonomy = {rule["canonical"] for rule in mapping["rules"]}
    taxonomy.add(mapping.get("unmapped_label", "other_unmapped"))
    if "reviewer_canonical_label" in sheet.columns:
        invalid = sorted(set(sheet.loc[~sheet["reviewer_canonical_label"].isin(taxonomy), "reviewer_canonical_label"]))
        invalid = [value for value in invalid if value]
        if invalid:
            errors.append("reviewer labels outside taxonomy: " + ",".join(invalid))
    if "reviewer_id" in sheet.columns and sheet["reviewer_id"].str.lower().isin(["auto", "script", "codex", "model"]).any():
        errors.append("reviewer_id cannot identify an automated/script reviewer")
    if {"reviewer_canonical_label", "automatic_canonical_label"}.issubset(sheet.columns):
        changed = sheet["reviewer_canonical_label"] != sheet["automatic_canonical_label"]
        if (changed & sheet["error_type"].astype(str).str.strip().eq("")).any():
            errors.append("error_type is required when reviewer label differs from automatic label")
        if (changed & sheet["notes"].astype(str).str.strip().eq("")).any():
            errors.append("notes are required when reviewer label differs from automatic label")
    if errors:
        fail(errors)

    sheet["correct_bool"] = sheet["reviewer_canonical_label"] == sheet["automatic_canonical_label"]
    reviewed_sha = write_csv("human_review/category_mapping_review_sheet.csv", sheet)
    rows = []
    for (domain, label), group in sheet.groupby(["domain", "automatic_canonical_label"]):
        success = int(group["correct_bool"].sum())
        total = int(len(group))
        lo, hi = wilson(success, total)
        rows.append({
            "domain": domain,
            "automatic_canonical_label": label,
            "reviewed_rows": total,
            "correct_rows": success,
            "precision": success / total if total else 0.0,
            "precision_ci95_low": lo,
            "precision_ci95_high": hi,
        })
    summary = pd.DataFrame(rows)
    summary_sha = write_csv("human_review/category_mapping_review_summary.csv", summary)
    error_summary = (
        sheet.loc[~sheet["correct_bool"]]
        .groupby(["domain", "automatic_canonical_label", "reviewer_canonical_label", "error_type"])
        .size()
        .reset_index(name="count")
    )
    error_sha = write_csv("human_review/category_mapping_review_errors.csv", error_summary)
    manifest = {
        "schema_version": "phase1d_close_category_review_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed_human_review",
        "review_sheet": {"path": "human_review/category_mapping_review_sheet.csv", "sha256": reviewed_sha, "row_count": int(len(sheet))},
        "summary_csv": {"path": "human_review/category_mapping_review_summary.csv", "sha256": summary_sha},
        "error_summary_csv": {"path": "human_review/category_mapping_review_errors.csv", "sha256": error_sha},
        "taxonomy": sorted(taxonomy),
    }
    write_json("human_review/category_review_manifest.json", manifest)
    write_json("results/phase_1d_close/category_review_manifest.json", manifest)
    for rel in [
        "human_review/category_review_manifest.json",
        "human_review/category_mapping_review_sheet.csv",
        "human_review/category_mapping_review_summary.csv",
        "human_review/category_mapping_review_errors.csv",
        "results/phase_1d_close/category_review_manifest.json",
    ]:
        path = repo_path(rel)
        path.with_name(path.name + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
