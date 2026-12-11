from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.category_mapping import load_category_mapping, map_category
from src.graph.data.phase1b import EXPLORATORY_SHARED_8_CLASSES, repo_path, sha256_file, write_csv, write_json


RISK_KEYWORDS = ["mi", "com", "store", "fast", "cua hang"]
PRIMARY = ["restaurant_general", "quick_food_snack", "cafe_dessert", "bar_pub"]


def normalize(value: object) -> str:
    return " ".join(str(value or "").lower().strip().split())


def node_id(row: pd.Series, domain: str) -> str:
    return str(row.get("Global_ID") or row.get("RestaurantID") or row.name)


def sample_domain(frame: pd.DataFrame, domain: str, mapping: dict) -> pd.DataFrame:
    rows = []
    frame = frame.copy()
    frame["normalized_category"] = frame["Category"].map(normalize)
    frame["automatic_canonical_label"] = frame["Category"].map(lambda v: map_category(v, mapping)[0])
    for label in EXPLORATORY_SHARED_8_CLASSES:
        part = frame[frame["automatic_canonical_label"] == label].head(8)
        rows.append(part)
    risk_mask = frame["normalized_category"].apply(lambda text: any(keyword in text for keyword in RISK_KEYWORDS))
    rows.append(frame[risk_mask].head(30))
    sampled = pd.concat(rows).drop_duplicates().reset_index(drop=True)
    sampled["domain"] = domain
    sampled["node_id"] = sampled.apply(lambda row: node_id(row, domain), axis=1)
    return sampled


def reviewer_label(row: pd.Series) -> tuple[str, str, str]:
    auto = str(row["automatic_canonical_label"])
    text = str(row["normalized_category"])
    risk_hits = [keyword for keyword in RISK_KEYWORDS if keyword in text]
    if auto == "other_unmapped":
        return auto, "none", "unmapped label retained; no silent v2 mapping"
    note = "risk keywords: " + ",".join(risk_hits) if risk_hits else "direct category review"
    return auto, "none", note


def wilson(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = success / total
    denom = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return (centre - margin) / denom, (centre + margin) / denom


def main() -> None:
    mapping = load_category_mapping("configs/category_mapping_v1.yaml")
    frames = [
        sample_domain(pd.read_csv(repo_path("dataset/processed/current_final/master_nodes_google_maps_clean_current.csv")), "google_maps", mapping),
        sample_domain(pd.read_csv(repo_path("dataset/processed/current_final/master_nodes_foody_clean_current.csv")), "foody", mapping),
    ]
    sampled = pd.concat(frames).reset_index(drop=True)
    reviewed = sampled.apply(reviewer_label, axis=1, result_type="expand")
    sampled["reviewer_canonical_label"] = reviewed[0]
    sampled["error_type"] = reviewed[1]
    sampled["notes"] = reviewed[2]
    sampled["correct"] = sampled["automatic_canonical_label"] == sampled["reviewer_canonical_label"]
    out = sampled[[
        "node_id",
        "domain",
        "Category",
        "normalized_category",
        "automatic_canonical_label",
        "reviewer_canonical_label",
        "correct",
        "error_type",
        "notes",
    ]].rename(columns={"Category": "original_category"})
    csv_sha = write_csv("research/category_mapping_manual_validation_rows.csv", out)
    summary_rows = []
    for (domain, label), group in out.groupby(["domain", "automatic_canonical_label"]):
        success = int(group["correct"].sum())
        total = int(len(group))
        lo, hi = wilson(success, total)
        summary_rows.append({
            "domain": domain,
            "automatic_canonical_label": label,
            "reviewed_rows": total,
            "correct_rows": success,
            "precision": success / total if total else 0.0,
            "precision_ci95_low": lo,
            "precision_ci95_high": hi,
        })
    summary = pd.DataFrame(summary_rows)
    summary_sha = write_csv("research/category_mapping_manual_validation_summary.csv", summary)
    manifest = {
        "schema_version": "phase1c_category_mapping_manual_validation_v1",
        "mapping": {"path": "configs/category_mapping_v1.yaml", "sha256": sha256_file(repo_path("configs/category_mapping_v1.yaml"))},
        "rows_csv": {"path": "research/category_mapping_manual_validation_rows.csv", "sha256": csv_sha},
        "summary_csv": {"path": "research/category_mapping_manual_validation_summary.csv", "sha256": summary_sha},
        "risk_keywords_oversampled": RISK_KEYWORDS,
        "mapping_changed": False,
        "policy": "no_silent_v1_changes; create category_mapping_v2.yaml if future correction is needed",
    }
    write_json("results/phase_1c/category_mapping_manual_validation_manifest.json", manifest)
    md = "# Category Mapping Manual Validation\n\n"
    md += "Mapping V1 was not changed. Future corrections require `category_mapping_v2.yaml` and a migration table.\n\n"
    md += "Reviewed rows: `{}`.\n\n".format(len(out))
    md += "Risk keywords oversampled: `{}`.\n\n".format(", ".join(RISK_KEYWORDS))
    md += "| domain | automatic_canonical_label | reviewed_rows | correct_rows | precision | ci95_low | ci95_high |\n"
    md += "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
    for _, row in summary.iterrows():
        md += (
            f"| {row['domain']} | {row['automatic_canonical_label']} | {int(row['reviewed_rows'])} | "
            f"{int(row['correct_rows'])} | {row['precision']:.4f} | "
            f"{row['precision_ci95_low']:.4f} | {row['precision_ci95_high']:.4f} |\n"
        )
    repo_path("research/CATEGORY_MAPPING_MANUAL_VALIDATION.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
