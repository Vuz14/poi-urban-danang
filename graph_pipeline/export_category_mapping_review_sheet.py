from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.category_mapping import load_category_mapping, map_category
from src.graph.data.phase1b import PRIMARY_4_CLASSES, repo_path, sha256_file, write_csv, write_json


RISK_KEYWORDS = ["mi", "com", "store", "fast", "cua hang"]
SAMPLING_SEED = 20260726
REVIEW_COLUMNS = [
    "reviewer_canonical_label",
    "error_type",
    "reviewer_id",
    "reviewed_at",
    "notes",
]


def normalize(value: object) -> str:
    return " ".join(str(value or "").lower().strip().split())


def node_id(row: pd.Series, domain: str) -> str:
    if domain == "google_maps":
        return str(row.get("Global_ID"))
    return str(row.get("Global_ID") or f"foody_{row.get('RestaurantID')}")


def name_from_row(row: pd.Series) -> str:
    if "Restaurant Name" in row:
        return str(row.get("Restaurant Name") or "")
    text = str(row.get("LLM_Input_Text") or "")
    marker = "Tên địa điểm:"
    if marker in text:
        return text.split(marker, 1)[1].split(".", 1)[0].strip()
    return ""


def risk_hits(category: str) -> str:
    text = normalize(category)
    return ",".join(keyword for keyword in RISK_KEYWORDS if keyword in text)


def stable_diverse_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame.copy()
    rng = np.random.default_rng(seed)
    categories = sorted(frame["original_category"].astype(str).unique().tolist())
    chosen_indices: list[int] = []
    for category in categories:
        part = frame[frame["original_category"].astype(str) == category]
        chosen_indices.append(int(part.sample(n=1, random_state=int(rng.integers(0, 2**31 - 1))).index[0]))
        if len(chosen_indices) >= n:
            break
    remaining = frame.drop(index=chosen_indices, errors="ignore")
    need = n - len(chosen_indices)
    if need > 0 and not remaining.empty:
        extra = remaining.sample(n=min(need, len(remaining)), random_state=seed)
        chosen_indices.extend(int(idx) for idx in extra.index.tolist())
    sampled = frame.loc[chosen_indices].drop_duplicates().copy()
    return sampled


def prepare_domain(path: str, domain: str, mapping: dict) -> pd.DataFrame:
    frame = pd.read_csv(repo_path(path))
    frame = frame[frame["Source"].astype(str).str.lower().eq(domain) | (domain == "foody")].copy() if "Source" in frame else frame.copy()
    frame["domain"] = domain
    frame["node_id"] = frame.apply(lambda row: node_id(row, domain), axis=1)
    frame["poi_name"] = frame.apply(name_from_row, axis=1)
    frame["original_category"] = frame["Category"].astype(str)
    frame["normalized_category"] = frame["original_category"].map(normalize)
    frame["automatic_canonical_label"] = frame["original_category"].map(lambda value: map_category(value, mapping)[0])
    frame["risk_keywords"] = frame["original_category"].map(risk_hits)
    frame["is_primary_class"] = frame["automatic_canonical_label"].isin(PRIMARY_4_CLASSES)
    frame["source_file"] = path
    frame["address"] = ""
    return frame


def select_review_rows(google: pd.DataFrame, foody: pd.DataFrame) -> pd.DataFrame:
    rows = []
    google_primary = google[google["is_primary_class"]].copy()
    for idx, label in enumerate(PRIMARY_4_CLASSES):
        part = google_primary[google_primary["automatic_canonical_label"] == label].copy()
        rows.append(stable_diverse_sample(part, 60, SAMPLING_SEED + idx).assign(sampling_reason="google_primary_stratified_random_diverse"))
    foody_primary = foody[foody["is_primary_class"]].copy()
    rows.append(foody_primary.assign(sampling_reason="foody_primary_all"))
    risk = pd.concat([google, foody], ignore_index=True)
    risk = risk[risk["risk_keywords"].astype(bool)].copy()
    rows.append(stable_diverse_sample(risk, 160, SAMPLING_SEED + 100).assign(sampling_reason="risk_keyword_oversample_random_diverse"))
    sampled = pd.concat(rows, ignore_index=True).drop_duplicates(["domain", "node_id"]).reset_index(drop=True)
    for column in REVIEW_COLUMNS:
        sampled[column] = ""
    return sampled


def main() -> None:
    mapping = load_category_mapping("configs/category_mapping_v1.yaml")
    google = prepare_domain("dataset/processed/current_final/master_nodes_google_maps_clean_current.csv", "google_maps", mapping)
    foody = prepare_domain("dataset/processed/current_final/master_nodes_foody_clean_current.csv", "foody", mapping)
    sheet = select_review_rows(google, foody)
    out = sheet[
        [
            "node_id",
            "domain",
            "source_file",
            "poi_name",
            "original_category",
            "normalized_category",
            "automatic_canonical_label",
            "is_primary_class",
            "risk_keywords",
            "sampling_reason",
            "address",
            "Lat",
            "Lon",
            *REVIEW_COLUMNS,
        ]
    ]
    human_review_dir = repo_path("human_review")
    human_review_dir.mkdir(parents=True, exist_ok=True)
    sheet_sha = write_csv("human_review/category_mapping_review_sheet.csv", out)
    manifest = {
        "schema_version": "phase1d_close_category_review_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "pending_human_review",
        "auto_generated_reviewer_fields": False,
        "sampling_seed": SAMPLING_SEED,
        "review_sheet": {
            "path": "human_review/category_mapping_review_sheet.csv",
            "sha256": sheet_sha,
            "row_count": int(len(out)),
        },
        "sampling": {
            "google_primary_stratified_rows": int((out["sampling_reason"] == "google_primary_stratified_random_diverse").sum()),
            "foody_primary_rows": int((out["sampling_reason"] == "foody_primary_all").sum()),
            "risk_keywords_oversampled": RISK_KEYWORDS,
            "risk_oversample_rows_after_dedup": int((out["sampling_reason"] == "risk_keyword_oversample_random_diverse").sum()),
            "dedupe_keys": ["domain", "node_id"],
            "method": "deterministic_stratified_random_with_original_category_diversity",
        },
        "mapping": {
            "path": "configs/category_mapping_v1.yaml",
            "sha256": sha256_file(repo_path("configs/category_mapping_v1.yaml")),
        },
        "policy": "reviewer fields intentionally blank; do not call this manual validation until completed by a human",
    }
    write_json("human_review/category_review_manifest.json", manifest)
    write_json("results/phase_1d_close/category_review_manifest.json", manifest)
    instructions = """# Category Review Instructions

Fill this sheet by human review only. Do not use a script to copy automatic
labels into reviewer fields.

Required reviewer fields:

- `reviewer_canonical_label`: one canonical taxonomy label from
  `configs/category_mapping_v1.yaml`.
- `reviewer_id`: stable human reviewer identifier.
- `reviewed_at`: review timestamp, ISO-like date/time preferred.

Conditional fields:

- `error_type`: required when `reviewer_canonical_label` differs from
  `automatic_canonical_label`.
- `notes`: required when `reviewer_canonical_label` differs from
  `automatic_canonical_label`; optional for correct rows.

Do not fill a `correct` column. The summary script computes correctness from
`reviewer_canonical_label == automatic_canonical_label`.
"""
    (human_review_dir / "CATEGORY_REVIEW_INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")
    md = """# Category Mapping Human Validation

Status: `PENDING_HUMAN_REVIEW`.

Phase 1C's previous `CATEGORY_MAPPING_MANUAL_VALIDATION.md` is deprecated as
validation evidence because reviewer labels were auto-copied from automatic
labels.

The Phase 1D review sheet is intentionally blank in all reviewer-controlled
columns:

- `reviewer_canonical_label`
- `error_type`
- `reviewer_id`
- `reviewed_at`
- `notes`

Review sheet:
`human_review/category_mapping_review_sheet.csv`.

After a human reviewer completes it, run:

```bash
python graph_pipeline/summarize_completed_category_review.py
```

Official five-seed Phase 1 remains NO-GO until the completed review summary
passes semantic validation.
"""
    repo_path("research/CATEGORY_MAPPING_HUMAN_VALIDATION.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
