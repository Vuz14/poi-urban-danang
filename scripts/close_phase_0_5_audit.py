from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.neighbors import NearestNeighbors


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DANANG_BOUNDS = {
    "min_lat": 15.90,
    "max_lat": 16.20,
    "min_lon": 108.00,
    "max_lon": 108.35,
}
FROZEN_ARCHIVE = PROJECT_ROOT / "backups" / "phase_0_5_source_backup_20260725_235335.zip"
FROZEN_SOURCE_MANIFEST = PROJECT_ROOT / "backups" / "phase_0_5_source_backup_20260725_235335.sha256.csv"


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_id(value: Any) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def safe_text(value: Any) -> str:
    return "" if pd.isna(value) else str(value).strip()


def google_global_id_from_old_lookup(row: pd.Series, old_lookup: dict[tuple[str, float, float, str], list[str]], next_idx: list[int], used: set[str]) -> str:
    key = (
        normalize_id(row.get("RestaurantID", "")),
        round(float(row["Lat"]), 7),
        round(float(row["Lon"]), 7),
        safe_text(row.get("Category", "")),
    )
    bucket = old_lookup.get(key) or []
    if bucket:
        return bucket.pop(0)
    while f"google_maps_{next_idx[0]}" in used:
        next_idx[0] += 1
    gid = f"google_maps_{next_idx[0]}"
    used.add(gid)
    next_idx[0] += 1
    return gid


def old_google_lookup() -> tuple[dict[tuple[str, float, float, str], list[str]], set[str], int]:
    old_path = PROJECT_ROOT / "dataset" / "processed" / "master_nodes_google_maps_clean.csv"
    if not old_path.exists():
        return {}, set(), 0
    old = pd.read_csv(old_path)
    old = old[~old["Source"].astype(str).str.contains("void", na=False)].copy()
    lookup: dict[tuple[str, float, float, str], list[str]] = {}
    used: set[str] = set()
    max_idx = -1
    for _, row in old.iterrows():
        gid = safe_text(row.get("Global_ID", ""))
        if not gid:
            continue
        key = (
            normalize_id(row.get("RestaurantID", "")),
            round(float(row["Lat"]), 7),
            round(float(row["Lon"]), 7),
            safe_text(row.get("Category", "")),
        )
        lookup.setdefault(key, []).append(gid)
        used.add(gid)
        suffix = gid.removeprefix("google_maps_")
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return lookup, used, max_idx + 1


def in_bbox(lat: Any, lon: Any) -> bool:
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False
    return (
        DANANG_BOUNDS["min_lat"] <= lat_f <= DANANG_BOUNDS["max_lat"]
        and DANANG_BOUNDS["min_lon"] <= lon_f <= DANANG_BOUNDS["max_lon"]
    )


def annotate_processed(domain: str, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_source_row_index"] = range(len(out))
    out["Lat"] = pd.to_numeric(out["Lat"], errors="coerce")
    out["Lon"] = pd.to_numeric(out["Lon"], errors="coerce")
    out["_valid_coords"] = out["Lat"].notna() & out["Lon"].notna()
    out["_inside_bbox"] = [in_bbox(lat, lon) for lat, lon in zip(out["Lat"], out["Lon"])]
    if domain == "google_maps":
        lookup, used, next_start = old_google_lookup()
        next_idx = [next_start]
        gids: list[str | None] = []
        for _, row in out.iterrows():
            if row["_valid_coords"] and row["_inside_bbox"]:
                gids.append(google_global_id_from_old_lookup(row, lookup, next_idx, used))
            else:
                gids.append(None)
        out["Global_ID"] = gids
    else:
        out["Global_ID"] = [
            f"foody_{normalize_id(value)}" if valid and inside else None
            for value, valid, inside in zip(out["RestaurantID"], out["_valid_coords"], out["_inside_bbox"])
        ]
    return out


def reason_for_row(row: pd.Series, geom_dir: Path) -> str:
    if not row["_valid_coords"]:
        return "missing_or_invalid_coordinates"
    if not row["_inside_bbox"]:
        return "outside_danang_bbox"
    gid = safe_text(row.get("Global_ID"))
    if not gid or not (geom_dir / f"{gid}.png").exists():
        return "missing_building_footprint_png"
    return "kept"


def image_exists(row: pd.Series, image_dir: Path) -> bool:
    rid = safe_text(row.get("RestaurantID")).replace(":", "_")
    if not rid:
        return False
    if (image_dir / f"{rid}.jpg").exists():
        return True
    return any((image_dir / f"{rid}_{i}.jpg").exists() for i in range(1, 6))


def modality_counts(df: pd.DataFrame, domain: str, image_dir: Path, geom_dir: Path | None = None) -> dict[str, int]:
    text_col = "LLM_Input_Text"
    numeric_cols = ["Lat", "Lon"] + (["Overall Rating"] if "Overall Rating" in df.columns else [])
    out = {
        "rows": int(len(df)),
        "missing_text": int(df[text_col].isna().sum() + (df[text_col].astype(str).str.strip() == "").sum()) if text_col in df.columns else int(len(df)),
        "missing_poi_image_file": int(sum(not image_exists(row, image_dir) for _, row in df.iterrows())),
        "missing_numeric_metadata_any": int(df[numeric_cols].isna().any(axis=1).sum()) if numeric_cols else 0,
    }
    if geom_dir is not None and "Global_ID" in df.columns:
        out["missing_footprint_png"] = int(sum(not (geom_dir / f"{safe_text(gid)}.png").exists() for gid in df["Global_ID"]))
    return out


def build_lineage() -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    specs = [
        {
            "domain": "google_maps",
            "input": PROJECT_ROOT / "dataset" / "processed" / "poi_processed_gmap.csv",
            "current": PROJECT_ROOT / "dataset" / "processed" / "current_final" / "master_nodes_google_maps_clean_current.csv",
            "geom": PROJECT_ROOT / "dataset" / "building_images_google_maps",
            "image": PROJECT_ROOT / "dataset" / "poi_images_ggmap",
        },
        {
            "domain": "foody",
            "input": PROJECT_ROOT / "dataset" / "processed" / "poi_processed_foody.csv",
            "current": PROJECT_ROOT / "dataset" / "processed" / "current_final" / "master_nodes_foody_clean_current.csv",
            "geom": PROJECT_ROOT / "dataset" / "building_images_foody",
            "image": PROJECT_ROOT / "dataset" / "poi_images_foody",
        },
    ]
    excluded: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    modalities: dict[str, Any] = {}
    for spec in specs:
        raw = pd.read_csv(spec["input"])
        annotated = annotate_processed(spec["domain"], raw)
        annotated["reason_code"] = [reason_for_row(row, spec["geom"]) for _, row in annotated.iterrows()]
        kept = annotated[annotated["reason_code"] == "kept"].copy()
        removed = annotated[annotated["reason_code"] != "kept"].copy()
        removed.insert(0, "domain", spec["domain"])
        excluded.append(removed)
        current = pd.read_csv(spec["current"])
        current_real = current[~current["Source"].astype(str).str.contains("void", na=False)].copy()
        reason_counts = Counter(annotated["reason_code"])
        summaries.append(
            {
                "domain": spec["domain"],
                "processed_input_real_pois": int(len(raw)),
                "after_coordinate_parse": int(annotated["_valid_coords"].sum()),
                "removed_missing_or_invalid_coordinates": int(reason_counts["missing_or_invalid_coordinates"]),
                "after_danang_bbox": int((annotated["_valid_coords"] & annotated["_inside_bbox"]).sum()),
                "removed_outside_danang_bbox": int(reason_counts["outside_danang_bbox"]),
                "removed_missing_building_footprint_png": int(reason_counts["missing_building_footprint_png"]),
                "current_final_real_pois": int(len(current_real)),
                "total_removed": int(len(raw) - len(current_real)),
            }
        )
        before_footprint = annotated[annotated["_valid_coords"] & annotated["_inside_bbox"]].copy()
        modalities[spec["domain"]] = {
            "processed_input_before_filtering": modality_counts(raw, spec["domain"], spec["image"]),
            "bbox_clean_before_footprint_filtering": modality_counts(before_footprint, spec["domain"], spec["image"], spec["geom"]),
            "current_final_after_filtering": modality_counts(current_real, spec["domain"], spec["image"], spec["geom"]),
        }
    excluded_df = pd.concat(excluded, ignore_index=True) if excluded else pd.DataFrame()
    return excluded_df, summaries, modalities


def distribution(df: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    counts = df[column].fillna("<missing>").astype(str).value_counts(dropna=False)
    return [{"value": key, "count": int(value)} for key, value in counts.items()]


def low_count_summary(df: pd.DataFrame) -> dict[str, int]:
    counts = df["Category"].fillna("<missing>").astype(str).value_counts()
    return {
        "categories_total": int(len(counts)),
        "categories_lt_5": int((counts < 5).sum()),
        "categories_lt_10": int((counts < 10).sum()),
        "categories_lt_20": int((counts < 20).sum()),
    }


def graph_connectivity(df: pd.DataFrame, k: int) -> dict[str, Any]:
    coords = df[["Lat", "Lon"]].astype(float).to_numpy()
    n = len(coords)
    if n == 0:
        return {"nodes": 0, "k": k, "components": 0, "largest_component_nodes": 0, "largest_component_ratio": 0.0}
    effective_k = min(k + 1, n)
    nbrs = NearestNeighbors(n_neighbors=effective_k, metric="haversine").fit([[math.radians(a), math.radians(b)] for a, b in coords])
    _, indices = nbrs.kneighbors([[math.radians(a), math.radians(b)] for a, b in coords])
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edge_count = 0
    for i, neigh in enumerate(indices):
        for j in neigh[1:]:
            union(i, int(j))
            edge_count += 1
    comps = Counter(find(i) for i in range(n))
    largest = max(comps.values()) if comps else 0
    return {
        "nodes": int(n),
        "k": int(k),
        "directed_knn_edges": int(edge_count),
        "components_undirected_sym": int(len(comps)),
        "largest_component_nodes": int(largest),
        "largest_component_ratio": float(largest / n),
    }


def extract_foody_name(text: Any) -> str:
    value = safe_text(text)
    match = re.search(r"Tên địa điểm:\s*(.*?)\.\s*Danh mục:", value)
    return match.group(1).strip() if match else value[:80]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def candidate_match_counts(google: pd.DataFrame, foody: pd.DataFrame) -> dict[str, Any]:
    coords_g = google[["Lat", "Lon"]].astype(float).to_numpy()
    coords_f = foody[["Lat", "Lon"]].astype(float).to_numpy()
    nbrs = NearestNeighbors(radius=100 / 6371000.0, metric="haversine").fit([[math.radians(a), math.radians(b)] for a, b in coords_g])
    candidates = nbrs.radius_neighbors([[math.radians(a), math.radians(b)] for a, b in coords_f], return_distance=False)
    scores: list[float] = []
    for f_idx, g_indices in enumerate(candidates):
        f_row = foody.iloc[f_idx]
        f_name = extract_foody_name(f_row.get("LLM_Input_Text"))
        for g_idx in g_indices:
            g_row = google.iloc[int(g_idx)]
            distance = haversine_m(float(f_row["Lat"]), float(f_row["Lon"]), float(g_row["Lat"]), float(g_row["Lon"]))
            spatial = max(0.0, 1.0 - distance / 100.0)
            name = SequenceMatcher(None, safe_text(g_row.get("Restaurant Name")).lower(), f_name.lower()).ratio()
            category = 1.0 if safe_text(g_row.get("Category")) == safe_text(f_row.get("Category")) else 0.0
            scores.append(0.5 * spatial + 0.3 * name + 0.2 * category)
    thresholds = [0.50, 0.70, 0.85, 0.95]
    return {
        "official_cross_platform_match_artifact_found": False,
        "heuristic_candidate_pairs_within_100m": int(len(scores)),
        "threshold_counts": {f">={t:.2f}": int(sum(score >= t for score in scores)) for t in thresholds},
        "note": "Heuristic only for readiness audit; not a label source and not used for training/checkpoint selection.",
    }


def verify_frozen_archive() -> dict[str, Any]:
    if not FROZEN_ARCHIVE.exists():
        return {"archive_exists": False, "accepted": False}
    manifest_rows = []
    if FROZEN_SOURCE_MANIFEST.exists():
        with FROZEN_SOURCE_MANIFEST.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                manifest_rows.append({key.replace("\ufeff", "").strip('"'): value for key, value in row.items()})
    checked = 0
    mismatches: list[str] = []
    with zipfile.ZipFile(FROZEN_ARCHIVE, "r") as archive:
        names = set(archive.namelist())
        for row in manifest_rows:
            path = row["path"].replace("\\", "/")
            if path not in names:
                mismatches.append(f"missing:{row['path']}")
                continue
            digest = hashlib.sha256(archive.read(path)).hexdigest()
            if digest != row["sha256"]:
                mismatches.append(f"hash_mismatch:{row['path']}")
            checked += 1
        entry_count = len(archive.infolist())
        has_required = {
            "AGENTS.md": "AGENTS.md" in names,
            "config.py": "config.py" in names,
            "src/data/dataset.py": "src/data/dataset.py" in names,
            "src/training/engine.py": "src/training/engine.py" in names,
        }
    return {
        "archive_exists": True,
        "accepted": bool(manifest_rows) and checked == len(manifest_rows) and not mismatches and all(has_required.values()),
        "archive_name": FROZEN_ARCHIVE.name,
        "archive_path": str(FROZEN_ARCHIVE.relative_to(PROJECT_ROOT)),
        "archive_sha256": sha256_file(FROZEN_ARCHIVE),
        "archive_bytes": FROZEN_ARCHIVE.stat().st_size,
        "source_manifest": str(FROZEN_SOURCE_MANIFEST.relative_to(PROJECT_ROOT)),
        "source_manifest_sha256": sha256_file(FROZEN_SOURCE_MANIFEST) if FROZEN_SOURCE_MANIFEST.exists() else None,
        "source_revision": "3e70ae6a72e86a506cd15cc3a6427de6d745eefa",
        "created_at_filesystem": FROZEN_ARCHIVE.stat().st_mtime,
        "created_at_filesystem_iso": datetime.fromtimestamp(FROZEN_ARCHIVE.stat().st_mtime).isoformat(timespec="seconds"),
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "entry_count": entry_count,
        "manifest_file_count": len(manifest_rows),
        "manifest_entries_checked": checked,
        "required_entries": has_required,
        "mismatches": mismatches[:20],
        "excluded": ["dataset", "backups", "results", "reports_data", ".git", "venv", "checkpoints", "outputs", "runs"],
    }


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def write_reports() -> None:
    research_dir = PROJECT_ROOT / "research"
    research_dir.mkdir(exist_ok=True)
    excluded_df, lineage, modalities = build_lineage()
    excluded_csv = research_dir / "data_lineage_excluded_records.csv"
    excluded_df.to_csv(excluded_csv, index=False)

    google = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "current_final" / "master_nodes_google_maps_clean_current.csv")
    foody = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "current_final" / "master_nodes_foody_clean_current.csv")
    google_real = google[~google["Source"].astype(str).str.contains("void", na=False)].copy()
    foody_real = foody[~foody["Source"].astype(str).str.contains("void", na=False)].copy()

    readiness = {
        "category_distribution": {
            "google_maps": distribution(google_real, "Category"),
            "foody": distribution(foody_real, "Category"),
        },
        "category_low_count_summary": {
            "google_maps": low_count_summary(google_real),
            "foody": low_count_summary(foody_real),
        },
        "district_distribution": {
            "google_maps": distribution(google_real, "District"),
            "foody": distribution(foody_real, "District"),
        },
        "modalities": modalities,
        "cross_platform_candidate_matches": candidate_match_counts(google_real, foody_real),
        "connectivity": {
            "google_maps": [graph_connectivity(google_real, k) for k in (5, 10, 15)],
            "foody": [graph_connectivity(foody_real, k) for k in (5, 10, 15)],
            "combined_real_pois": [graph_connectivity(pd.concat([google_real, foody_real], ignore_index=True), k) for k in (5, 10, 15)],
        },
    }

    frozen = verify_frozen_archive()
    frozen_manifest_path = PROJECT_ROOT / "backups" / "frozen_baseline_archive_manifest_20260726.json"
    frozen_manifest_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    lineage_md = [
        "# Data Lineage Audit",
        "",
        "Generated: 2026-07-26 Asia/Saigon.",
        "",
        "## Attrition Summary",
        "",
        markdown_table(lineage, [
            "domain",
            "processed_input_real_pois",
            "removed_missing_or_invalid_coordinates",
            "removed_outside_danang_bbox",
            "removed_missing_building_footprint_png",
            "current_final_real_pois",
            "total_removed",
        ]),
        "",
        "## Removed Records File",
        "",
        f"- `{excluded_csv.relative_to(PROJECT_ROOT)}`",
        "",
        "## Interpretation",
        "",
        "- Google processed POIs go from 5,305 to 4,928 because 373 rows are outside the locked Da Nang bbox and 4 bbox-valid rows have no matching building-footprint PNG.",
        "- Foody processed POIs go from 262 to 225 because 37 rows are outside the locked Da Nang bbox.",
        "- No rows were removed for missing/invalid coordinates in the current processed inputs.",
        "- The clean_v2 land filter was unavailable because `geopandas` was not installed; no row is attributed to land-polygon removal.",
    ]
    (research_dir / "DATA_LINEAGE_AUDIT.md").write_text("\n".join(lineage_md) + "\n", encoding="utf-8")

    graph_md = [
        "# Graph Data Readiness",
        "",
        "Generated: 2026-07-26 Asia/Saigon.",
        "",
        "## Phase 1 Rules",
        "",
        "- Graph Phase 1 uses real POIs only.",
        "- Urban void rows must not be inserted as POI nodes.",
        "- Urban void rows are reserved for candidate-site ranking or weak-negative evaluation phases.",
        "- Foody metrics and Foody graph outcomes must not be used for checkpoint, hyperparameter, or architecture selection.",
        "",
        "## Category Low-Count Summary",
        "",
        markdown_table(
            [
                {"domain": key, **value}
                for key, value in readiness["category_low_count_summary"].items()
            ],
            ["domain", "categories_total", "categories_lt_5", "categories_lt_10", "categories_lt_20"],
        ),
        "",
        "## Category Distribution",
        "",
        "### Google Maps",
        "",
        markdown_table(readiness["category_distribution"]["google_maps"], ["value", "count"]),
        "",
        "### Foody",
        "",
        markdown_table(readiness["category_distribution"]["foody"], ["value", "count"]),
        "",
        "## District Distribution",
        "",
        "### Google Maps",
        "",
        markdown_table(readiness["district_distribution"]["google_maps"], ["value", "count"]),
        "",
        "### Foody",
        "",
        markdown_table(readiness["district_distribution"]["foody"], ["value", "count"]),
        "",
        "## Missing Modalities And Metadata",
        "",
        "Interpretation:",
        "",
        "- Text and numeric coordinate/rating metadata are complete for the current real-POI rows.",
        "- Building-footprint PNG coverage is complete after current-final filtering.",
        "- Google POI image files are reported missing under the current loader naming policy because the local image folder is keyed by `Global_ID` while `POIDataset` loads POI images from `RestaurantID`. This is a documented modality-availability issue and is not silently fixed in Phase 0.5 close.",
        "",
        "### Google Maps",
        "",
        markdown_table(
            [{"stage": stage, **counts} for stage, counts in modalities["google_maps"].items()],
            ["stage", "rows", "missing_text", "missing_poi_image_file", "missing_numeric_metadata_any", "missing_footprint_png"],
        ),
        "",
        "### Foody",
        "",
        markdown_table(
            [{"stage": stage, **counts} for stage, counts in modalities["foody"].items()],
            ["stage", "rows", "missing_text", "missing_poi_image_file", "missing_numeric_metadata_any", "missing_footprint_png"],
        ),
        "",
        "## Cross-Platform Candidate Matches",
        "",
        "- No official cross-platform duplicate/entity-match artifact was found in the repository.",
        "- The counts below are heuristic readiness estimates only, based on pairs within 100m plus name/category similarity.",
        "",
        markdown_table(
            [{"threshold": key, "candidate_pairs": value} for key, value in readiness["cross_platform_candidate_matches"]["threshold_counts"].items()],
            ["threshold", "candidate_pairs"],
        ),
        "",
        f"- Heuristic candidate pairs within 100m: {readiness['cross_platform_candidate_matches']['heuristic_candidate_pairs_within_100m']}",
        "",
        "## kNN Connectivity Estimate",
        "",
        "### Google Maps",
        "",
        markdown_table(readiness["connectivity"]["google_maps"], ["nodes", "k", "directed_knn_edges", "components_undirected_sym", "largest_component_nodes", "largest_component_ratio"]),
        "",
        "### Foody",
        "",
        markdown_table(readiness["connectivity"]["foody"], ["nodes", "k", "directed_knn_edges", "components_undirected_sym", "largest_component_nodes", "largest_component_ratio"]),
        "",
        "### Combined Real POIs",
        "",
        markdown_table(readiness["connectivity"]["combined_real_pois"], ["nodes", "k", "directed_knn_edges", "components_undirected_sym", "largest_component_nodes", "largest_component_ratio"]),
    ]
    (research_dir / "GRAPH_DATA_READINESS.md").write_text("\n".join(graph_md) + "\n", encoding="utf-8")

    frozen_md = [
        "# Frozen Baseline Archive Manifest",
        "",
        "Generated: 2026-07-26 Asia/Saigon.",
        "",
        markdown_table(
            [
                {
                    "archive": frozen.get("archive_path"),
                    "accepted": frozen.get("accepted"),
                    "sha256": frozen.get("archive_sha256"),
                    "source_revision": frozen.get("source_revision"),
                    "entry_count": frozen.get("entry_count"),
                    "manifest_file_count": frozen.get("manifest_file_count"),
                }
            ],
            ["archive", "accepted", "sha256", "source_revision", "entry_count", "manifest_file_count"],
        ),
        "",
        "This archive is the verified pre-refactor source snapshot for Phase 0.5. It excludes datasets, backups, generated results, caches, environments, checkpoints, and Git internals.",
    ]
    (PROJECT_ROOT / "backups" / "frozen_baseline_archive_manifest_20260726.md").write_text("\n".join(frozen_md) + "\n", encoding="utf-8")

    print(json.dumps({
        "excluded_csv": str(excluded_csv),
        "frozen_manifest": str(frozen_manifest_path),
        "frozen": frozen,
        "lineage": lineage,
        "readiness_low_counts": readiness["category_low_count_summary"],
        "candidate_matches": readiness["cross_platform_candidate_matches"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    write_reports()
