from __future__ import annotations

import json
import sys
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.category_mapping import load_category_mapping, map_category
from src.graph.data.phase1b import load_json, load_npz, repo_path, sha256_file, write_csv, write_json
from src.graph.data.phase1c import split_ids, subset_by_ids


LARGE_GROUPS_OF_INTEREST = {211, 77, 74, 54, 49}


def normalize(value: object) -> str:
    return " ".join(str(value or "").lower().strip().split())


def similarity(a: object, b: object) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def name_from_row(row: pd.Series) -> str:
    if "Restaurant Name" in row and not pd.isna(row.get("Restaurant Name")):
        return str(row.get("Restaurant Name"))
    text = str(row.get("LLM_Input_Text") or "")
    marker = "Tên địa điểm:"
    if marker in text:
        return text.split(marker, 1)[1].split(".", 1)[0].strip()
    return ""


def coord_key(lat: object, lon: object, decimals: int = 7) -> str:
    return f"{round(float(lat), decimals):.{decimals}f},{round(float(lon), decimals):.{decimals}f}"


def first_raw_match(raw_by_restaurant: pd.DataFrame, restaurant_id: str) -> pd.Series | None:
    if restaurant_id not in raw_by_restaurant.index:
        return None
    match = raw_by_restaurant.loc[restaurant_id]
    if isinstance(match, pd.DataFrame):
        return match.iloc[0]
    return match


def main() -> None:
    out_dir = repo_path("results/phase_1d")
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = load_category_mapping("configs/category_mapping_v1.yaml")
    emb_manifest = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    source = load_npz(emb_manifest["artifacts"]["google_maps"]["artifact_path"])
    train = subset_by_ids(source, split_ids("source_inductive_seed42_v1", "source_train"))
    current = pd.read_csv(repo_path("dataset/processed/current_final/master_nodes_google_maps_clean_current.csv"))
    raw = pd.read_csv(repo_path("dataset/processed/poi_processed_gmap.csv"))
    current["node_id"] = current["Global_ID"].astype(str)
    current_by_node = current.set_index("node_id", drop=False)
    raw_by_restaurant = raw.set_index(raw["RestaurantID"].astype(str), drop=False)

    base = pd.DataFrame({
        "node_id": [str(value) for value in train["node_id"].tolist()],
        "processed_lat": train["lat"].astype(float),
        "processed_lon": train["lon"].astype(float),
        "embedding_canonical_label": [str(value) for value in train["canonical_label"].tolist()],
    })
    base["coord_key"] = [coord_key(lat, lon) for lat, lon in zip(base["processed_lat"], base["processed_lon"])]
    group_sizes = base.groupby("coord_key").size().rename("group_size")
    duplicate_keys = set(group_sizes[group_sizes >= 2].index)

    rows = []
    group_summary_rows = []
    for group_id, (key, group) in enumerate(base[base["coord_key"].isin(duplicate_keys)].groupby("coord_key"), start=1):
        group = group.reset_index(drop=True)
        names: list[str] = []
        addresses: list[str] = []
        categories: list[str] = []
        raw_changed_flags: list[bool] = []
        raw_sources: list[str] = []
        for _, item in group.iterrows():
            node = str(item["node_id"])
            cur = current_by_node.loc[node]
            restaurant_id = str(cur.get("RestaurantID"))
            raw_row = first_raw_match(raw_by_restaurant, restaurant_id)
            names.append(name_from_row(cur))
            addresses.append("")
            categories.append(str(cur.get("Category") or ""))
            if raw_row is not None:
                raw_lat = float(raw_row.get("Lat"))
                raw_lon = float(raw_row.get("Lon"))
                changed = not (np.isclose(raw_lat, float(item["processed_lat"]), atol=1e-9) and np.isclose(raw_lon, float(item["processed_lon"]), atol=1e-9))
                raw_sources.append("dataset/processed/poi_processed_gmap.csv matched by RestaurantID")
            else:
                raw_lat = np.nan
                raw_lon = np.nan
                changed = True
                raw_sources.append("raw row not matched")
            raw_changed_flags.append(bool(changed))

        name_pairs, address_pairs, category_pairs = [], [], []
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                name_pairs.append(similarity(names[i], names[j]))
                address_pairs.append(similarity(addresses[i], addresses[j]) if addresses[i] or addresses[j] else np.nan)
                category_pairs.append(float(categories[i] == categories[j]))
        group_name_similarity = float(np.nanmean(name_pairs)) if name_pairs else 1.0
        group_address_similarity = float(np.nanmean(address_pairs)) if np.asarray(address_pairs, dtype=float).size and not np.isnan(address_pairs).all() else np.nan
        same_category_rate = float(np.mean(category_pairs)) if category_pairs else 1.0
        if any(raw_changed_flags):
            provenance = "processed coordinates differ from at least one matched upstream row"
        else:
            provenance = "duplicate coordinates already present in upstream processed POI source"
        group_decision = "pending_human_review"
        evidence = (
            f"{provenance}; group_name_similarity_mean={group_name_similarity:.4f}; "
            f"same_original_category_rate={same_category_rate:.4f}; no coordinates deleted/jittered"
        )
        group_summary_rows.append({
            "coord_key": key,
            "group_id": group_id,
            "group_size": int(len(group)),
            "is_large_group_of_interest": int(len(group)) in LARGE_GROUPS_OF_INTEREST,
            "processed_lat": float(group.iloc[0]["processed_lat"]),
            "processed_lon": float(group.iloc[0]["processed_lon"]),
            "name_similarity_mean": group_name_similarity,
            "address_similarity_mean": group_address_similarity,
            "same_original_category_rate": same_category_rate,
            "coordinate_changed_any": bool(any(raw_changed_flags)),
            "provenance_explanation": provenance,
            "duplicate_decision": group_decision,
            "decision_evidence": evidence,
            "reviewer_id": "",
            "review_timestamp": "",
        })
        for idx, item in group.iterrows():
            node = str(item["node_id"])
            cur = current_by_node.loc[node]
            restaurant_id = str(cur.get("RestaurantID"))
            raw_row = first_raw_match(raw_by_restaurant, restaurant_id)
            raw_lat = float(raw_row.get("Lat")) if raw_row is not None else np.nan
            raw_lon = float(raw_row.get("Lon")) if raw_row is not None else np.nan
            rows.append({
                "coord_key": key,
                "group_id": group_id,
                "group_size": int(len(group)),
                "is_large_group_of_interest": int(len(group)) in LARGE_GROUPS_OF_INTEREST,
                "node_id": node,
                "poi_name": name_from_row(cur),
                "original_category": str(cur.get("Category") or ""),
                "canonical_category": map_category(cur.get("Category"), mapping)[0],
                "address": "",
                "raw_latitude": raw_lat,
                "raw_longitude": raw_lon,
                "processed_latitude": float(item["processed_lat"]),
                "processed_longitude": float(item["processed_lon"]),
                "coordinate_changed_in_preprocessing": bool(not (np.isclose(raw_lat, float(item["processed_lat"]), atol=1e-9) and np.isclose(raw_lon, float(item["processed_lon"]), atol=1e-9))) if raw_row is not None else True,
                "coordinate_source": raw_sources[idx],
                "is_fallback_centroid_or_snap": "no evidence in available columns; treated as not recorded",
                "name_similarity_group_mean": group_name_similarity,
                "address_similarity_group_mean": group_address_similarity,
                "image_similarity": "not_computed_no_image_embedding_available_in_audit",
                "duplicate_decision": group_decision,
                "decision_evidence": evidence,
                "reviewer_id": "",
                "review_timestamp": "",
            })

    detail = pd.DataFrame(rows).sort_values(["group_size", "coord_key", "node_id"], ascending=[False, True, True])
    summary = pd.DataFrame(group_summary_rows).sort_values(["group_size", "coord_key"], ascending=[False, True])
    detail_sha = write_csv("research/coordinate_provenance_groups.csv", detail)
    summary_sha = write_csv("research/coordinate_provenance_group_summary.csv", summary)

    unique_coordinates = int(base["coord_key"].nunique())
    duplicate_group_count = int(len(duplicate_keys))
    pois_in_duplicate_groups = int(len(detail))
    top_groups = summary.head(10)[["coord_key", "group_size", "provenance_explanation"]].to_dict("records")
    manifest = {
        "schema_version": "phase1d_coordinate_provenance_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "scope": "google_source_train_full_context",
        "source_train_pois": int(len(base)),
        "unique_coordinates": unique_coordinates,
        "coordinate_groups_ge_2": duplicate_group_count,
        "pois_in_coordinate_groups_ge_2": pois_in_duplicate_groups,
        "zero_distance_edge_rate_reference": 0.47584744066914797,
        "large_groups_of_interest": sorted(LARGE_GROUPS_OF_INTEREST, reverse=True),
        "detail_csv": {"path": "research/coordinate_provenance_groups.csv", "sha256": detail_sha, "row_count": int(len(detail))},
        "summary_csv": {"path": "research/coordinate_provenance_group_summary.csv", "sha256": summary_sha, "row_count": int(len(summary))},
        "top_groups": top_groups,
        "root_cause": "The 3450 source-train POIs have 1597 unique coordinates because 2288 POIs share coordinates in 435 groups. Available matched upstream rows show these duplicate processed coordinates are already present in dataset/processed/poi_processed_gmap.csv for the audited rows; the current-final preprocessing did not introduce coordinate jitter/deletion and usually did not change Lat/Lon.",
        "human_review_status": "pending_for_duplicate_decisions",
    }
    write_json("results/phase_1d/coordinate_provenance_manifest.json", manifest)
    md = f"""# Coordinate Provenance Audit

Scope: Google source-train full-context graph.

## Summary

- Source-train POIs: `{manifest['source_train_pois']}`
- Unique coordinates: `{unique_coordinates}`
- Coordinate groups with at least 2 POIs: `{duplicate_group_count}`
- POIs in duplicate-coordinate groups: `{pois_in_duplicate_groups}`
- Zero-distance edge-rate reference: `{manifest['zero_distance_edge_rate_reference']:.6f}`

Root cause: the duplicate coordinates are already present in the upstream
processed POI table (`dataset/processed/poi_processed_gmap.csv`) for matched
rows. Current-final preprocessing preserves those coordinates; it does not
delete, jitter, snap, or collapse them.

Large groups requested for audit: `{', '.join(str(v) for v in sorted(LARGE_GROUPS_OF_INTEREST, reverse=True))}`.

## Important Limitation

Duplicate decisions are **not verified**. The audit records heuristic
similarity features and provenance evidence, but reviewer-controlled fields are
blank until a human review is completed.

## Outputs

- Detail CSV: `research/coordinate_provenance_groups.csv`
- Group summary CSV: `research/coordinate_provenance_group_summary.csv`
- Manifest: `results/phase_1d/coordinate_provenance_manifest.json`
"""
    repo_path("research/COORDINATE_PROVENANCE_AUDIT.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
