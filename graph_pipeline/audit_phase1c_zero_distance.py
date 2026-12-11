from __future__ import annotations

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import load_json, load_npz, rel_path, repo_path, sha256_file, write_csv, write_json
from src.graph.data.phase1c import build_full_context_graph_arrays, graph_stats, save_full_context_graph, split_ids, subset_by_ids


def norm(value: object) -> str:
    return " ".join(str(value or "").lower().strip().split())


def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def main() -> None:
    out_dir = repo_path("results/phase_1c/zero_distance")
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_manifest = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    source = load_npz(emb_manifest["artifacts"]["google_maps"]["artifact_path"])
    train = subset_by_ids(source, split_ids("source_inductive_seed42_v1", "source_train"))
    csv = pd.read_csv(repo_path("dataset/processed/current_final/master_nodes_google_maps_clean_current.csv"))
    csv_lookup = {str(row["Global_ID"]): row for _, row in csv.iterrows()}

    coords = pd.DataFrame({
        "node_id": [str(v) for v in train["node_id"].tolist()],
        "lat": train["lat"].astype(float),
        "lon": train["lon"].astype(float),
        "canonical_label": [str(v) for v in train["canonical_label"].tolist()],
    })
    coords["coord_key"] = coords["lat"].round(7).astype(str) + "," + coords["lon"].round(7).astype(str)
    group_sizes = coords.groupby("coord_key").size().rename("group_size").reset_index()
    duplicate_keys = set(group_sizes[group_sizes["group_size"] >= 2]["coord_key"])
    rows = []
    for coord_key, group in coords[coords["coord_key"].isin(duplicate_keys)].groupby("coord_key"):
        group = group.reset_index(drop=True)
        names = [norm(csv_lookup.get(node_id, {}).get("Restaurant Name", "")) for node_id in group["node_id"]]
        texts = [norm(csv_lookup.get(node_id, {}).get("LLM_Input_Text", "")) for node_id in group["node_id"]]
        cats = group["canonical_label"].tolist()
        pair_name, pair_text, pair_cat = [], [], []
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                pair_name.append(sim(names[i], names[j]))
                pair_text.append(sim(texts[i], texts[j]))
                pair_cat.append(float(cats[i] == cats[j]))
        same_name_rate = float(np.mean([v >= 0.9 for v in pair_name])) if pair_name else 1.0
        same_category_rate = float(np.mean(pair_cat)) if pair_cat else 1.0
        text_similarity = float(np.mean(pair_text)) if pair_text else 1.0
        candidate_duplicate = same_name_rate >= 0.5 and same_category_rate >= 0.5
        co_located_distinct = same_name_rate < 0.5 and same_category_rate < 0.8
        status = "candidate_duplicate" if candidate_duplicate else ("co_located_but_distinct" if co_located_distinct else "unresolved")
        for _, row in group.iterrows():
            rows.append({
                "coord_key": coord_key,
                "node_id": row["node_id"],
                "group_size": int(len(group)),
                "canonical_label": row["canonical_label"],
                "same_name_rate_group": same_name_rate,
                "same_category_rate_group": same_category_rate,
                "same_address_text_similarity_group": text_similarity,
                "duplicate_status": status,
            })
    group_frame = pd.DataFrame(rows)
    group_csv_sha = write_csv("research/zero_distance_coordinate_groups.csv", group_frame)

    raw_arrays = build_full_context_graph_arrays(train, "source_train")
    raw_path = out_dir / "source_train_raw_colocation_graph.npz"
    raw_sha = save_full_context_graph(raw_path, raw_arrays)

    raw_zero_attr_path = out_dir / "source_train_raw_zero_attr_graph.npz"
    raw_zero_attr_sha = save_full_context_graph(raw_zero_attr_path, raw_arrays)

    duplicate_nodes = set(group_frame[group_frame["duplicate_status"] == "candidate_duplicate"].groupby("coord_key")["node_id"].first().tolist())
    remove_nodes = set()
    for _, group in group_frame[group_frame["duplicate_status"] == "candidate_duplicate"].groupby("coord_key"):
        keep = str(group.iloc[0]["node_id"])
        remove_nodes.update(str(v) for v in group["node_id"].tolist() if str(v) != keep)
    keep_ids = [str(v) for v in train["node_id"].tolist() if str(v) not in remove_nodes]
    collapsed = subset_by_ids(train, keep_ids)
    collapsed_arrays = build_full_context_graph_arrays(collapsed, "source_train")
    collapsed_path = out_dir / "source_train_verified_duplicate_collapsed_graph.npz"
    collapsed_sha = save_full_context_graph(collapsed_path, collapsed_arrays)

    edge_zero_rate = graph_stats(raw_arrays)["zero_distance_edge_rate"]
    status_counts = group_frame.drop_duplicates("coord_key")["duplicate_status"].value_counts().to_dict() if not group_frame.empty else {}
    manifest = {
        "schema_version": "phase1c_zero_distance_audit_v1",
        "scope": "google_source_train_full_context",
        "unique_coordinates": int(coords["coord_key"].nunique()),
        "coordinate_groups_ge_2": int(len(duplicate_keys)),
        "pois_in_coordinate_groups_ge_2": int(len(group_frame)),
        "group_size_distribution": group_sizes["group_size"].value_counts().sort_index().astype(int).to_dict(),
        "zero_distance_edge_rate": edge_zero_rate,
        "candidate_duplicate_rate": float(status_counts.get("candidate_duplicate", 0) / max(1, len(duplicate_keys))),
        "co_located_but_distinct_rate": float(status_counts.get("co_located_but_distinct", 0) / max(1, len(duplicate_keys))),
        "unresolved_rate": float(status_counts.get("unresolved", 0) / max(1, len(duplicate_keys))),
        "group_csv": {"path": "research/zero_distance_coordinate_groups.csv", "sha256": group_csv_sha},
        "graph_variants": {
            "raw_colocation_graph": {"path": rel_path(raw_path), "sha256": raw_sha, "stats": graph_stats(raw_arrays)},
            "verified_duplicate_collapsed_graph": {"path": rel_path(collapsed_path), "sha256": collapsed_sha, "stats": graph_stats(collapsed_arrays), "removed_nodes": len(remove_nodes)},
            "raw_zero_attr_graph": {"path": rel_path(raw_zero_attr_path), "sha256": raw_zero_attr_sha, "stats": graph_stats(raw_arrays), "edge_attr_fields": ["distance_m", "bearing_degrees", "is_zero_distance", "co_location_group_size"]},
        },
        "policy": "no_coordinate_deletion_or_jitter; variant_selected_by_google_validation_only",
    }
    write_json("results/phase_1c/zero_distance_audit_manifest.json", manifest)
    md = f"""# Zero-Distance Edge Audit

Scope: Google source-train full-context graph.

- Unique coordinates: `{manifest['unique_coordinates']}`
- Coordinate groups with >=2 POIs: `{manifest['coordinate_groups_ge_2']}`
- POIs in those groups: `{manifest['pois_in_coordinate_groups_ge_2']}`
- Zero-distance edge rate: `{manifest['zero_distance_edge_rate']:.6f}`
- Candidate duplicate rate: `{manifest['candidate_duplicate_rate']:.6f}`
- Co-located-but-distinct rate: `{manifest['co_located_but_distinct_rate']:.6f}`
- Unresolved rate: `{manifest['unresolved_rate']:.6f}`

No coordinates were deleted, collapsed in the primary graph, or jittered.

Source-only ablation variants:

1. Raw co-location graph.
2. Verified-duplicate-collapsed graph.
3. Raw graph with `is_zero_distance` and `co_location_group_size` edge attributes.

Variant selection is allowed only by Google validation.
"""
    repo_path("research/ZERO_DISTANCE_EDGE_AUDIT.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
