from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import load_json, rel_path, repo_path, sha256_file, write_json


def main() -> None:
    out_dir = repo_path("results/phase_1d/zero_distance")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_graph = repo_path("results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context.npz")
    old_collapsed = repo_path("results/phase_1c/zero_distance/source_train_verified_duplicate_collapsed_graph.npz")
    new_collapsed = out_dir / "source_train_heuristic_candidate_duplicate_collapsed_graph.npz"
    if old_collapsed.exists() and not new_collapsed.exists():
        shutil.copy2(old_collapsed, new_collapsed)
    zero_phase1c = load_json("results/phase_1c/zero_distance_audit_manifest.json")
    raw_sha = sha256_file(raw_graph)
    collapsed_sha = sha256_file(new_collapsed)
    manifest = {
        "schema_version": "phase1d_zero_distance_variant_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "active_variants": {
            "raw_full_context_with_zero_edge_attributes": {
                "path": rel_path(raw_graph),
                "sha256": raw_sha,
                "edge_attr_fields": ["distance_m", "bearing_degrees", "is_zero_distance", "co_location_group_size"],
                "note": "This is the primary raw full-context graph; edge attributes exist but current MLP/GraphSAGE/CustomGATv2 do not consume them.",
            },
            "heuristic_candidate_duplicate_collapsed_graph": {
                "path": rel_path(new_collapsed),
                "sha256": collapsed_sha,
                "removed_nodes": zero_phase1c["graph_variants"]["verified_duplicate_collapsed_graph"].get("removed_nodes"),
                "note": "Renamed from the misleading Phase 1C verified_duplicate_collapsed_graph. This is heuristic only.",
            },
        },
        "deprecated_phase1c_variants": {
            "verified_duplicate_collapsed_graph": "deprecated_name_only; no human verification evidence",
            "raw_zero_attr_graph": "deprecated_duplicate; same SHA as raw_colocation_graph and not a distinct active ablation",
        },
        "active_variant_sha_unique": raw_sha != collapsed_sha,
        "edge_attribute_ablation_active": False,
        "edge_attribute_ablation_reason": "GraphSAGE and CustomGATv2 forward signatures accept edge_attr for compatibility but do not use edge_attr in message passing.",
        "policy": "Do not create verified_duplicate_collapsed_graph until human-reviewed duplicate decisions exist.",
    }
    write_json("results/phase_1d/zero_distance_variant_manifest.json", manifest)
    md = """# Phase 1D Zero-Distance Variant Repair

Phase 1C used the misleading name `verified_duplicate_collapsed_graph` for a
heuristic duplicate-collapse output. Phase 1D deprecates that name.

Active variants:

1. `raw_full_context_with_zero_edge_attributes`
2. `heuristic_candidate_duplicate_collapsed_graph`

No `verified_duplicate_collapsed_graph` is active because no human-reviewed
duplicate decision evidence exists yet.

The old `raw_zero_attr_graph` is also deprecated as a distinct variant because
it had the same SHA-256 as the raw graph. An edge-attribute ablation is not
active until a model actually consumes `edge_attr`.
"""
    repo_path("research/ZERO_DISTANCE_VARIANT_REPAIR.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
