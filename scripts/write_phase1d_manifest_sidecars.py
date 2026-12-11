from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.manifest_hashing import load_json, sha256_file, strip_self_hash_fields, write_json, write_sha256_sidecar


MANIFEST_PATHS = [
    "results/phase_1b/embedding_tracks/legacy/embedding_manifest.json",
    "results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json",
    "results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json",
    "results/phase_1b/label_sets/primary_4class_v1/label_set_manifest.json",
    "results/phase_1b/label_sets/exploratory_shared8_v1/label_set_manifest.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/graph_build_manifest.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_validation_full_context_manifest.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_heldout_test_full_context_manifest.json",
    "results/phase_1c/graphs/full_context_canonical_image_k10_v1/foody_report_only_full_context_manifest.json",
    "results/phase_1c/source_snapshot/source_snapshot_manifest.json",
    "results/phase_1c/validation/canonical_image_full_context_seed42_v2/phase1c_validation_results.json",
    "results/phase_1d/category_review_sheet_manifest.json",
    "results/phase_1d/coordinate_provenance_manifest.json",
    "results/phase_1d/zero_distance_variant_manifest.json",
    "results/phase_1d/induction_variants/induction_variant_manifest.json",
    "results/phase_1d/induction_variants/train_reference_inductive/source_validation_train_reference_manifest.json",
    "results/phase_1d/induction_variants/train_reference_inductive/source_heldout_test_train_reference_manifest.json",
    "results/phase_1d/convergence/source_only_seed42_max100_patience10/phase1d_convergence_audit_results.json",
    "results/phase_1d/phase1d_artifact_verification.json",
    "human_review/category_review_manifest.json",
    "human_review/coordinate_review_manifest.json",
    "results/phase_1d_close/category_review_manifest.json",
    "results/phase_1d_close/coordinate_review_manifest.json",
    "results/phase_1d_close/human_review_packet_manifest.json",
    "results/phase_1d_close/source_snapshot/source_snapshot_manifest.json",
]


def maybe_path(path: str) -> Path | None:
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else None


def update_known_references(payload: dict, hashes: dict[str, str]) -> dict:
    split_path = "results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json"
    source_graph_path = "results/phase_1c/graphs/full_context_canonical_image_k10_v1/source_train_full_context_manifest.json"
    config_path = "configs/graph_phase1_official.yaml"
    config_hash = sha256_file(PROJECT_ROOT / config_path)
    if payload.get("schema_version") != "phase1c_validation_results_v1" and payload.get("config", {}).get("path") == config_path:
        payload["config"]["sha256"] = config_hash
    if "split_manifest" in payload and isinstance(payload["split_manifest"], dict):
        if payload["split_manifest"].get("path") == split_path:
            payload["split_manifest"]["sha256"] = hashes.get(split_path, payload["split_manifest"].get("sha256"))
    if payload.get("schema_version") == "phase1b_label_set_manifest_v1":
        if payload.get("split_manifest", {}).get("path") == split_path:
            payload["split_manifest"]["sha256"] = hashes.get(split_path, payload["split_manifest"].get("sha256"))
    if payload.get("schema_version") == "phase1c_validation_results_v1":
        payload["split_sha256"] = hashes.get(split_path, payload.get("split_sha256"))
        if payload.get("graph_manifest", {}).get("path") == source_graph_path:
            payload["graph_manifest"]["sha256"] = hashes.get(source_graph_path, payload["graph_manifest"].get("sha256"))
    if payload.get("schema_version") == "phase1c_full_context_graph_build_summary_v1":
        graphs = payload.get("graphs", {})
        for graph in graphs.values():
            if isinstance(graph, dict) and graph.get("split_manifest", {}).get("path") == split_path:
                graph["split_manifest"]["sha256"] = hashes.get(split_path, graph["split_manifest"].get("sha256"))
            if isinstance(graph, dict) and graph.get("config", {}).get("path") == config_path:
                graph["config"]["sha256"] = config_hash
    return payload


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "phase_1d" / "manifest_hashing"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [path for item in MANIFEST_PATHS if (path := maybe_path(item))]
    stale_records = []

    # Pass 1: remove stale embedded self-hash fields.
    for path in paths:
        payload = load_json(path)
        stripped, removed = strip_self_hash_fields(payload)
        if removed:
            stale_records.append({
                "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "removed_fields": removed,
            })
            write_json(path, stripped)

    # Pass 2: write sidecars and collect current hashes.
    current_hashes = {
        str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"): write_sha256_sidecar(path)
        for path in paths
    }

    # Pass 3: update cross-manifest references affected by sidecar migration.
    changed_refs = []
    for path in paths:
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        payload = load_json(path)
        before = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        payload = update_known_references(payload, current_hashes)
        after = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if before != after:
            write_json(path, payload)
            current_hashes[rel] = write_sha256_sidecar(path)
            changed_refs.append(rel)

    # Pass 4: if graph manifests changed, refresh validation references once more.
    for path in paths:
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        payload = load_json(path)
        before = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        payload = update_known_references(payload, current_hashes)
        after = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if before != after:
            write_json(path, payload)
            current_hashes[rel] = write_sha256_sidecar(path)
            changed_refs.append(rel)

    manifest = {
        "schema_version": "phase1d_manifest_hash_migration_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "hash_policy": "json_file_sha256_stored_in_adjacent_dot_sha256_sidecar; no embedded self-hash fields",
        "managed_manifest_count": len(paths),
        "managed_manifests": [
            {
                "path": rel,
                "sha256": digest,
                "sidecar": f"{rel}.sha256",
            }
            for rel, digest in sorted(current_hashes.items())
        ],
        "stale_embedded_hash_fields_removed": stale_records,
        "cross_manifest_references_refreshed": sorted(set(changed_refs)),
    }
    write_json(out_dir / "manifest_hash_migration_manifest.json", manifest)
    write_sha256_sidecar(out_dir / "manifest_hash_migration_manifest.json")
    md = """# Manifest Hash Migration

Phase 1D replaces embedded self-hash fields such as `manifest_sha256` with
adjacent `.sha256` sidecars.

Why: embedding a whole-file hash inside the same JSON file makes the hash stale
as soon as the field is written. Some Phase 1B/1C manifests therefore contained
stale self-hash values.

Policy:

- JSON manifests no longer store their own whole-file hash.
- The whole-file SHA-256 is written to `artifact_manifest.json.sha256`.
- Binary artifact hashes remain inside manifests when they refer to separate
  files, for example `.npz` graph or embedding artifacts.
- Cross-manifest references affected by this migration are refreshed.

Migration manifest:
`results/phase_1d/manifest_hashing/manifest_hash_migration_manifest.json`.
"""
    (PROJECT_ROOT / "research" / "MANIFEST_HASH_MIGRATION.md").write_text(md, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
