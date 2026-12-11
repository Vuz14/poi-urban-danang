from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import (
    EXPLORATORY_SHARED_8_CLASSES,
    PRIMARY_4_CLASSES,
    git_revision,
    load_json,
    load_npz,
    rel_path,
    repo_path,
    sha256_file,
    stable_three_way_split,
    write_csv,
    write_json,
    write_lines,
)

CONFIG_PATH = "configs/graph_phase1b.yaml"
MAPPING_PATH = "configs/category_mapping_v1.yaml"
SOURCE_CSV = "dataset/processed/current_final/master_nodes_google_maps_clean_current.csv"
TARGET_CSV = "dataset/processed/current_final/master_nodes_foody_clean_current.csv"
LEGACY_MANIFEST = "results/phase_1a/v4_embeddings_legacy_20260726_phase1a_b/embedding_manifest.json"
CANONICAL_MANIFEST = "results/phase_1a/v4_embeddings_canonical_20260726_phase1a_b/embedding_manifest.json"


def enrich_embedding_manifest(track: str, source_manifest_path: str, out_path: Path) -> dict:
    base = load_json(source_manifest_path)
    source_art = load_npz(base["artifacts"]["google_maps"]["path"])
    target_art = load_npz(base["artifacts"]["foody"]["path"])
    artifact_payload = {}
    for domain, artifact in [("google_maps", source_art), ("foody", target_art)]:
        path = base["artifacts"][domain]["path"]
        artifact_payload[domain] = {
            "artifact_path": rel_path(path),
            "artifact_sha256": sha256_file(repo_path(path)),
            "node_count": int(len(artifact["node_id"])),
            "node_id_field": "node_id",
            "source_csv_node_id_field": "Global_ID" if domain == "google_maps" else "RestaurantID",
            "canonical_label_field": "canonical_label",
            "modality_mask_fields": ["poi_image_available", "text_available", "geom_image_available"],
            "poi_image_available_count": int(artifact["poi_image_available"].sum()),
            "embedding_dimension": int(artifact["embedding"].shape[1]),
        }
    payload = {
        "schema_version": "phase1b_embedding_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "embedding_track": track,
        "track_policy": "old_paper_reproduction" if track == "legacy" else "primary_new_scientific_track",
        "source_manifest": rel_path(source_manifest_path),
        "input_csvs": {
            "google_maps": {"path": rel_path(SOURCE_CSV), "sha256": sha256_file(repo_path(SOURCE_CSV))},
            "foody": {"path": rel_path(TARGET_CSV), "sha256": sha256_file(repo_path(TARGET_CSV))},
        },
        "checkpoint": {
            "path": rel_path(base["checkpoint"]),
            "sha256": sha256_file(repo_path(base["checkpoint"])),
            "selection_policy": "google_source_validation_only",
        },
        "image_lookup_mode": base["image_lookup_mode"],
        "category_mapping": {"path": rel_path(base["mapping"]), "sha256": sha256_file(repo_path(base["mapping"]))},
        "code_revision": git_revision(),
        "feature_normalization_policy": "embedding_artifact_not_renormalized; downstream standard_scaler_fit_source_train_only",
        "artifacts": artifact_payload,
        "foody_policy": "report_only_not_used_for_track_selection",
        "no_track_mixing": True,
    }
    payload["manifest_sha256"] = write_json(out_path, payload)
    write_json(out_path, payload)
    return payload


def write_split(canonical_manifest: dict, split_id: str) -> dict:
    source_art = load_npz(canonical_manifest["artifacts"]["google_maps"]["artifact_path"])
    split_dir = repo_path(f"results/phase_1b/splits/{split_id}")
    split = stable_three_way_split(
        [str(v) for v in source_art["node_id"].tolist()],
        [str(v) for v in source_art["canonical_label"].tolist()],
        seed=42,
        val_fraction=0.15,
        test_fraction=0.15,
    )
    file_hashes = {
        "train_node_ids": {
            "path": rel_path(split_dir / "train_node_ids.txt"),
            "sha256": write_lines(split_dir / "train_node_ids.txt", split["train"]),
            "count": len(split["train"]),
        },
        "validation_node_ids": {
            "path": rel_path(split_dir / "validation_node_ids.txt"),
            "sha256": write_lines(split_dir / "validation_node_ids.txt", split["validation"]),
            "count": len(split["validation"]),
        },
        "heldout_source_test_node_ids": {
            "path": rel_path(split_dir / "heldout_source_test_node_ids.txt"),
            "sha256": write_lines(split_dir / "heldout_source_test_node_ids.txt", split["heldout_source_test"]),
            "count": len(split["heldout_source_test"]),
        },
    }
    payload = {
        "schema_version": "phase1b_source_split_manifest_v1",
        "split_id": split_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_domain": "google_maps",
        "target_domain_excluded": "foody",
        "seed": 42,
        "stratification_policy": "google_source_canonical_label_stratified_70_15_15",
        "input_csv": {"path": rel_path(SOURCE_CSV), "sha256": sha256_file(repo_path(SOURCE_CSV))},
        "category_mapping": {"path": rel_path(MAPPING_PATH), "sha256": sha256_file(repo_path(MAPPING_PATH))},
        "embedding_track_reference": canonical_manifest["embedding_track"],
        "node_id_field": "node_id",
        "splits": file_hashes,
        "foody_in_split": False,
    }
    payload["manifest_sha256"] = write_json(split_dir / "split_manifest.json", payload)
    write_json(split_dir / "split_manifest.json", payload)
    return payload


def label_manifest(
    label_set_id: str,
    classes: list[str],
    canonical_manifest: dict,
    split_manifest: dict,
) -> dict:
    out_dir = repo_path(f"results/phase_1b/label_sets/{label_set_id}")
    source_art = load_npz(canonical_manifest["artifacts"]["google_maps"]["artifact_path"])
    target_art = load_npz(canonical_manifest["artifacts"]["foody"]["artifact_path"])
    split_lists = {}
    split_dir = repo_path(f"results/phase_1b/splits/{split_manifest['split_id']}")
    for split_name, filename in [
        ("train", "train_node_ids.txt"),
        ("validation", "validation_node_ids.txt"),
        ("heldout_source_test", "heldout_source_test_node_ids.txt"),
    ]:
        split_lists[split_name] = (split_dir / filename).read_text(encoding="utf-8").splitlines()

    rows = []
    supports: dict[str, dict[str, int]] = {"google_maps": {}, "foody": {}}

    def emit(domain: str, artifact: dict, split_name: str, allowed_ids: set[str] | None) -> None:
        for node_id, label in zip(artifact["node_id"].tolist(), artifact["canonical_label"].tolist()):
            node_id = str(node_id)
            label = str(label)
            if allowed_ids is not None and node_id not in allowed_ids:
                continue
            keep = label in classes
            reason = "kept" if keep else ("other_unmapped" if label == "other_unmapped" else "class_not_in_label_set")
            rows.append({"domain": domain, "split": split_name, "node_id": node_id, "canonical_label": label, "keep": keep, "reason_code": reason})
            if keep:
                supports.setdefault(domain, {}).setdefault(split_name, {})
                supports[domain][split_name][label] = supports[domain][split_name].get(label, 0) + 1

    for split_name, ids in split_lists.items():
        emit("google_maps", source_art, split_name, set(ids))
    emit("foody", target_art, "target_report_only", None)

    frame = pd.DataFrame(rows)
    csv_sha = write_csv(out_dir / "node_membership.csv", frame)
    payload = {
        "schema_version": "phase1b_label_set_manifest_v1",
        "label_set_id": label_set_id,
        "classes": classes,
        "policy": "zero_shot_shared_labels_only" if len(classes) == 4 else "exploratory_shared_foody_present_labels",
        "membership_csv": {"path": rel_path(out_dir / "node_membership.csv"), "sha256": csv_sha},
        "category_mapping": {"path": rel_path(MAPPING_PATH), "sha256": sha256_file(repo_path(MAPPING_PATH))},
        "split_manifest": {"path": rel_path(f"results/phase_1b/splits/{split_manifest['split_id']}/split_manifest.json"), "sha256": sha256_file(repo_path(f"results/phase_1b/splits/{split_manifest['split_id']}/split_manifest.json"))},
        "support": supports,
        "dropped_reason_counts": frame[~frame["keep"]].groupby(["domain", "split", "reason_code"]).size().reset_index(name="count").to_dict(orient="records"),
    }
    payload["manifest_sha256"] = write_json(out_dir / "label_set_manifest.json", payload)
    write_json(out_dir / "label_set_manifest.json", payload)
    return payload


def write_manual_mapping_audit() -> None:
    rows = [
        {"keyword": "mi", "canonical": "asian_specialty", "risk": "high", "reason": "short token; may match noodles but can be ambiguous without word-boundary normalization"},
        {"keyword": "com", "canonical": "restaurant_general", "risk": "high", "reason": "short token; Vietnamese rice meal but may collide with non-category text"},
        {"keyword": "store", "canonical": "retail_food", "risk": "medium", "reason": "broad English retail term; acceptable only for exploratory mapping until manually reviewed"},
        {"keyword": "fast", "canonical": "quick_food_snack", "risk": "medium", "reason": "broad English token; should be replaced by explicit fast-food phrases in a later mapping revision"},
        {"keyword": "cua hang", "canonical": "retail_food", "risk": "medium", "reason": "broad retail phrase; can absorb non-food stores if upstream categories are noisy"},
        {"keyword": "quan an", "canonical": "restaurant_general", "risk": "low", "reason": "common Vietnamese restaurant category"},
        {"keyword": "cafe", "canonical": "cafe_dessert", "risk": "low", "reason": "direct category signal"},
        {"keyword": "quan nhau", "canonical": "bar_pub", "risk": "low", "reason": "direct category signal"},
    ]
    write_csv("research/category_mapping_manual_audit_v1.csv", pd.DataFrame(rows))


def write_docs(split_manifest: dict, primary_manifest: dict, exploratory_manifest: dict) -> None:
    protocol = f"""# Graph Split And Induction Protocol

Generated: {datetime.now().isoformat(timespec="seconds")} Asia/Saigon.

## Locked Split

- Split ID: `{split_manifest['split_id']}`
- Source domain: Google Maps only.
- Foody participation: forbidden; Foody is report-only.
- Stratification: `{split_manifest['stratification_policy']}`.
- Train nodes: `{split_manifest['splits']['train_node_ids']['count']}`.
- Validation nodes: `{split_manifest['splits']['validation_node_ids']['count']}`.
- Held-out source-test nodes: `{split_manifest['splits']['heldout_source_test_node_ids']['count']}`.

## Primary Protocol

The primary Phase 1B protocol is inductive.

- Training graph contains source-training nodes only during fitting.
- Validation and held-out source-test nodes do not pass messages into training
  nodes during training.
- At inference, validation/test/Foody nodes are connected by spatial neighbors
  without using labels.
- Transductive source graph results may be reported only as a named secondary
  ablation and must not be mixed with inductive results.

## Label Sets

- Primary 4-class: `{primary_manifest['label_set_id']}`.
- Exploratory shared 8-class: `{exploratory_manifest['label_set_id']}`.
- `other_unmapped` and source-only classes are excluded from primary zero-shot
  macro evaluation.
"""
    repo_path("research/GRAPH_SPLIT_AND_INDUCTION_PROTOCOL.md").write_text(protocol, encoding="utf-8")

    label_doc = f"""# Phase 1B Evaluation Label Sets

Generated: {datetime.now().isoformat(timespec="seconds")} Asia/Saigon.

## Primary Shared 4-Class

Classes: {', '.join(PRIMARY_4_CLASSES)}.

Manifest: `{primary_manifest['membership_csv']['path']}`.

## Exploratory Shared 8-Class

Classes: {', '.join(EXPLORATORY_SHARED_8_CLASSES)}.

Manifest: `{exploratory_manifest['membership_csv']['path']}`.

## Manual Mapping Audit

Manual audit file: `research/category_mapping_manual_audit_v1.csv`.

Short or broad keywords flagged for review include `mi`, `com`, `store`, and
`fast`. Original CSV categories were not modified.
"""
    repo_path("research/GRAPH_PHASE1B_LABEL_SETS.md").write_text(label_doc, encoding="utf-8")


def main() -> None:
    legacy = enrich_embedding_manifest("legacy", LEGACY_MANIFEST, repo_path("results/phase_1b/embedding_tracks/legacy/embedding_manifest.json"))
    canonical = enrich_embedding_manifest("canonical_image", CANONICAL_MANIFEST, repo_path("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json"))
    split = write_split(canonical, "source_inductive_seed42_v1")
    primary = label_manifest("primary_4class_v1", PRIMARY_4_CLASSES, canonical, split)
    exploratory = label_manifest("exploratory_shared8_v1", EXPLORATORY_SHARED_8_CLASSES, canonical, split)
    write_manual_mapping_audit()
    write_docs(split, primary, exploratory)
    payload = {
        "legacy_embedding_manifest": rel_path("results/phase_1b/embedding_tracks/legacy/embedding_manifest.json"),
        "canonical_embedding_manifest": rel_path("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json"),
        "split_manifest": rel_path("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json"),
        "primary_label_manifest": rel_path("results/phase_1b/label_sets/primary_4class_v1/label_set_manifest.json"),
        "exploratory_label_manifest": rel_path("results/phase_1b/label_sets/exploratory_shared8_v1/label_set_manifest.json"),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
