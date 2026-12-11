from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.phase1b import PRIMARY_4_CLASSES, load_json, load_npz, rel_path, repo_path, sha256_file, write_json
from src.graph.data.phase1c import build_full_context_graph_arrays, graph_stats, save_full_context_graph, split_ids, subset_by_ids


def combine_artifacts(source: dict[str, np.ndarray], ids: list[str]) -> dict[str, np.ndarray]:
    return subset_by_ids(source, ids)


def apply_reference_masks(arrays: dict[str, np.ndarray], eval_ids: set[str]) -> dict[str, np.ndarray]:
    labels = np.asarray([str(value) for value in arrays["canonical_label"].tolist()], dtype=object)
    primary = np.asarray([label in PRIMARY_4_CLASSES for label in labels], dtype=bool)
    is_eval = np.asarray([str(node_id) in eval_ids for node_id in arrays["node_ids"].tolist()], dtype=bool)
    arrays = dict(arrays)
    arrays["supervision_mask"] = np.zeros_like(primary, dtype=bool)
    arrays["evaluation_mask"] = primary & is_eval
    return arrays


def main() -> None:
    out_dir = repo_path("results/phase_1d/induction_variants/train_reference_inductive")
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_manifest = load_json("results/phase_1b/embedding_tracks/canonical_image/embedding_manifest.json")
    source = load_npz(emb_manifest["artifacts"]["google_maps"]["artifact_path"])
    train_ids = split_ids("source_inductive_seed42_v1", "source_train")
    variants = {}
    for split_name, ids_file_key in [
        ("source_validation", "source_validation"),
        ("source_heldout_test", "source_heldout_test"),
    ]:
        eval_ids = split_ids("source_inductive_seed42_v1", ids_file_key)
        combined_ids = sorted(set(train_ids) | set(eval_ids))
        combined = combine_artifacts(source, combined_ids)
        arrays = build_full_context_graph_arrays(combined, "reference_eval")
        arrays = apply_reference_masks(arrays, set(eval_ids))
        graph_path = out_dir / f"{split_name}_train_reference_full_context.npz"
        graph_sha = save_full_context_graph(graph_path, arrays)
        manifest = {
            "schema_version": "phase1d_train_reference_inductive_graph_manifest_v1",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "protocol": "train_reference_inductive",
            "split": split_name,
            "node_policy": "source_train_nodes_plus_eval_split_nodes",
            "label_policy": "no eval labels used for graph topology; model forward does not consume y",
            "supervision_mask_policy": "none_in_reference_eval_artifact",
            "evaluation_mask_policy": "eval_split_primary4_nodes_only",
            "edge_construction_uses_category": False,
            "category_filter_controls_node_existence": False,
            "graph_topology": {"k": 10, "symmetrize": True, "self_loops": False, "distance_cap_m": None},
            "output": {"path": rel_path(graph_path), "sha256": graph_sha},
            "stats": graph_stats(arrays),
            "embedding": emb_manifest["artifacts"]["google_maps"],
            "split_manifest": {
                "path": "results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json",
                "sha256": sha256_file(repo_path("results/phase_1b/splits/source_inductive_seed42_v1/split_manifest.json")),
            },
        }
        manifest_path = out_dir / f"{split_name}_train_reference_manifest.json"
        write_json(manifest_path, manifest)
        variants[split_name] = manifest

    summary = {
        "schema_version": "phase1d_induction_variant_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "primary_protocol_name": "split_isolated_inductive",
        "primary_protocol_description": "train/validation/test each has an isolated graph; validation/test nodes message-pass only with nodes inside their own split graph",
        "secondary_source_only_variant": "train_reference_inductive",
        "secondary_description": "validation/test nodes are connected to source-training neighbors plus same split neighbors, without using validation/test labels for topology or model selection",
        "foody_selection_policy": "never_use_foody_to_select_protocol",
        "selection_policy": "source_validation_only",
        "variants": variants,
    }
    write_json("results/phase_1d/induction_variants/induction_variant_manifest.json", summary)
    md = """# Graph Induction Ablation

Phase 1D renames the previous primary protocol to
`split_isolated_inductive`.

In `split_isolated_inductive`, source validation and source heldout test nodes
message-pass only with nodes inside their own split graph.

Phase 1D also creates a source-only secondary variant:
`train_reference_inductive`.

In `train_reference_inductive`, validation/test nodes are connected to
source-training neighbors and same-split neighbors. No validation/test labels
are used to build topology, train the model, tune hyperparameters, or select
the protocol.

Foody must not be used to choose between induction protocols.
"""
    repo_path("research/GRAPH_INDUCTION_ABLATION.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
