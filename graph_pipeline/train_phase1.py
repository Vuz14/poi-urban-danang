from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.graph_schema import load_graph_npz
from src.graph.data.splits import save_split
from src.graph.evaluation.metrics import retrieval_scores
from src.graph.models.gatv2 import GATv2
from src.graph.models.graphsage import GraphSAGE
from src.graph.models.mlp_baseline import MLPBaseline
from src.graph.training.trainer import run_supervised_smoke


def make_model(name: str, in_dim: int, hidden_dim: int, out_dim: int):
    if name == "mlp":
        return MLPBaseline(in_dim, hidden_dim, out_dim)
    if name == "graphsage":
        return GraphSAGE(in_dim, hidden_dim, out_dim)
    if name == "gatv2":
        return GATv2(in_dim, hidden_dim, out_dim)
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--models", nargs="+", default=["frozen_v4", "mlp", "graphsage", "gatv2"])
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime(f"phase1_smoke_k{args.k}_seed{args.seed}_%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "phase_1a" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    graph_dir = PROJECT_ROOT / args.graph_dir
    graph = load_graph_npz(graph_dir / f"google_maps_k{args.k}.npz")
    foody_graph = load_graph_npz(graph_dir / f"foody_k{args.k}.npz")
    split = save_split(out_dir / f"source_split_seed{args.seed}.json", graph.labels, 0.15, args.seed, "google_maps")
    train_idx = np.asarray(split["train_indices"], dtype=np.int64)
    val_idx = np.asarray(split["val_indices"], dtype=np.int64)
    out_dim = int(graph.y.max().item() + 1)
    results = {}
    if "frozen_v4" in args.models:
        results["frozen_v4"] = {
            "source_retrieval": retrieval_scores(graph.x.numpy(), graph.labels),
            "foody_report_only_retrieval": retrieval_scores(foody_graph.x.numpy(), foody_graph.labels),
        }
    for model_name in [m for m in args.models if m != "frozen_v4"]:
        result = run_supervised_smoke(
            make_model(model_name, graph.x.shape[1], 128, out_dim),
            graph,
            train_idx,
            val_idx,
            epochs=args.epochs,
            seed=args.seed,
        )
        results[model_name] = result.__dict__
    payload = {
        "run_id": run_id,
        "seed": args.seed,
        "k": args.k,
        "selection_domain": "google_maps",
        "foody_policy": "report_only",
        "results": results,
    }
    (out_dir / "smoke_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
