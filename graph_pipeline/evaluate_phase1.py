from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.graph_schema import load_graph_npz
from src.graph.evaluation.metrics import clustering_scores, retrieval_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    graph_dir = PROJECT_ROOT / args.graph_dir
    results = {}
    for domain in ("google_maps", "foody"):
        graph = load_graph_npz(graph_dir / f"{domain}_k{args.k}.npz")
        embeddings = graph.x.detach().cpu().numpy()
        results[domain] = {
            "retrieval": retrieval_scores(embeddings, graph.labels),
            "clustering": clustering_scores(embeddings, graph.labels),
            "node_count": graph.num_nodes,
            "edge_count": graph.num_edges,
        }
    print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
