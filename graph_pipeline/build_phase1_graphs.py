from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.data.poi_graph_builder import build_graph_from_embedding_artifact, save_graph_with_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-dir", required=True)
    parser.add_argument("--image-lookup-mode", default="legacy", choices=["legacy", "canonical"])
    parser.add_argument("--ks", nargs="+", type=int, default=[5, 10, 15])
    parser.add_argument("--symmetrize", action="store_true", default=True)
    parser.add_argument("--self-loops", action="store_true", default=False)
    parser.add_argument("--distance-cap-m", type=float, default=None)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime(f"phase1_graphs_{args.image_lookup_mode}_%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "phase_1a" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    embedding_dir = PROJECT_ROOT / args.embedding_dir

    manifests = {}
    for domain in ("google_maps", "foody"):
        embedding_path = embedding_dir / f"{domain}_v4_{args.image_lookup_mode}_embeddings.npz"
        manifests[domain] = {}
        for k in args.ks:
            graph, manifest = build_graph_from_embedding_artifact(
                embedding_path,
                domain=domain,
                k=k,
                symmetrize=args.symmetrize,
                self_loops=args.self_loops,
                distance_cap_m=args.distance_cap_m,
            )
            graph_path = out_dir / f"{domain}_k{k}.npz"
            manifest_path = out_dir / f"{domain}_k{k}_manifest.json"
            save_graph_with_manifest(graph, graph_path, manifest, manifest_path)
            manifests[domain][str(k)] = manifest
    summary = {"run_id": run_id, "embedding_dir": args.embedding_dir, "graphs": manifests}
    (out_dir / "graph_build_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
