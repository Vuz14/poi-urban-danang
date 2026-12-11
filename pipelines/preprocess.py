from __future__ import annotations

import argparse

from src.preprocessing.pipeline import run_preprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic staged preprocessing.")
    parser.add_argument("--config", default="configs/preprocess.yaml")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    output_root = run_preprocess(args.config, run_id=args.run_id)
    print(f"Preprocessing output: {output_root}")


if __name__ == "__main__":
    main()

