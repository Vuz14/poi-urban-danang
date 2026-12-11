from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.common.reproducibility import capture_environment
from src.training.engine import train_urban_ai


def make_output_paths(run_dir: Path) -> dict[str, str]:
    paths = {
        "models": run_dir / "models_saved",
        "metrics": run_dir / "reports" / "metrics",
        "figures": run_dir / "reports" / "figures",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    return {key: str(value) for key, value in paths.items()}


def main() -> None:
    run_id = datetime.now().strftime("v4_current_final_%Y%m%d_%H%M%S")
    run_dir = Path("results") / "phase_0_5" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "run_id": run_id,
        "purpose": "V4 baseline parity rerun on current-final CSVs",
        "command": "python scripts/run_v4_current_final_baseline.py",
        "config_snapshot": {
            "TRAIN_CSV": config.TRAIN_CSV,
            "TEST_CSV": config.TEST_CSV,
            "VOID_PATH": config.VOID_PATH,
            "TRAIN_IMAGE_DIR": config.TRAIN_IMAGE_DIR,
            "TEST_IMAGE_DIR": config.TEST_IMAGE_DIR,
            "TRAIN_GEOM_DIR": config.TRAIN_GEOM_DIR,
            "TEST_GEOM_DIR": config.TEST_GEOM_DIR,
            "EMBEDDING_DIM": config.EMBEDDING_DIM,
            "BATCH_SIZE": config.BATCH_SIZE,
            "NUM_EPOCHS": config.NUM_EPOCHS,
            "GROUP_SIZE": config.GROUP_SIZE,
            "TEMPERATURE": config.TEMPERATURE,
            "MARGIN": config.MARGIN,
            "LR": config.LR,
            "RANDOM_SEED": config.RANDOM_SEED,
            "SOURCE_VAL_FRACTION": config.SOURCE_VAL_FRACTION,
            "DATA_LOADER_WORKERS": config.DATA_LOADER_WORKERS,
        },
        "environment": capture_environment().to_dict(),
        "notes": [
            "Foody metrics are report-only.",
            "Checkpoint selection is source validation loss only inside src/training/engine.py.",
            "This run writes to a unique directory and does not overwrite legacy results/v4.",
        ],
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    out_paths = make_output_paths(run_dir)
    train_urban_ai(4, out_paths)
    print(f"RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
