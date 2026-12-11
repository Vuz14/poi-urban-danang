from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

config.IMAGE_LOOKUP_MODE = "canonical"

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
    run_id = datetime.now().strftime("v4_canonical_image_%Y%m%d_%H%M%S")
    run_dir = Path("results") / "phase_1a" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "run_id": run_id,
        "purpose": "V4-canonical-image rerun after POI image key audit",
        "command": "python scripts/run_v4_canonical_image_baseline.py",
        "config_snapshot": {
            "TRAIN_CSV": config.TRAIN_CSV,
            "TEST_CSV": config.TEST_CSV,
            "TRAIN_IMAGE_DIR": config.TRAIN_IMAGE_DIR,
            "TEST_IMAGE_DIR": config.TEST_IMAGE_DIR,
            "TRAIN_GEOM_DIR": config.TRAIN_GEOM_DIR,
            "TEST_GEOM_DIR": config.TEST_GEOM_DIR,
            "IMAGE_LOOKUP_MODE": config.IMAGE_LOOKUP_MODE,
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
        "selection_policy": "source_val_loss_only",
        "foody_policy": "report_only",
        "notes": [
            "This run does not overwrite the official corrected-protocol V4 baseline.",
            "The run uses canonical image lookup: Global_ID first, RestaurantID fallback.",
        ],
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    train_urban_ai(4, make_output_paths(run_dir))
    print(f"RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
