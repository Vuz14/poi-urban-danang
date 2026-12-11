from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data.schemas import report_to_dict, validate_poi_frame
from src.preprocessing.cleaning import detect_duplicate_coordinates, filter_danang_bounds, normalize_poi_frame
from src.preprocessing.manifest import sha256_file, write_manifest


def load_preprocess_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if "datasets" not in config:
        raise ValueError("Preprocess config must define a 'datasets' list.")
    return config


def run_preprocess(config_path: str | Path, run_id: str | None = None) -> Path:
    config_path = Path(config_path)
    config = load_preprocess_config(config_path)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(config.get("output_root", "dataset/preprocessed_runs")) / run_id
    output_root.mkdir(parents=True, exist_ok=False)

    dataset_summaries: list[dict[str, Any]] = []
    for spec in config["datasets"]:
        source_name = str(spec["source_name"])
        input_path = Path(spec["input_csv"])
        df = pd.read_csv(input_path)
        before = len(df)
        normalized = normalize_poi_frame(df, source_name)
        cleaned = filter_danang_bounds(normalized) if spec.get("filter_danang_bounds", True) else normalized
        duplicate_coords = detect_duplicate_coordinates(cleaned)
        validation = validate_poi_frame(cleaned, name=source_name)
        output_path = output_root / f"{source_name}_pois.csv"
        cleaned.to_csv(output_path, index=False)
        dataset_summaries.append(
            {
                "source_name": source_name,
                "input_csv": str(input_path),
                "input_sha256": sha256_file(input_path),
                "rows_before": before,
                "rows_after": len(cleaned),
                "duplicate_coordinate_rows": len(duplicate_coords),
                "validation": report_to_dict(validation),
                "output_csv": str(output_path),
                "output_sha256": sha256_file(output_path),
            }
        )

    manifest_path = output_root / "manifest.json"
    write_manifest(
        manifest_path,
        {
            "run_id": run_id,
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
            "datasets": dataset_summaries,
        },
    )
    (output_root / "config_snapshot.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return output_root

