from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.schemas import ValidationReport, validate_poi_frame, validate_void_frame


def validate_poi_csv(path: str | Path, name: str | None = None) -> ValidationReport:
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    return validate_poi_frame(df, name=name or csv_path.name)


def validate_void_csv(path: str | Path, name: str | None = None) -> ValidationReport:
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    return validate_void_frame(df, name=name or csv_path.name)

