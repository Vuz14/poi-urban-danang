from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image


@dataclass
class ImageDownloadSummary:
    attempted: int = 0
    downloaded: int = 0
    skipped_existing: int = 0
    missing_url: int = 0
    failed: int = 0


def download_poi_images(
    csv_file: str | Path,
    save_folder: str | Path,
    id_col: str,
    url_col: str,
    timeout: float = 10,
) -> ImageDownloadSummary:
    df = pd.read_csv(csv_file)
    save_path = Path(save_folder)
    save_path.mkdir(parents=True, exist_ok=True)
    summary = ImageDownloadSummary()

    for _, row in df.iterrows():
        url = row.get(url_col)
        if pd.isna(url) or str(url).upper() == "N/A":
            summary.missing_url += 1
            continue
        clean_id = str(row.get(id_col)).replace(":", "_").replace("/", "_")
        path = save_path / f"{clean_id}.jpg"
        if path.exists():
            summary.skipped_existing += 1
            continue
        summary.attempted += 1
        try:
            response = requests.get(str(url).split(",")[0].strip(), timeout=timeout)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB").resize((224, 224))
            image.save(path, "JPEG", quality=90)
            summary.downloaded += 1
        except (requests.RequestException, OSError, ValueError):
            summary.failed += 1
    return summary

