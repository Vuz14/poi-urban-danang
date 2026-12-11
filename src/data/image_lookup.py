from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


IMAGE_LOOKUP_LEGACY = "legacy"
IMAGE_LOOKUP_CANONICAL = "canonical"
VALID_IMAGE_LOOKUP_MODES = {IMAGE_LOOKUP_LEGACY, IMAGE_LOOKUP_CANONICAL}


@dataclass(frozen=True)
class ImageLookupResult:
    files: tuple[Path, ...]
    available: bool
    key_name: str
    key_value: str
    status: str

    @property
    def key_used(self) -> str:
        if not self.key_name:
            return ""
        return f"{self.key_name}:{self.key_value}"


def normalize_image_key(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text.replace(".", "", 1).isdigit():
        # Preserve the historical Foody filename convention: 1036.0.jpg.
        return text
    return text.replace(":", "_")


def image_key_candidates(row: pd.Series | dict, mode: str) -> list[tuple[str, str]]:
    if mode not in VALID_IMAGE_LOOKUP_MODES:
        raise ValueError(f"Unsupported image lookup mode: {mode}")

    def get(name: str) -> object:
        return row.get(name, None) if hasattr(row, "get") else None

    if mode == IMAGE_LOOKUP_LEGACY:
        ordered_fields = ("RestaurantID",)
    else:
        ordered_fields = (
            "Global_ID",
            "RestaurantID",
            "POI_ID",
            "Place_id",
            "PlaceID",
            "place_id",
            "id",
        )

    seen: set[tuple[str, str]] = set()
    candidates: list[tuple[str, str]] = []
    for field in ordered_fields:
        value = normalize_image_key(get(field))
        if not value:
            continue
        candidate = (field, value)
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return candidates


def matching_image_files(image_dir: str | Path | None, key_value: str, max_images: int = 5) -> tuple[Path, ...]:
    if not image_dir or not key_value:
        return ()
    root = Path(image_dir)
    numbered = [root / f"{key_value}_{idx}.jpg" for idx in range(1, max_images + 1)]
    single = root / f"{key_value}.jpg"
    files = [path for path in numbered if path.exists()]
    if single.exists():
        files.insert(0, single)
    return tuple(files)


def resolve_poi_image_files(
    row: pd.Series | dict,
    image_dir: str | Path | None,
    mode: str = IMAGE_LOOKUP_LEGACY,
    max_images: int = 5,
) -> ImageLookupResult:
    if not image_dir:
        return ImageLookupResult((), False, "", "", "no_image_dir")

    candidates = image_key_candidates(row, mode)
    if not candidates:
        return ImageLookupResult((), False, "", "", "no_candidate_key")

    for key_name, key_value in candidates:
        files = matching_image_files(image_dir, key_value, max_images=max_images)
        if files:
            return ImageLookupResult(files, True, key_name, key_value, "matched")

    first_name, first_value = candidates[0]
    return ImageLookupResult((), False, first_name, first_value, "missing")


def iter_candidate_matches(
    row: pd.Series | dict,
    image_dir: str | Path | None,
    mode: str,
    max_images: int = 5,
) -> Iterable[tuple[str, str, tuple[Path, ...]]]:
    for key_name, key_value in image_key_candidates(row, mode):
        yield key_name, key_value, matching_image_files(image_dir, key_value, max_images=max_images)
