from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Find the repository root without depending on the current directory."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists() or (candidate / "AGENTS.md").exists():
            return candidate
    raise RuntimeError(f"Could not locate repository root from {current}")


REPO_ROOT = find_repo_root()


def repo_path(*parts: str | Path) -> Path:
    return REPO_ROOT.joinpath(*parts)


@dataclass(frozen=True)
class DataPaths:
    google_train_csv: Path = repo_path("dataset", "processed", "current_final", "master_nodes_google_maps_clean_current.csv")
    google_image_dir: Path = repo_path("dataset", "poi_images_ggmap")
    google_geom_dir: Path = repo_path("dataset", "building_images_google_maps")
    google_void_csv: Path = repo_path("dataset", "sampling", "urban_voids_google_maps.csv")
    foody_test_csv: Path = repo_path("dataset", "processed", "current_final", "master_nodes_foody_clean_current.csv")
    foody_image_dir: Path = repo_path("dataset", "poi_images_foody")
    foody_geom_dir: Path = repo_path("dataset", "building_images_foody")


def ensure_within_repo(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(f"Path escapes repository root: {resolved}") from exc
    return resolved
