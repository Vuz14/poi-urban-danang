from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DANANG_BOUNDS = {
    "min_lat": 15.90,
    "max_lat": 16.20,
    "min_lon": 108.00,
    "max_lon": 108.35,
}


@dataclass
class DomainSpec:
    name: str
    source_name: str
    poi_csv: Path
    void_csv: Path
    old_clean_csv: Path
    geom_dir: Path
    id_prefix: str
    global_id_strategy: str


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_id(value: Any) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def global_id(prefix: str, value: Any) -> str:
    return f"{prefix}_{normalize_id(value).replace(':', '_').replace('/', '_')}"


def poi_match_key(row: pd.Series) -> tuple[str, float, float, str]:
    return (
        normalize_id(row.get("RestaurantID", "")),
        round(float(row.get("Lat")), 7),
        round(float(row.get("Lon")), 7),
        str(row.get("Category", "")),
    )


def build_old_global_id_lookup(old_path: Path) -> tuple[dict[tuple[str, float, float, str], list[str]], set[str]]:
    if not old_path.exists():
        return {}, set()
    old = pd.read_csv(old_path)
    if "Source" in old.columns:
        old = old[~old["Source"].astype(str).str.contains("void", na=False)].copy()
    lookup: dict[tuple[str, float, float, str], list[str]] = {}
    used: set[str] = set()
    for _, row in old.iterrows():
        gid = str(row.get("Global_ID", "")).strip()
        if not gid:
            continue
        lookup.setdefault(poi_match_key(row), []).append(gid)
        used.add(gid)
    return lookup, used


def assign_poi_global_ids(df: pd.DataFrame, spec: DomainSpec) -> pd.DataFrame:
    out = df.copy()
    lookup, old_ids = build_old_global_id_lookup(spec.old_clean_csv)
    assigned: list[str] = []
    used = set(old_ids)
    max_old_index = -1
    for gid in old_ids:
        if gid.startswith(f"{spec.id_prefix}_"):
            suffix = gid[len(spec.id_prefix) + 1 :]
            if suffix.isdigit():
                max_old_index = max(max_old_index, int(suffix))

    next_index = max_old_index + 1
    for _, row in out.iterrows():
        key = poi_match_key(row)
        bucket = lookup.get(key) or []
        if bucket:
            gid = bucket.pop(0)
        elif spec.global_id_strategy == "row_index":
            while f"{spec.id_prefix}_{next_index}" in used:
                next_index += 1
            gid = f"{spec.id_prefix}_{next_index}"
            next_index += 1
        elif spec.global_id_strategy == "restaurant_id":
            gid = global_id(spec.id_prefix, row["RestaurantID"])
            counter = 1
            base_gid = gid
            while gid in used:
                counter += 1
                gid = f"{base_gid}_{counter}"
        else:
            raise ValueError(f"Unknown global_id_strategy: {spec.global_id_strategy}")
        used.add(gid)
        assigned.append(gid)
    out["Global_ID"] = assigned
    return out


def load_land_polygon() -> tuple[Any | None, str]:
    boundary_cache = PROJECT_ROOT / "dataset" / "danang_boundary_cache.gpkg"
    if not boundary_cache.exists():
        return None, "missing_boundary_cache"
    try:
        import geopandas as gpd
        import osmnx as ox

        gdf_boundary = gpd.read_file(boundary_cache)
        gdf_boundary_proj = ox.projection.project_gdf(gdf_boundary)
        try:
            return gdf_boundary_proj.geometry.union_all(), str(gdf_boundary_proj.crs)
        except AttributeError:
            return gdf_boundary_proj.geometry.unary_union, str(gdf_boundary_proj.crs)
    except Exception as exc:
        return None, f"land_filter_unavailable:{type(exc).__name__}:{exc}"


def filter_bbox(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["Lat"] >= DANANG_BOUNDS["min_lat"])
        & (df["Lat"] <= DANANG_BOUNDS["max_lat"])
        & (df["Lon"] >= DANANG_BOUNDS["min_lon"])
        & (df["Lon"] <= DANANG_BOUNDS["max_lon"])
    ].reset_index(drop=True)


def filter_land(df: pd.DataFrame, land_polygon: Any | None, land_crs: str) -> tuple[pd.DataFrame, int]:
    if land_polygon is None:
        return df.reset_index(drop=True), 0
    import geopandas as gpd
    from shapely.geometry import Point

    points = gpd.GeoSeries([Point(lon, lat) for lon, lat in zip(df["Lon"], df["Lat"])], crs="EPSG:4326")
    points_proj = points.to_crs(land_crs)
    keep_mask = points_proj.apply(lambda point: bool(land_polygon.contains(point))).to_numpy()
    removed = int((~keep_mask).sum())
    return df.loc[keep_mask].reset_index(drop=True), removed


def normalize_poi_frame(df: pd.DataFrame, spec: DomainSpec) -> pd.DataFrame:
    out = df.copy()
    out["_source_row_index"] = range(len(out))
    if "Lat" not in out.columns and "lat" in out.columns:
        out["Lat"] = out["lat"]
    if "Lon" not in out.columns and "lng" in out.columns:
        out["Lon"] = out["lng"]
    out["Lat"] = pd.to_numeric(out["Lat"], errors="coerce")
    out["Lon"] = pd.to_numeric(out["Lon"], errors="coerce")
    out = out.dropna(subset=["Lat", "Lon"]).copy()
    out["RestaurantID"] = out["RestaurantID"].map(normalize_id)
    out["Source"] = spec.source_name
    out = out.drop(columns=["_source_row_index"])
    return out


def normalize_void_frame(df: pd.DataFrame, spec: DomainSpec) -> pd.DataFrame:
    out = df.copy()
    out["Lat"] = pd.to_numeric(out["Lat"], errors="coerce")
    out["Lon"] = pd.to_numeric(out["Lon"], errors="coerce")
    out = out.dropna(subset=["Lat", "Lon"]).copy()
    if "Global_ID" not in out.columns:
        out["Global_ID"] = [f"void_{spec.source_name}_{i}" for i in range(len(out))]
    out["Source"] = f"urban_voids_{spec.source_name}"
    return out


def geom_coverage(df: pd.DataFrame, geom_dir: Path) -> dict[str, int]:
    real = df[~df["Source"].astype(str).str.contains("void", na=False)]
    void = df[df["Source"].astype(str).str.contains("void", na=False)]

    def count_existing(frame: pd.DataFrame) -> int:
        return int(sum((geom_dir / f"{gid}.png").exists() for gid in frame["Global_ID"].astype(str)))

    return {
        "real_rows": int(len(real)),
        "void_rows": int(len(void)),
        "geom_existing_real": count_existing(real),
        "geom_missing_real": int(len(real) - count_existing(real)),
        "geom_existing_void": count_existing(void),
        "geom_missing_void": int(len(void) - count_existing(void)),
    }


def compare_to_old(new_df: pd.DataFrame, old_path: Path) -> dict[str, Any]:
    if not old_path.exists():
        return {"old_exists": False}
    old = pd.read_csv(old_path)
    old_real = old[~old["Source"].astype(str).str.contains("void", na=False)].copy()
    new_real = new_df[~new_df["Source"].astype(str).str.contains("void", na=False)].copy()
    old_ids = set(old_real["RestaurantID"].map(normalize_id))
    new_ids = set(new_real["RestaurantID"].map(normalize_id))
    return {
        "old_exists": True,
        "old_total_rows": int(len(old)),
        "new_total_rows": int(len(new_df)),
        "old_real_poi_rows": int(len(old_real)),
        "new_real_poi_rows": int(len(new_real)),
        "real_ids_added_vs_old": int(len(new_ids - old_ids)),
        "real_ids_removed_vs_old": int(len(old_ids - new_ids)),
        "real_id_jaccard": float(len(old_ids & new_ids) / max(len(old_ids | new_ids), 1)),
    }


def rebuild_domain(spec: DomainSpec, output_dir: Path, run_id: str, land_polygon: Any | None, land_crs: str) -> dict[str, Any]:
    poi_raw = pd.read_csv(spec.poi_csv)
    void_raw = pd.read_csv(spec.void_csv)

    poi = normalize_poi_frame(poi_raw, spec)
    void = normalize_void_frame(void_raw, spec)

    poi_bbox = filter_bbox(poi)
    poi_bbox = assign_poi_global_ids(poi_bbox, spec)
    void_bbox = filter_bbox(void)
    poi_clean, poi_land_removed = filter_land(poi_bbox, land_polygon, land_crs)
    void_clean, void_land_removed = filter_land(void_bbox, land_polygon, land_crs)

    master_clean = pd.concat([poi_clean, void_clean], ignore_index=True)
    out_path = output_dir / f"master_nodes_{spec.source_name}_clean_v2_{run_id}.csv"
    master_clean.to_csv(out_path, index=False)

    summary = {
        "domain": spec.name,
        "source_name": spec.source_name,
        "inputs": {
            "poi_csv": str(spec.poi_csv),
            "poi_sha256": sha256_file(spec.poi_csv),
            "void_csv": str(spec.void_csv),
            "void_sha256": sha256_file(spec.void_csv),
        },
        "counts": {
            "poi_input_rows": int(len(poi_raw)),
            "poi_after_coordinate_parse": int(len(poi)),
            "poi_after_bbox": int(len(poi_bbox)),
            "poi_after_land_filter": int(len(poi_clean)),
            "poi_removed_by_land_filter": int(poi_land_removed),
            "void_input_rows": int(len(void_raw)),
            "void_after_coordinate_parse": int(len(void)),
            "void_after_bbox": int(len(void_bbox)),
            "void_after_land_filter": int(len(void_clean)),
            "void_removed_by_land_filter": int(void_land_removed),
            "master_total_rows": int(len(master_clean)),
        },
        "output_csv": str(out_path),
        "output_sha256": sha256_file(out_path),
        "geom_coverage": geom_coverage(master_clean, spec.geom_dir),
        "old_clean_comparison": compare_to_old(master_clean, spec.old_clean_csv),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    run_id = args.run_id
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "dataset" / "processed" / "clean_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        DomainSpec(
            name="Google Maps",
            source_name="google_maps",
            poi_csv=PROJECT_ROOT / "dataset" / "processed" / "poi_processed_gmap.csv",
            void_csv=PROJECT_ROOT / "dataset" / "sampling" / "urban_voids_google_maps.csv",
            old_clean_csv=PROJECT_ROOT / "dataset" / "processed" / "master_nodes_google_maps_clean.csv",
            geom_dir=PROJECT_ROOT / "dataset" / "building_images_google_maps",
            id_prefix="google_maps",
            global_id_strategy="row_index",
        ),
        DomainSpec(
            name="Foody",
            source_name="foody",
            poi_csv=PROJECT_ROOT / "dataset" / "processed" / "poi_processed_foody.csv",
            void_csv=PROJECT_ROOT / "dataset" / "sampling" / "urban_voids_foody.csv",
            old_clean_csv=PROJECT_ROOT / "dataset" / "processed" / "master_nodes_foody_clean.csv",
            geom_dir=PROJECT_ROOT / "dataset" / "building_images_foody",
            id_prefix="foody",
            global_id_strategy="restaurant_id",
        ),
    ]

    land_polygon, land_crs = load_land_polygon()
    manifest = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "danang_bounds": DANANG_BOUNDS,
        "land_filter": {"status": land_crs, "enabled": land_polygon is not None},
        "domains": [],
        "notes": [
            "Old clean CSVs are not overwritten.",
            "Void samples are reused from existing sampling CSVs to avoid uncontrolled random regeneration.",
            "Geometry image coverage checks whether existing building footprint PNGs match the rebuilt CSV rows.",
        ],
    }

    for spec in specs:
        manifest["domains"].append(rebuild_domain(spec, output_dir, run_id, land_polygon, land_crs))

    manifest_path = output_dir / f"clean_v2_manifest_{run_id}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({"manifest": str(manifest_path), "domains": manifest["domains"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
