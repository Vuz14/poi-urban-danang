"""Compatibility entrypoint for urban void sampling.

Canonical deterministic components live in src.preprocessing. The CLI behavior
still writes the historical master/void outputs when executed directly.
"""

from __future__ import annotations

import os

import folium
import pandas as pd
from shapely.geometry import MultiPoint, Point
from shapely.ops import nearest_points
from tqdm import tqdm

from src.preprocessing.cleaning import filter_danang_bounds, normalize_poi_frame
from src.preprocessing.void_sampling import bridson_pds


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DATASETS = [
    {
        "name": "Google Maps POI (Source Domain)",
        "csv_path": os.path.join(PROJECT_ROOT, "dataset/processed/poi_processed_gmap.csv"),
        "source_name": "google_maps",
    },
    {
        "name": "Foody POI (Target Domain)",
        "csv_path": os.path.join(PROJECT_ROOT, "dataset/processed/poi_processed_foody.csv"),
        "source_name": "foody",
    },
]


def process_single_domain(ds_info, min_dist_m=200):
    print(f"\n{'=' * 50}")
    print(f"Processing domain: {ds_info['name']}")
    print(f"{'=' * 50}")

    if not os.path.exists(ds_info["csv_path"]):
        print(f"Missing file: {ds_info['csv_path']}")
        return

    df_poi = pd.read_csv(ds_info["csv_path"])
    df_poi = normalize_poi_frame(df_poi, ds_info["source_name"])
    initial_len = len(df_poi)
    df_poi = filter_danang_bounds(df_poi)
    print(f"Bounds filter kept {len(df_poi)}/{initial_len} POIs.")

    min_lat, max_lat = df_poi["Lat"].min(), df_poi["Lat"].max()
    min_lon, max_lon = df_poi["Lon"].min(), df_poi["Lon"].max()
    r_norm = ((min_dist_m / 111000.0) + (min_dist_m / 105000.0)) / 2.0

    raw_points = bridson_pds(max_lon - min_lon, max_lat - min_lat, r_norm)
    pds_lons = raw_points[:, 0] + min_lon
    pds_lats = raw_points[:, 1] + min_lat

    poi_points = MultiPoint([Point(lon, lat) for lon, lat in zip(df_poi["Lon"], df_poi["Lat"])])
    filtered_points = []
    exclusion_radius = 100 / 111000.0

    for lon, lat in tqdm(zip(pds_lons, pds_lats), total=len(pds_lons)):
        p = Point(lon, lat)
        nearest_poi = nearest_points(p, poi_points)[1]
        if p.distance(nearest_poi) > exclusion_radius:
            filtered_points.append([lat, lon])

    df_neg = pd.DataFrame(filtered_points, columns=["Lat", "Lon"])
    max_voids = len(df_poi) * 5
    if len(df_neg) > max_voids:
        df_neg = df_neg.sample(n=max_voids, random_state=42).reset_index(drop=True)

    source_name = ds_info["source_name"]
    df_neg["Global_ID"] = [f"void_{source_name}_{i}" for i in range(len(df_neg))]
    df_neg["Source"] = f"urban_voids_{source_name}"

    voids_path = os.path.join(PROJECT_ROOT, f"dataset/sampling/urban_voids_{source_name}.csv")
    master_path = os.path.join(PROJECT_ROOT, f"dataset/processed/master_nodes_{source_name}.csv")
    map_path = os.path.join(PROJECT_ROOT, f"reports/urban_voids_map_{source_name}.html")

    os.makedirs(os.path.dirname(voids_path), exist_ok=True)
    df_neg.to_csv(voids_path, index=False)
    pd.concat([df_poi, df_neg], ignore_index=True).to_csv(master_path, index=False)
    print(f"Saved master nodes: {master_path}")

    m = folium.Map(location=[df_poi["Lat"].mean(), df_poi["Lon"].mean()], zoom_start=13)
    for _, row in df_poi.iterrows():
        folium.CircleMarker(location=[row["Lat"], row["Lon"]], radius=2, color="blue", fill=True, popup="POI").add_to(m)
    for _, row in df_neg.iterrows():
        folium.CircleMarker(location=[row["Lat"], row["Lon"]], radius=3, color="red", fill=True, popup="Void").add_to(m)
    os.makedirs(os.path.dirname(map_path), exist_ok=True)
    m.save(map_path)


if __name__ == "__main__":
    for ds in DATASETS:
        process_single_domain(ds, min_dist_m=200)

