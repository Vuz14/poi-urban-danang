from __future__ import annotations

import pandas as pd


DANANG_BOUNDS = {"min_lat": 15.90, "max_lat": 16.20, "min_lon": 108.00, "max_lon": 108.35}


def normalize_poi_frame(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    out = df.copy()
    if "Lat" not in out.columns and "lat" in out.columns:
        out["Lat"] = out["lat"]
    if "Lon" not in out.columns and "lng" in out.columns:
        out["Lon"] = out["lng"]
    if "Global_ID" not in out.columns:
        id_col = "place_id" if source_name == "google_maps" else "RestaurantID"
        out["Global_ID"] = [
            f"{source_name}_{str(value).replace(':', '_')}"
            for value in out.get(id_col, pd.Series(range(len(out)), index=out.index))
        ]
    out["Source"] = source_name
    return out


def filter_danang_bounds(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["Lat"] >= DANANG_BOUNDS["min_lat"])
        & (df["Lat"] <= DANANG_BOUNDS["max_lat"])
        & (df["Lon"] >= DANANG_BOUNDS["min_lon"])
        & (df["Lon"] <= DANANG_BOUNDS["max_lon"])
    ].reset_index(drop=True)


def detect_duplicate_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    if not {"Lat", "Lon"}.issubset(df.columns):
        return df.iloc[0:0].copy()
    return df[df.duplicated(subset=["Lat", "Lon"], keep=False)].copy()

