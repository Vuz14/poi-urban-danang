"""Compatibility CLI for POI image acquisition.

Canonical implementation: src.preprocessing.images.download_poi_images.
"""

from __future__ import annotations

from src.preprocessing.images import download_poi_images


def download_all(csv_file, save_folder, id_col, url_col):
    summary = download_poi_images(csv_file, save_folder, id_col, url_col)
    print(
        "Image download summary: "
        f"attempted={summary.attempted}, downloaded={summary.downloaded}, "
        f"skipped_existing={summary.skipped_existing}, missing_url={summary.missing_url}, failed={summary.failed}"
    )
    return summary


if __name__ == "__main__":
    GGMAP_CSV = "dataset/processed/master_nodes_google_maps_clean.csv"
    GGMAP_IMG_DIR = "dataset/poi_images_ggmap"
    FOODY_CSV = "dataset/processed/master_nodes_foody_clean.csv"
    FOODY_IMG_DIR = "dataset/poi_images_foody"

    print("--- START POI IMAGE DOWNLOAD ---")
    download_all(GGMAP_CSV, GGMAP_IMG_DIR, id_col="Global_ID", url_col="Image_URL")
    download_all(FOODY_CSV, FOODY_IMG_DIR, id_col="RestaurantID", url_col="Image_URL")
    print("Image download complete.")

