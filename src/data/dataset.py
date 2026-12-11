from __future__ import annotations

import builtins
import os
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.neighbors import BallTree, NearestNeighbors
from torch.utils.data import Dataset

from src.data.image_lookup import IMAGE_LOOKUP_LEGACY, resolve_poi_image_files
from src.data.schemas import report_to_dict, validate_poi_frame, validate_void_frame


def _safe_print(message: Any) -> None:
    try:
        builtins.print(message)
    except UnicodeEncodeError:
        builtins.print(str(message).encode("ascii", errors="replace").decode("ascii"))


print = _safe_print


class POIDataset(Dataset):
    """Canonical POI dataset loader used by the legacy baseline.

    The public item/collate keys are preserved for compatibility. Phase 0.5
    adds schema validation and per-node modality masks so placeholders are not
    treated as observed modalities by future graph code.
    """

    MAX_IMAGES = 5

    def __init__(
        self,
        csv_file: str,
        image_transform=None,
        image_dir: str | None = None,
        image_lookup_mode: str = IMAGE_LOOKUP_LEGACY,
        void_csv_file: str | None = None,
        geom_image_dir: str | None = None,
        void_geom_image_dir: str | None = None,
    ):
        self.data = pd.read_csv(csv_file)
        self.validation_report = validate_poi_frame(self.data, name=os.path.basename(str(csv_file)))
        if not self.validation_report.is_valid:
            raise ValueError(f"Invalid POI schema: {report_to_dict(self.validation_report)}")

        if "Source" in self.data.columns:
            self.data = self.data[~self.data["Source"].astype(str).str.contains("void")].reset_index(drop=True)

        self.image_transform = image_transform
        self.image_dir = image_dir
        self.image_lookup_mode = image_lookup_mode
        self.geom_image_dir = geom_image_dir
        self.void_geom_image_dir = void_geom_image_dir

        if void_csv_file and os.path.exists(void_csv_file):
            self.void_data = pd.read_csv(void_csv_file)
            self.void_validation_report = validate_void_frame(self.void_data, name=os.path.basename(str(void_csv_file)))
            if not self.void_validation_report.is_valid:
                raise ValueError(f"Invalid void schema: {report_to_dict(self.void_validation_report)}")
            print(f"Loaded {len(self.void_data)} void points from {void_csv_file}")
            void_coords_rad = np.deg2rad(self.void_data[["Lat", "Lon"]].values)
            self.void_tree = BallTree(void_coords_rad, metric="haversine")
        else:
            self.void_data = None
            self.void_tree = None
            print("Void CSV not found or not provided.")

        if "image_urls" in self.data.columns and "Image_URL" not in self.data.columns:
            self.data["Image_URL"] = self.data["image_urls"].apply(
                lambda x: str(x).split(",")[0].strip() if pd.notna(x) and x else None
            )

        if "RestaurantID" not in self.data.columns:
            self.data["RestaurantID"] = self.data.get("Place_id", self.data.index)
        self.data["District"] = self.data.get("District", self.data.get("Category", "Unknown"))
        self.data["Category"] = self.data.get("Category", "Unknown")
        self.data["Lat"] = self.data.get("Lat", self.data.get("lat")).astype(np.float32)
        self.data["Lon"] = self.data.get("Lon", self.data.get("lng")).astype(np.float32)

        if len(self.data) == 0:
            self.nearest_indices = np.empty((0, 0), dtype=np.int64)
        else:
            coords = self.data[["Lat", "Lon"]].values
            n_neighbors = min(31, len(self.data))
            nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric="haversine")
            nn_model.fit(np.radians(coords))
            _, indices = nn_model.kneighbors(np.radians(coords))
            self.nearest_indices = indices[:, 1:n_neighbors] if n_neighbors > 1 else indices[:, 0:0]

        print(f"Precomputed nearest neighbors for {len(self.data)} POIs")
        print(f"POIDataset initialized: {len(self.data)} POIs")

    def __len__(self) -> int:
        return len(self.data)

    def _placeholder_images(self) -> list[Image.Image]:
        return [Image.new("RGB", (224, 224), (0, 0, 0)) for _ in range(self.MAX_IMAGES)]

    def _load_multi_images(self, row: pd.Series) -> tuple[list[Image.Image], bool, str, str]:
        images: list[Image.Image] = []
        observed = False
        if not self.image_dir:
            return self._placeholder_images(), False, "", "no_image_dir"

        result = resolve_poi_image_files(row, self.image_dir, mode=self.image_lookup_mode, max_images=self.MAX_IMAGES)
        status = result.status
        for path in list(result.files)[: self.MAX_IMAGES]:
            try:
                images.append(Image.open(path).convert("RGB"))
                observed = True
            except (OSError, ValueError):
                images.append(Image.new("RGB", (224, 224), (0, 0, 0)))
                status = "unreadable"
        while len(images) < self.MAX_IMAGES:
            images.append(Image.new("RGB", (224, 224), (0, 0, 0)))
        return images, observed, result.key_used, status

    def _get_dummy_images(self) -> list[Image.Image]:
        return self._placeholder_images()

    def _load_geom_image(self, global_id, base_dir) -> tuple[Image.Image, bool]:
        if not base_dir or pd.isna(global_id):
            return Image.new("RGB", (224, 224), (17, 17, 17)), False

        geom_path = os.path.join(base_dir, f"{global_id}.png")
        if os.path.exists(geom_path):
            try:
                geom_img = Image.open(geom_path)
                if geom_img.mode in ("RGBA", "LA") or (geom_img.mode == "P" and "transparency" in geom_img.info):
                    alpha = geom_img.convert("RGBA").split()[-1]
                    bg = Image.new("RGB", geom_img.size, (255, 255, 255))
                    bg.paste(geom_img, mask=alpha)
                    geom_img = bg
                else:
                    geom_img = geom_img.convert("RGB")
                return geom_img, True
            except (OSError, ValueError):
                pass
        return Image.new("RGB", (224, 224), (17, 17, 17)), False

    def __getitem__(self, idx: int):
        row = self.data.iloc[idx]
        poi_id = row["RestaurantID"]
        global_id = row.get("Global_ID", f"google_maps_{str(poi_id).replace(':', '_')}")
        coords = torch.tensor([row["Lat"], row["Lon"]], dtype=torch.float32)
        raw_text = row.get("LLM_Input_Text", "")
        text = "" if pd.isna(raw_text) else str(raw_text)

        pil_images, has_image, image_key_used, image_load_status = self._load_multi_images(row)
        tensor_imgs = torch.stack([self.image_transform(img) for img in pil_images]) if self.image_transform else pil_images

        geom_img, has_geom = self._load_geom_image(global_id, self.geom_image_dir)
        tensor_geom = self.image_transform(geom_img) if self.image_transform else geom_img

        poi_dict = {
            "poi_id": str(poi_id),
            "global_id": str(global_id),
            "district": str(row.get("District", "Unknown")),
            "coords": coords,
            "text": text,
            "image": tensor_imgs,
            "geom_image": tensor_geom,
            "category": str(row.get("Category", "Unknown")),
            "poi_image_available": bool(has_image),
            "poi_image_key_used": image_key_used,
            "poi_image_load_status": image_load_status,
            "modality_mask": {
                "text": bool(text.strip()),
                "image": bool(has_image),
                "geom_image": bool(has_geom),
            },
        }

        if self.void_data is not None:
            void_idx = random.randint(0, len(self.void_data) - 1)
            void_row = self.void_data.iloc[void_idx]
            void_global_id = str(void_row["Global_ID"])
            void_coords = torch.tensor([void_row["Lat"], void_row["Lon"]], dtype=torch.float32)

            void_pil_images = self._get_dummy_images()
            void_tensor_imgs = (
                torch.stack([self.image_transform(img) for img in void_pil_images])
                if self.image_transform
                else void_pil_images
            )

            void_geom_img, void_has_geom = self._load_geom_image(void_global_id, self.void_geom_image_dir)
            void_tensor_geom = self.image_transform(void_geom_img) if self.image_transform else void_geom_img

            void_dict = {
                "void_id": void_global_id,
                "void_coords": void_coords,
                "void_text": "Urban void area, vacant land",
                "void_image": void_tensor_imgs,
                "void_geom_image": void_tensor_geom,
                "void_modality_mask": {
                    "text": True,
                    "image": False,
                    "geom_image": bool(void_has_geom),
                },
            }
        else:
            void_dict = {}

        return {"poi": poi_dict, "void": void_dict}

    def get_nearest_poi_data(self, anchor_idx: int, k: int = 30):
        k = min(k, self.nearest_indices.shape[1])
        neighbor_indices = self.nearest_indices[anchor_idx][:k]
        return [self.__getitem__(int(i))["poi"] for i in neighbor_indices]

    def get_nearest_void_data(self, poi_idx, k=16):
        if self.void_tree is None:
            return []
        poi_lat = self.data.iloc[poi_idx]["Lat"]
        poi_lng = self.data.iloc[poi_idx]["Lon"]
        poi_coord_rad = np.deg2rad([[poi_lat, poi_lng]])
        k = min(k, len(self.void_data))
        _, indices = self.void_tree.query(poi_coord_rad, k=k)
        return [self.get_void_item(v_idx) for v_idx in indices[0]]

    def get_void_item(self, idx):
        row = self.void_data.iloc[idx]
        void_global_id = row["Global_ID"]

        void_geom_img, void_has_geom = self._load_geom_image(void_global_id, self.void_geom_image_dir)
        void_tensor_geom = self.image_transform(void_geom_img) if self.image_transform else void_geom_img

        void_pil_images = self._get_dummy_images()
        void_tensor_imgs = (
            torch.stack([self.image_transform(img) for img in void_pil_images])
            if self.image_transform
            else void_pil_images
        )

        return {
            "void_id": void_global_id,
            "coords": torch.tensor([row["Lat"], row["Lon"]], dtype=torch.float),
            "text": "Urban void area, vacant land",
            "image": void_tensor_imgs,
            "geom_image": void_tensor_geom,
            "modality_mask": {
                "text": True,
                "image": False,
                "geom_image": bool(void_has_geom),
            },
        }


def _collate_modality_masks(items: list[dict[str, Any]], key: str = "modality_mask") -> dict[str, torch.Tensor]:
    return {
        mask_name: torch.tensor([bool(item[key][mask_name]) for item in items], dtype=torch.bool)
        for mask_name in ("text", "image", "geom_image")
    }


def custom_collate_fn(batch):
    poi_items = [item["poi"] for item in batch]
    poi_batch = {
        "poi_id": [item["poi_id"] for item in poi_items],
        "global_id": [item["global_id"] for item in poi_items],
        "district": [item["district"] for item in poi_items],
        "coords": torch.stack([item["coords"] for item in poi_items]),
        "text": [item["text"] for item in poi_items],
        "image": torch.stack([item["image"] for item in poi_items])
        if torch.is_tensor(poi_items[0]["image"])
        else [item["image"] for item in poi_items],
        "geom_image": torch.stack([item["geom_image"] for item in poi_items])
        if torch.is_tensor(poi_items[0]["geom_image"])
        else [item["geom_image"] for item in poi_items],
        "category": [item["category"] for item in poi_items],
        "poi_image_available": [bool(item["poi_image_available"]) for item in poi_items],
        "poi_image_key_used": [item["poi_image_key_used"] for item in poi_items],
        "poi_image_load_status": [item["poi_image_load_status"] for item in poi_items],
        "modality_mask": _collate_modality_masks(poi_items),
    }

    if batch[0].get("void") and "void_id" in batch[0]["void"]:
        void_items = [item["void"] for item in batch]
        void_batch = {
            "void_id": [item["void_id"] for item in void_items],
            "coords": torch.stack([item["void_coords"] for item in void_items]),
            "text": [item["void_text"] for item in void_items],
            "image": torch.stack([item["void_image"] for item in void_items])
            if torch.is_tensor(void_items[0]["void_image"])
            else [item["void_image"] for item in void_items],
            "geom_image": torch.stack([item["void_geom_image"] for item in void_items])
            if torch.is_tensor(void_items[0]["void_geom_image"])
            else [item["void_geom_image"] for item in void_items],
            "modality_mask": _collate_modality_masks(void_items, key="void_modality_mask"),
        }
    else:
        void_batch = {}

    return {"poi": poi_batch, "void": void_batch}
