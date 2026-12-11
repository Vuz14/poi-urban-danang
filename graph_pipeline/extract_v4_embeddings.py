from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data.dataset import POIDataset, custom_collate_fn
from src.encoder.multimodal_encoder import MultimodalEncoder
from src.graph.data.category_mapping import load_category_mapping, map_category
from src.graph.data.poi_graph_builder import sha256_file


DEFAULT_CHECKPOINT = PROJECT_ROOT / "results/phase_0_5/v4_current_final_20260726_003617/models_saved/multimodal_best.pth"
MAPPING_PATH = PROJECT_ROOT / "configs/category_mapping_v1.yaml"


def transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def collect_domain(
    domain: str,
    csv_path: str,
    image_dir: str,
    geom_dir: str,
    model: MultimodalEncoder,
    device: str,
    image_lookup_mode: str,
    mapping: dict,
) -> dict:
    dataset = POIDataset(
        csv_file=csv_path,
        image_transform=transform(),
        image_dir=image_dir,
        image_lookup_mode=image_lookup_mode,
        geom_image_dir=geom_dir,
    )
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn, num_workers=config.DATA_LOADER_WORKERS)
    embeddings: list[np.ndarray] = []
    node_ids: list[str] = []
    source_domain: list[str] = []
    canonical_labels: list[str] = []
    original_categories: list[str] = []
    lat_values: list[float] = []
    lon_values: list[float] = []
    image_available: list[bool] = []
    text_available: list[bool] = []
    geom_available: list[bool] = []
    image_keys: list[str] = []
    image_status: list[str] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            poi = batch["poi"]
            images = poi["image"].to(device) if isinstance(poi["image"], torch.Tensor) else poi["image"]
            geom = poi["geom_image"].to(device)
            features = model(geom_images=geom, images=images, texts=poi["text"])
            embeddings.append(features.detach().cpu().numpy().astype(np.float32))
            node_ids.extend(poi["global_id"])
            source_domain.extend([domain] * len(poi["global_id"]))
            original_categories.extend(poi["category"])
            canonical_labels.extend([map_category(cat, mapping)[0] for cat in poi["category"]])
            lat_values.extend([float(v[0]) for v in poi["coords"].detach().cpu().numpy()])
            lon_values.extend([float(v[1]) for v in poi["coords"].detach().cpu().numpy()])
            image_available.extend([bool(v) for v in poi["poi_image_available"]])
            image_keys.extend([str(v) for v in poi["poi_image_key_used"]])
            image_status.extend([str(v) for v in poi["poi_image_load_status"]])
            text_available.extend([bool(v) for v in poi["modality_mask"]["text"].detach().cpu().numpy()])
            geom_available.extend([bool(v) for v in poi["modality_mask"]["geom_image"].detach().cpu().numpy()])
    return {
        "embedding": np.vstack(embeddings).astype(np.float32),
        "node_id": np.asarray(node_ids, dtype=object),
        "source_domain": np.asarray(source_domain, dtype=object),
        "canonical_label": np.asarray(canonical_labels, dtype=object),
        "original_category": np.asarray(original_categories, dtype=object),
        "lat": np.asarray(lat_values, dtype=np.float32),
        "lon": np.asarray(lon_values, dtype=np.float32),
        "poi_image_available": np.asarray(image_available, dtype=bool),
        "text_available": np.asarray(text_available, dtype=bool),
        "geom_image_available": np.asarray(geom_available, dtype=bool),
        "poi_image_key_used": np.asarray(image_keys, dtype=object),
        "poi_image_load_status": np.asarray(image_status, dtype=object),
    }


def save_artifact(path: Path, arrays: dict) -> str:
    np.savez_compressed(path, **arrays)
    return sha256_file(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--image-lookup-mode", default=config.IMAGE_LOOKUP_MODE, choices=["legacy", "canonical"])
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime(f"v4_embeddings_{args.image_lookup_mode}_%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "results" / "phase_1a" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    checkpoint = checkpoint.resolve()
    mapping = load_category_mapping(MAPPING_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultimodalEncoder(embed_dim=config.EMBEDDING_DIM, version=4).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))

    artifacts = {}
    for domain, csv_path, image_dir, geom_dir in [
        ("google_maps", config.TRAIN_CSV, config.TRAIN_IMAGE_DIR, config.TRAIN_GEOM_DIR),
        ("foody", config.TEST_CSV, config.TEST_IMAGE_DIR, config.TEST_GEOM_DIR),
    ]:
        arrays = collect_domain(domain, csv_path, image_dir, geom_dir, model, device, args.image_lookup_mode, mapping)
        path = out_dir / f"{domain}_v4_{args.image_lookup_mode}_embeddings.npz"
        artifacts[domain] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": save_artifact(path, arrays),
            "node_count": int(arrays["embedding"].shape[0]),
            "poi_image_available": int(arrays["poi_image_available"].sum()),
        }
    manifest = {
        "run_id": run_id,
        "command": "python graph_pipeline/extract_v4_embeddings.py",
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": sha256_file(checkpoint),
        "image_lookup_mode": args.image_lookup_mode,
        "mapping": str(MAPPING_PATH.relative_to(PROJECT_ROOT)),
        "mapping_sha256": sha256_file(MAPPING_PATH),
        "artifacts": artifacts,
    }
    (out_dir / "embedding_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
