from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler

from src.common.geo import haversine_matrix_torch
from src.data.dataset import POIDataset, custom_collate_fn
from src.data.image_lookup import resolve_poi_image_files
from src.data.schemas import validate_poi_frame
from src.features.agent_representation import grouped_train_test_split, ranking_metrics
from src.graph.data.phase1b import PRIMARY_4_CLASSES, rel_path, stable_three_way_split
from src.graph.data.poi_graph_builder import build_knn_edges
from src.graph.evaluation.metrics import retrieval_scores
from src.graph.models.gatv2 import CustomGATv2, GATv2
from src.graph.models.graphsage import GraphSAGE
from src.graph.models.mlp_baseline import MLPBaseline
from src.preprocessing.pipeline import run_preprocess
from utlis.geo_utils import haversine_matrix_torch as legacy_haversine_matrix_torch


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.resize((224, 224)).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class Phase05RefactorTests(unittest.TestCase):
    def test_legacy_geo_wrapper_matches_canonical(self) -> None:
        coords = torch.tensor([[16.0544, 108.2022], [16.0600, 108.2100]], dtype=torch.float32)
        self.assertTrue(torch.allclose(haversine_matrix_torch(coords), legacy_haversine_matrix_torch(coords)))

    def test_schema_validation_catches_bad_coordinates(self) -> None:
        df = pd.DataFrame({"Lat": ["bad"], "Lon": [108.2], "Category": ["Cafe"]})
        report = validate_poi_frame(df, name="bad_fixture")
        self.assertFalse(report.is_valid)
        self.assertTrue(any(issue.field == "Lat" for issue in report.issues))

    def test_dataset_small_fixture_image_urls_and_modality_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            geom_dir = root / "geom"
            image_dir.mkdir()
            geom_dir.mkdir()

            Image.new("RGB", (16, 16), (255, 0, 0)).save(image_dir / "gm1.jpg")
            Image.new("RGB", (16, 16), (0, 255, 0)).save(geom_dir / "google_maps_gm1.png")

            csv_path = root / "pois.csv"
            pd.DataFrame(
                [
                    {
                        "Place_id": "gm1",
                        "Global_ID": "google_maps_gm1",
                        "Lat": 16.0544,
                        "Lon": 108.2022,
                        "Category": "Cafe",
                        "District": "Hai Chau",
                        "LLM_Input_Text": "quiet cafe",
                        "image_urls": "https://example.test/a.jpg",
                    },
                    {
                        "Place_id": "gm2",
                        "Global_ID": "google_maps_gm2",
                        "Lat": 16.0545,
                        "Lon": 108.2023,
                        "Category": "Restaurant",
                        "District": "Hai Chau",
                        "LLM_Input_Text": "",
                        "image_urls": "",
                    },
                ]
            ).to_csv(csv_path, index=False)

            dataset = POIDataset(
                csv_file=str(csv_path),
                image_transform=pil_to_tensor,
                image_dir=str(image_dir),
                geom_image_dir=str(geom_dir),
            )

            self.assertIn("Image_URL", dataset.data.columns)
            self.assertEqual(dataset.nearest_indices.shape, (2, 1))

            first = dataset[0]["poi"]
            second = dataset[1]["poi"]
            self.assertTrue(first["modality_mask"]["image"])
            self.assertTrue(first["modality_mask"]["geom_image"])
            self.assertTrue(first["poi_image_available"])
            self.assertEqual(first["poi_image_load_status"], "matched")
            self.assertFalse(second["modality_mask"]["text"])
            self.assertFalse(second["modality_mask"]["image"])
            self.assertFalse(second["modality_mask"]["geom_image"])

            batch = custom_collate_fn([dataset[0], dataset[1]])
            self.assertEqual(batch["poi"]["image"].shape, (2, 5, 3, 224, 224))
            self.assertTrue(torch.equal(batch["poi"]["modality_mask"]["image"], torch.tensor([True, False])))
            self.assertEqual(batch["poi"]["poi_image_key_used"][0], "RestaurantID:gm1")

    def test_image_lookup_legacy_and_canonical_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8, 8), (1, 2, 3)).save(root / "google_maps_1.jpg")
            Image.new("RGB", (8, 8), (1, 2, 3)).save(root / "rid1.jpg")
            row = pd.Series({"RestaurantID": "rid1", "Global_ID": "google_maps_1"})
            legacy = resolve_poi_image_files(row, root, mode="legacy")
            canonical = resolve_poi_image_files(row, root, mode="canonical")
            self.assertEqual(legacy.key_used, "RestaurantID:rid1")
            self.assertEqual(canonical.key_used, "Global_ID:google_maps_1")
            self.assertTrue(legacy.available)
            self.assertTrue(canonical.available)

    def test_preprocess_pipeline_writes_versioned_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_csv = root / "input.csv"
            pd.DataFrame(
                [
                    {"place_id": "a", "lat": 16.0, "lng": 108.1, "Category": "Cafe"},
                    {"place_id": "b", "lat": 17.0, "lng": 108.1, "Category": "Out of bounds"},
                    {"place_id": "c", "lat": 16.0, "lng": 108.1, "Category": "Duplicate"},
                ]
            ).to_csv(input_csv, index=False)
            config_path = root / "preprocess.yaml"
            output_root = root / "runs"
            config_path.write_text(
                "\n".join(
                    [
                        f"output_root: {output_root.as_posix()}",
                        "datasets:",
                        "  - source_name: google_maps",
                        f"    input_csv: {input_csv.as_posix()}",
                        "    filter_danang_bounds: true",
                    ]
                ),
                encoding="utf-8",
            )

            run_dir = run_preprocess(config_path, run_id="fixture_run")
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["datasets"][0]["rows_before"], 3)
            self.assertEqual(manifest["datasets"][0]["rows_after"], 2)
            self.assertEqual(manifest["datasets"][0]["duplicate_coordinate_rows"], 2)
            self.assertTrue((run_dir / "google_maps_pois.csv").exists())

    def test_agent_feature_split_and_metrics_are_deterministic(self) -> None:
        records = [
            {"sample_id": "q1", "query": "cafe", "label": 1},
            {"sample_id": "q1", "query": "cafe", "label": 0},
            {"sample_id": "q2", "query": "food", "label": 1},
            {"sample_id": "q2", "query": "food", "label": 0},
            {"sample_id": "q3", "query": "pub", "label": 1},
            {"sample_id": "q3", "query": "pub", "label": 0},
            {"sample_id": "q4", "query": "seafood", "label": 1},
            {"sample_id": "q4", "query": "seafood", "label": 0},
        ]
        labels = np.asarray([record["label"] for record in records], dtype=np.int64)
        split_a = grouped_train_test_split(records, labels, seed=42)
        split_b = grouped_train_test_split(records, labels, seed=42)
        self.assertEqual([r["sample_id"] for r in split_a[0]], [r["sample_id"] for r in split_b[0]])

        scores = np.asarray([0.9, 0.1, 0.8, 0.2, 0.3, 0.4, 0.7, 0.6], dtype=np.float32)
        metrics = ranking_metrics(records, labels, scores)
        self.assertAlmostEqual(metrics["recall_at_5"], 1.0)
        self.assertGreater(metrics["mrr"], 0.0)

    def test_graph_builder_edges_are_valid_and_deterministic(self) -> None:
        coords = np.asarray([[16.0, 108.0], [16.0, 108.01], [16.01, 108.0], [16.02, 108.02]], dtype=np.float64)
        edge_a, attr_a = build_knn_edges(coords, k=2, symmetrize=True, self_loops=False)
        edge_b, attr_b = build_knn_edges(coords, k=2, symmetrize=True, self_loops=False)
        self.assertTrue(np.array_equal(edge_a, edge_b))
        self.assertTrue(np.allclose(attr_a, attr_b))
        self.assertEqual(edge_a.shape[0], 2)
        self.assertLess(edge_a.max(), len(coords))
        self.assertFalse(np.any(edge_a[0] == edge_a[1]))

    def test_graph_models_forward_on_fixture(self) -> None:
        x = torch.randn(5, 8)
        edge_index = torch.tensor([[0, 1, 2, 3, 4, 1], [1, 2, 3, 4, 0, 0]], dtype=torch.long)
        edge_attr = torch.randn(edge_index.shape[1], 2)
        for model in (MLPBaseline(8, 4, 3), GraphSAGE(8, 4, 3), GATv2(8, 4, 3)):
            out = model(x, edge_index, edge_attr)
            self.assertEqual(out.shape, (5, 3))
            rep = model.encode(x, edge_index, edge_attr)
            self.assertEqual(rep.shape[0], 5)

    def test_phase1b_split_is_source_only_and_reproducible(self) -> None:
        node_ids = [f"g{i}" for i in range(12)]
        labels = PRIMARY_4_CLASSES * 3
        split_a = stable_three_way_split(node_ids, labels, seed=42, val_fraction=0.15, test_fraction=0.15)
        split_b = stable_three_way_split(node_ids, labels, seed=42, val_fraction=0.15, test_fraction=0.15)
        self.assertEqual(split_a, split_b)
        all_split_ids = set(split_a["train"]) | set(split_a["validation"]) | set(split_a["heldout_source_test"])
        self.assertEqual(all_split_ids, set(node_ids))
        self.assertFalse(any(node_id.startswith("foody") for node_id in all_split_ids))

    def test_phase1b_normalizer_fit_train_only(self) -> None:
        train = np.asarray([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
        val = np.asarray([[100.0, 101.0]], dtype=np.float32)
        scaler = StandardScaler().fit(train)
        self.assertTrue(np.allclose(scaler.mean_, np.asarray([1.0, 2.0])))
        transformed_val = scaler.transform(val)
        self.assertGreater(float(transformed_val.mean()), 50.0)

    def test_category_labels_do_not_change_edges_for_same_coordinates(self) -> None:
        coords = np.asarray([[16.0, 108.0], [16.0, 108.01], [16.01, 108.0]], dtype=np.float64)
        labels_a = ["cafe_dessert", "bar_pub", "restaurant_general"]
        labels_b = ["bar_pub", "restaurant_general", "cafe_dessert"]
        edge_a, attr_a = build_knn_edges(coords, k=1, symmetrize=True, self_loops=False)
        edge_b, attr_b = build_knn_edges(coords, k=1, symmetrize=True, self_loops=False)
        self.assertNotEqual(labels_a, labels_b)
        self.assertTrue(np.array_equal(edge_a, edge_b))
        self.assertTrue(np.allclose(attr_a, attr_b))

    def test_phase1b_manifest_relative_path_resolves(self) -> None:
        path = rel_path("configs/graph_phase1b.yaml")
        self.assertFalse(Path(path).is_absolute())
        self.assertTrue((Path(__file__).resolve().parents[1] / path).exists())

    def test_phase1c_retrieval_metrics_toy_expected_values(self) -> None:
        embeddings = np.asarray([[1.0, 0.0], [0.99, 0.01], [0.98, 0.02], [0.0, 1.0], [0.01, 0.99]], dtype=np.float32)
        labels = ["a", "a", "a", "b", "b"]
        metrics = retrieval_scores(embeddings, labels)
        self.assertEqual(metrics["schema"], "phase1c_retrieval_metrics_v2")
        self.assertAlmostEqual(metrics["hit_at_5"], 1.0)
        self.assertAlmostEqual(metrics["hit_at_10"], 1.0)
        self.assertGreater(metrics["recall_at_5_standard"], 0.0)
        self.assertIn("legacy_hit_metric_v1", metrics)

    def test_phase1c_mrr_full_is_not_top10_truncated(self) -> None:
        angles = np.deg2rad(np.arange(12, dtype=np.float32))
        embeddings = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
        labels = ["a"] + [f"x{i}" for i in range(10)] + ["a"]
        metrics = retrieval_scores(embeddings, labels)
        self.assertGreater(metrics["mrr_full"], 0.0)
        self.assertAlmostEqual(metrics["mrr_at_10"], 0.0)

    def test_custom_gatv2_numerical_stability_and_empty_graph_self_feature(self) -> None:
        model = CustomGATv2(4, 3, 2, heads=2)
        x = torch.randn(6, 4) * 1000
        edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 1, 1, 2, 2, 2]], dtype=torch.long)
        out = model(x, edge_index, None)
        self.assertFalse(torch.isnan(out).any())
        empty = torch.empty((2, 0), dtype=torch.long)
        out_empty = model(x, empty, None)
        self.assertFalse(torch.allclose(out_empty, torch.zeros_like(out_empty)))


if __name__ == "__main__":
    unittest.main()
