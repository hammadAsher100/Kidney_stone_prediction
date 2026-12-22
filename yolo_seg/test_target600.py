"""Small synthetic checks for the target-600 study. No patient images are opened."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from target600_evaluate import measure, summarize
from target600_propose import diverse_order, polygon_agreement
from target600_assemble import assemble
from target600_data import FIELDS, write_dataset, write_item
from common import image_info, read_json, write_csv


class Target600Tests(unittest.TestCase):
    def test_group_order_is_repeatable_and_interleaved(self):
        rows = [{"source": str(i), "group_id": str(i // 3)} for i in range(9)]
        ordered = diverse_order(rows, 42)
        self.assertEqual(ordered, diverse_order(rows, 42))
        self.assertEqual(len({r["group_id"] for r in ordered[:3]}), 3)
        self.assertEqual({r["source"] for r in ordered}, {r["source"] for r in rows})

    def test_polygon_agreement_preserves_small_foreground(self):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:8, 5:8] = 3
        polygons = [(3, [(5., 5.), (7., 5.), (7., 7.), (5., 7.)])]
        self.assertEqual(polygon_agreement(mask, polygons, 3), 1)

    def test_metrics_include_false_positives_on_normal(self):
        truth = np.zeros((8, 8), dtype=np.uint8)
        truth[2:4, 2:4] = 3
        pred = truth.copy()
        pred[6, 6] = 3
        scores = measure(pred, truth, 3)
        self.assertEqual((scores["tp"], scores["fp"], scores["fn"]), (4, 1, 0))
        rows = [{"lesion": "Stone", "image_class": "Stone", **scores},
                {"lesion": "Stone", "image_class": "Normal", **measure(pred, np.zeros_like(truth), 3)}]
        result = summarize(rows)["classes"]["Stone"]
        self.assertEqual(result["normal_false_positive_pixels"], 5)
        self.assertEqual(result["overlap_detection_sensitivity"], 1)

    def test_assembly_preserves_small_polygon_pixel_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed, proposals, out = root / "seed", root / "proposals", root / "expanded"
            seed.mkdir()
            proposals.mkdir()
            image = root / "source.png"
            Image.new("RGB", (881, 714), "gray").save(image)
            _, _, file_hash, pixel_hash = image_info(image)
            points = [(310., 441.), (308., 441.), (308., 444.)]
            raster = Image.new("L", (881, 714))
            ImageDraw.Draw(raster).polygon(points, fill=1)
            row = write_item(seed, image, "images/Cyst/source.png", "Cyst", "train", "group-a",
                             np.asarray(raster), [(1, points)], "synthetic", "high_proxy", file_hash, pixel_hash)
            write_dataset(seed, [row], {})
            write_csv(proposals / "accepted.csv", FIELDS, [])
            assemble(seed, proposals, out, 600)
            result = read_json(out / row["annotation"])
            self.assertEqual(result["shapes"][0]["points"], [list(p) for p in points])


if __name__ == "__main__":
    unittest.main()
