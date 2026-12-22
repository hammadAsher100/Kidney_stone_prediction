"""Synthetic, CPU-only regression tests. No patient images or downloads are used."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from common import labelme_polygons, polygon_error, yolo_polygons
from auto_annotate_to_labelme import extract_shapes
from convert_labelme_to_yolo import read_manifest

HERE = Path(__file__).resolve().parent


class GeometryTests(unittest.TestCase):
    def test_geometry(self):
        self.assertIsNone(polygon_error([(0, 0), (5, 0), (2, 4)], 5, 5))
        self.assertIsNotNone(polygon_error([(0, 0), (4, 4), (0, 4), (4, 0)], 5, 5))
        self.assertIsNotNone(polygon_error([(0, 0), (1, 1), (2, 2)], 5, 5))
        with self.assertRaises(ValueError):
            yolo_polygons("1 nan 0 1 0 0 1")
        with self.assertRaises(ValueError):
            yolo_polygons("0 0 0 1 0 0 1")
        data = {"imageWidth": 10, "imageHeight": 10, "shapes": [
            {"label": "cyst", "shape_type": "polygon", "points": [[-1, 1], [5, 1], [2, 5]]},
            {"label": "unknown", "points": []}]}
        polygons, warnings = labelme_polygons(data, 10, 10, clamp=True)
        self.assertEqual(polygons[0][1][0], (0.0, 1.0))
        self.assertEqual(len(warnings), 2)

    def test_low_confidence_and_small_masks(self):
        class Tensor:
            def __init__(self, a): self.a = np.asarray(a)
            def cpu(self): return self
            def numpy(self): return self.a
        class Boxes:
            cls = Tensor([1, 3])
            conf = Tensor([0.3, 0.9])
            def __len__(self): return 2
        class Masks:
            data = Tensor(np.stack([np.pad(np.ones((8, 8)), 4), np.eye(16)]))
        class Result:
            boxes, masks = Boxes(), Masks()
        shapes, reasons = extract_shapes(Result(), 16, 16, 20, .002, .5)
        self.assertEqual(shapes[0]["label"], "Cyst")
        self.assertTrue(any("confidence" in r for r in reasons))
        self.assertTrue(any("area" in r for r in reasons))


class PipelineTests(unittest.TestCase):
    def test_frozen_manifest_protects_partitions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"splits.csv"
            header = "relative_path,class,group_id,split,is_duplicate_excluded,exclusion_reason\n"
            path.write_text(header + "images/Cyst/a.jpg,Cyst,g1,train,false,none\n"
                            "images/Cyst/b.jpg,Cyst,g1,test,false,none\n"
                            "images/Cyst/c.jpg,Cyst,,,true,identical_copy\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_manifest(path, True)
            path.write_text(header + "images/Cyst/a.jpg,Cyst,g1,train,false,none\n"
                            "images/Cyst/c.jpg,Cyst,,,true,identical_copy\n", encoding="utf-8")
            self.assertEqual(len(read_manifest(path, True)), 2)

    def test_conversion_and_qa(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, annotations = root/"images", root/"annotations"
            for ci, cls in enumerate(("Normal", "Cyst", "Tumor", "Stone")):
                (images/cls).mkdir(parents=True)
                (annotations/cls).mkdir(parents=True)
                for i in range(5):
                    name = f"{cls}_{i}"
                    Image.new("RGB", (32, 32), (ci*50, i*40, 10)).save(images/cls/f"{name}.png")
                    if cls != "Normal":
                        data = {"imagePath": name+".png", "imageWidth": 32, "imageHeight": 32,
                                "shapes": [{"label": cls.lower(), "shape_type": "polygon",
                                            "points": [[3, 3], [14, 3], [10, 14]]}]}
                        (annotations/cls/f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
            dataset = root/"dataset"
            subprocess.run([sys.executable, str(HERE/"convert_labelme_to_yolo.py"), "--images", str(images),
                            "--annotations", str(annotations), "--out", str(dataset)], check=True)
            summary = json.loads((dataset/"conversion_summary.json").read_text())
            for cls in ("Normal", "Cyst", "Tumor", "Stone"):
                self.assertEqual(summary["counts"]["train"][cls], 4)
                self.assertEqual(summary["counts"]["val"][cls], 1)
            subprocess.run([sys.executable, str(HERE/"validate_annotations.py"), "--dataset", str(dataset),
                            "--out", str(root/"qa")], check=True)
            self.assertFalse(json.loads((root/"qa/qa_summary.json").read_text())["errors"])
            subprocess.run([sys.executable, str(HERE/"validate_annotations.py"), "--images", str(images),
                            "--annotations", str(annotations), "--out", str(root/"qa_labelme")], check=True)
            raw_qa = json.loads((root/"qa_labelme/qa_summary.json").read_text())
            self.assertFalse(raw_qa["errors"])
            self.assertEqual(raw_qa["normal_background_without_json"], 5)
            with (dataset/"manifest.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 20)
            again = subprocess.run([sys.executable, str(HERE/"convert_labelme_to_yolo.py"),
                                    "--images", str(images), "--annotations", str(annotations),
                                    "--out", str(dataset)], capture_output=True)
            self.assertNotEqual(again.returncode, 0)


if __name__ == "__main__":
    unittest.main()
