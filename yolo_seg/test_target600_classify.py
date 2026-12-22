"""Synthetic checks for classifier evaluation and preprocessing."""
import unittest

from PIL import Image
import torch

from target600_classify import metrics, transforms_for


class ClassificationTests(unittest.TestCase):
    def test_metrics_keep_all_classes(self):
        result = metrics([0, 1, 2, 3], [0, 1, 2, 3])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(len(result["confusion_matrix"]), 4)

    def test_validation_transform_is_deterministic(self):
        params = {"resize_size": 224, "image_size": 192, "interpolation": "bilinear",
                  "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
        transform = transforms_for(params, False)
        image = Image.new("RGB", (310, 250), "gray")
        first, second = transform(image), transform(image)
        self.assertEqual(tuple(first.shape), (3, 192, 192))
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
