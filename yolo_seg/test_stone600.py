"""Small CPU checks for the Stone study transforms and model."""
import unittest

import numpy as np
from PIL import Image
import torch

from stone600_expand import prepare_image, propose_masks
from stone600_train import StoneUNet, letterbox, patch, predict


class StoneStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_patch_preserves_single_pixel(self):
        image = np.zeros((301, 403), dtype="uint8")
        mask = np.zeros_like(image)
        mask[150, 200] = 1
        x, y = patch(image, mask, (150, 200))
        self.assertEqual(x.shape, (192, 192))
        self.assertEqual(y.sum(), 1)
        _, scaled, _ = letterbox(image, mask, 384)
        self.assertGreater(scaled.sum(), 0)

    def test_model_and_inference_shapes(self):
        model = StoneUNet().eval()
        image = np.zeros((71, 113), dtype="uint8")
        with torch.inference_mode():
            self.assertEqual(model(torch.zeros(1, 1, 96, 96)).shape, (1, 96, 96))
        for arm in ("full", "patch"):
            self.assertEqual(predict(model, image, arm, "cpu").shape, image.shape)

    def test_teacher_restores_each_image(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.zeros((len(x), 4, *x.shape[-2:]))
        images = [Image.new("L", (90, 70)), Image.new("L", (63, 91))]
        tensor, _ = prepare_image(images[0], 128)
        self.assertEqual(tensor.shape, (1, 128, 128))
        results = propose_masks(Constant(), images, [1, 2], 128, [0, 2, -2, 2], "cpu")
        self.assertEqual([a.shape for a in results], [(70, 90), (91, 63)])
        self.assertGreater(results[0].mean(), .5)
        self.assertLess(results[1].mean(), .5)


if __name__ == "__main__":
    unittest.main()
