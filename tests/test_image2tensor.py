import unittest

import torch
from PIL import Image
from transformers import SiglipImageProcessor

from model.model_vlm import MiniMindVLM


class TestImageInput(unittest.TestCase):
    def test_training_matches_rgb_evaluation(self):
        processor = SiglipImageProcessor(size={"height": 32, "width": 32}, do_convert_rgb=None)
        for mode in ("L", "P", "CMYK", "RGB", "RGBA", "LA"):
            with self.subTest(mode=mode):
                image = Image.new(mode, (19, 17), 73)
                expected = processor(images=image.convert("RGB"), return_tensors="pt")
                actual = MiniMindVLM.image2tensor(image, processor)
                torch.testing.assert_close(actual["pixel_values"], expected["pixel_values"])


if __name__ == "__main__":
    unittest.main()
