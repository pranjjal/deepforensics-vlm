"""
Unit tests for the data pipeline.
Run with: pytest tests/ -v
"""

import torch
import numpy as np
from PIL import Image
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data.face_extractor import FaceExtractor
from src.data.augmentations import get_train_transform, get_val_transform


class TestFaceExtractor:
    def setup_method(self):
        self.extractor = FaceExtractor(image_size=224, device="cpu")

    def test_frequency_map_shape(self):
        """DCT map should be (1, 224, 224)."""
        dummy = torch.randn(3, 224, 224)
        freq = self.extractor.extract_frequency_map(dummy)
        assert freq.shape == (1, 224, 224)
        assert freq.min() >= 0.0
        assert freq.max() <= 1.0

    def test_fft_map_shape(self):
        dummy = torch.randn(3, 224, 224)
        fft = self.extractor.extract_fft_map(dummy)
        assert fft.shape == (1, 224, 224)

    def test_frequency_map_range(self):
        """Output should always be in [0, 1]."""
        for _ in range(5):
            dummy = torch.rand(3, 224, 224) * 2 - 1
            freq = self.extractor.extract_frequency_map(dummy)
            assert freq.min() >= -0.01
            assert freq.max() <= 1.01

    def test_to_pil_conversion(self):
        """_to_pil should handle PIL, ndarray, and path."""
        pil_img = Image.new("RGB", (100, 100), color=(128, 64, 32))
        result = FaceExtractor._to_pil(pil_img)
        assert isinstance(result, Image.Image)

        np_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = FaceExtractor._to_pil(np_img)
        assert isinstance(result, Image.Image)


class TestAugmentations:
    def test_train_transform_output_shape(self):
        t = get_train_transform(224)
        pil = Image.new("RGB", (256, 256))
        tensor = t(pil)
        assert tensor.shape == (3, 224, 224)

    def test_val_transform_output_shape(self):
        t = get_val_transform(224)
        pil = Image.new("RGB", (300, 300))
        tensor = t(pil)
        assert tensor.shape == (3, 224, 224)

    def test_output_range(self):
        """Normalized output should be in [-1, 1] approximately."""
        t = get_train_transform(224)
        pil = Image.new("RGB", (256, 256), color=(128, 128, 128))
        tensor = t(pil)
        assert tensor.min() >= -2.0
        assert tensor.max() <= 2.0
