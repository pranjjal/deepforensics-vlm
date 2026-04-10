"""
Forensics-aware data augmentation pipeline.

Standard augmentations can destroy the subtle artifacts that make deepfakes
detectable. These transforms are designed to preserve forensic signals while
still providing enough variance for generalization.
"""

import random
import numpy as np
import cv2
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Standard transforms
# ---------------------------------------------------------------------------

def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """Training transforms — moderate augmentation, preserves artifacts."""
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_val_transform(image_size: int = 224) -> transforms.Compose:
    """Validation / test transforms — no augmentation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


# ---------------------------------------------------------------------------
# Forensics-specific augmentations
# ---------------------------------------------------------------------------

class JPEGCompression:
    """
    Simulate JPEG compression artifacts.

    Many platforms re-encode uploaded media, partially destroying GAN artifacts.
    Training with this helps the model be robust to post-processing.
    """

    def __init__(self, quality_range: Tuple[int, int] = (50, 95), p: float = 0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        quality = random.randint(*self.quality_range)
        import io
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class GaussianNoiseAugment:
    """Add Gaussian noise — simulates transmission / sensor noise."""

    def __init__(self, std_range: Tuple[float, float] = (0.001, 0.02), p: float = 0.3):
        self.std_range = std_range
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor
        std = random.uniform(*self.std_range)
        return torch.clamp(tensor + torch.randn_like(tensor) * std, -1.0, 1.0)


class ElasticDistortion:
    """
    Elastic deformation — preserves face identity but distorts pixel-level artifacts.
    Used only lightly so global structure is preserved.
    """

    def __init__(self, alpha: float = 10.0, sigma: float = 3.0, p: float = 0.2):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        img_np = np.array(img).astype(np.float32)
        h, w = img_np.shape[:2]

        dx = cv2.GaussianBlur(
            np.random.randn(h, w).astype(np.float32) * self.alpha,
            (0, 0), self.sigma
        )
        dy = cv2.GaussianBlur(
            np.random.randn(h, w).astype(np.float32) * self.alpha,
            (0, 0), self.sigma
        )

        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        distorted = cv2.remap(img_np, map_x, map_y, cv2.INTER_LINEAR)
        return Image.fromarray(distorted.astype(np.uint8))


class FaceBlendingAugment:
    """
    Simulates face blending boundaries — forces the model to detect
    blending artifacts that appear in many forgery methods.
    """

    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        img_np = np.array(img).astype(np.float32)
        h, w = img_np.shape[:2]

        # Create a random elliptical mask and blend two random crops
        mask = np.zeros((h, w), dtype=np.float32)
        cx, cy = w // 2, h // 2
        rx, ry = random.randint(w // 4, w // 2), random.randint(h // 4, h // 2)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)

        # Use a slightly shifted version as the "donor"
        shift_x = random.randint(-20, 20)
        shift_y = random.randint(-20, 20)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        donor = cv2.warpAffine(img_np, M, (w, h))

        # Feather the mask
        mask = cv2.GaussianBlur(mask, (21, 21), 10)
        mask = mask[:, :, np.newaxis]

        blended = img_np * mask + donor * (1 - mask)
        return Image.fromarray(blended.astype(np.uint8))


def get_forensics_train_transform(image_size: int = 224) -> transforms.Compose:
    """
    Full forensics-aware training pipeline.
    Combines standard + forensics-specific augmentations.
    """
    return transforms.Compose([
        ElasticDistortion(p=0.2),
        JPEGCompression(quality_range=(60, 95), p=0.5),
        FaceBlendingAugment(p=0.1),
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
