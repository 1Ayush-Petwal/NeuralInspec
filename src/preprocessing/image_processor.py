"""
Image preprocessing pipeline for forgery detection — including Error Level Analysis (ELA).
"""

from __future__ import annotations
import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


class ImageProcessor:
    """Prepares document images for CNN-based forgery detection."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, target_size: Tuple[int, int] = (224, 224), ela_quality: int = 90) -> None:
        self.target_size = target_size  # (H, W)
        self.ela_quality = ela_quality

    def load(self, image_path: Path) -> np.ndarray:
        """Load image from disk and return as RGB uint8 numpy array (H, W, 3)."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def apply_ela(self, image: np.ndarray) -> np.ndarray:
        """
        Generate an Error Level Analysis (ELA) map.

        Re-compresses image to JPEG at ela_quality and computes the amplified
        absolute pixel difference from the original to surface compression artefacts.
        """
        pil_img = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=self.ela_quality)
        buffer.seek(0)
        recompressed = np.array(Image.open(buffer).convert("RGB"))

        ela = np.abs(image.astype(np.float32) - recompressed.astype(np.float32))
        # Amplify and clip to [0, 255]
        ela = np.clip(ela * (255.0 / (ela.max() + 1e-8)), 0, 255).astype(np.uint8)
        return ela

    def resize_and_normalize(self, image: np.ndarray) -> np.ndarray:
        """Resize to (H, W) and apply ImageNet mean/std normalisation (float32, CHW)."""
        resized = cv2.resize(image, (self.target_size[1], self.target_size[0]))
        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - self.IMAGENET_MEAN) / self.IMAGENET_STD
        return normalized.transpose(2, 0, 1)  # HWC -> CHW

    def process(self, image_path: Path, use_ela: bool = True) -> np.ndarray:
        """Full pipeline: load -> optional ELA -> resize -> normalize."""
        image = self.load(image_path)
        if use_ela:
            image = self.apply_ela(image)
        return self.resize_and_normalize(image)
