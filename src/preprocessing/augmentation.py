"""
Albumentations augmentation pipelines for training and validation.
"""

from __future__ import annotations
import albumentations as A
from albumentations.pytorch import ToTensorV2


class AugmentationPipeline:
    """Builds forgery-aware train/val augmentation pipelines via Albumentations."""

    _MEAN = (0.485, 0.456, 0.406)
    _STD = (0.229, 0.224, 0.225)

    def __init__(self, image_size: int = 224) -> None:
        self.image_size = image_size

    def train_pipeline(self) -> A.Compose:
        """
        Return the training augmentation pipeline.

        Includes forgery-aware transforms:
        - JPEG compression noise to simulate re-saved manipulated images
        - Random horizontal/vertical flip and rotation
        - Perspective distortion for document layout variation
        - Brightness/contrast jitter for scanner/lighting variation
        """
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.3),
            A.Perspective(scale=(0.05, 0.1), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.ImageCompression(quality_lower=60, quality_upper=95, p=0.4),
            A.Normalize(mean=self._MEAN, std=self._STD),
            ToTensorV2(),
        ])

    def val_pipeline(self) -> A.Compose:
        """Return a deterministic validation pipeline: resize + normalize only."""
        return A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize(mean=self._MEAN, std=self._STD),
            ToTensorV2(),
        ])
