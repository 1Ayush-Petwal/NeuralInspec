"""
EfficientNet-based CNN for image forgery detection.
"""

from __future__ import annotations
from pathlib import Path

import torch
import torch.nn as nn
import timm


class ForgeryDetectionModel(nn.Module):
    """EfficientNet-B4 backbone with a classification head for authentic/forged detection."""

    def __init__(
        self,
        backbone: str = "efficientnet_b4",
        num_classes: int = 2,
        pretrained: bool = True,
        with_localization: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.with_localization = with_localization

        # Feature extractor via timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feature_dim = self.backbone.num_features

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )

        # Optional pixel-level localization decoder (lightweight U-Net-style)
        if with_localization:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(feature_dim, 256, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, kernel_size=1),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor):
        features = self.backbone.forward_features(x)
        pooled = features.mean(dim=[-2, -1]) if features.dim() == 4 else features
        logits = self.classifier(pooled)

        if self.with_localization:
            mask = self.decoder(features)
            return logits, mask
        return logits

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters for head-only training."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: Path, device: str = "cpu") -> None:
        self.load_state_dict(torch.load(path, map_location=device))
        self.eval()
