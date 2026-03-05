"""
Inference pipeline with Grad-CAM heatmap generation.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .model import ForgeryDetectionModel
from ..preprocessing.image_processor import ImageProcessor


class Predictor:
    """Runs inference and generates Grad-CAM explainability outputs."""

    LABELS = {0: "authentic", 1: "forged"}

    def __init__(self, model: ForgeryDetectionModel, device: str = "cpu") -> None:
        self.device = device
        self.model = model.to(device).eval()
        self.processor = ImageProcessor()
        self._gradients: torch.Tensor | None = None
        self._activations: torch.Tensor | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward/backward hooks on the last backbone block for Grad-CAM."""
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        last_block = list(self.model.backbone.children())[-1]
        last_block.register_forward_hook(forward_hook)
        last_block.register_full_backward_hook(backward_hook)

    def _tensor_from_path(self, image_path: Path) -> torch.Tensor:
        arr = self.processor.process(image_path, use_ela=True)
        return torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(self.device)

    def predict(self, image_path: Path) -> Dict:
        """
        Run single-image inference.

        Returns:
            {"label": str, "confidence": float, "is_forged": bool}
        """
        tensor = self._tensor_from_path(image_path)
        with torch.no_grad():
            logits = self.model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
        pred_id = int(np.argmax(probs))
        return {
            "label": self.LABELS[pred_id],
            "confidence": round(probs[pred_id], 4),
            "is_forged": pred_id == 1,
        }

    def predict_batch(self, image_paths: List[Path]) -> List[Dict]:
        return [self.predict(p) for p in image_paths]

    def generate_gradcam(self, image_path: Path) -> np.ndarray:
        """
        Produce a Grad-CAM heatmap blended onto the original image.

        Returns:
            RGB uint8 numpy array of shape (H, W, 3).
        """
        tensor = self._tensor_from_path(image_path)
        tensor.requires_grad = True

        logits = self.model(tensor)
        pred_class = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, pred_class].backward()

        gradients = self._gradients.mean(dim=[0, 2, 3], keepdim=True)  # GAP
        weighted = (self._activations * gradients).sum(dim=1, keepdim=True)
        heatmap = F.relu(weighted).squeeze().cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        import cv2
        from ..utils.helpers import overlay_heatmap
        original = self.processor.load(image_path)
        h, w = original.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        return overlay_heatmap(original, heatmap_resized)
