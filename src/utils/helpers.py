"""
Shared utility functions for the quality inspection project.
"""

from __future__ import annotations
import logging
import yaml
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Blend a Grad-CAM float heatmap over the original RGB image.

    Args:
        image: uint8 RGB array (H, W, 3).
        heatmap: float32 array in [0, 1] of shape (H, W).
        alpha: Heatmap blend weight.

    Returns:
        uint8 RGB blended array.
    """
    colormap = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image, 1 - alpha, colormap_rgb, alpha, 0)
    return blended.astype(np.uint8)


def export_to_onnx(model, dummy_input, export_path: Path, opset: int = 17) -> None:
    """Export a PyTorch model to ONNX format."""
    import torch
    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        str(export_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
