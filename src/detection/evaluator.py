"""
Detection evaluation utilities.

Responsibilities:
- Compute pixel-level and image-level detection metrics
- Generate classification reports and confusion matrices
- Produce AUC-ROC curves for the forgery detection task
"""

from __future__ import annotations
import pandas as pd
from typing import Dict, List


class DetectionEvaluator:
    """Evaluates a trained ForgeryDetectionModel on a labelled test set."""

    def __init__(self, model, device: str = "cpu") -> None:
        raise NotImplementedError

    def evaluate(self, test_loader) -> Dict[str, float]:
        """
        Run inference over the entire test DataLoader.

        Returns:
            {"accuracy": float, "f1": float, "auc_roc": float, "pixel_accuracy": float}
        """
        raise NotImplementedError

    def confusion_matrix(self, test_loader) -> pd.DataFrame:
        """Return a normalized confusion matrix as a DataFrame."""
        raise NotImplementedError

    def plot_roc_curve(self, test_loader, save_path: str | None = None) -> None:
        """Plot and optionally save the AUC-ROC curve."""
        raise NotImplementedError
