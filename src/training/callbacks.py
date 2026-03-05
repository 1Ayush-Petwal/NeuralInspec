"""
Pluggable training callbacks: EarlyStopping and ModelCheckpoint.
"""

from __future__ import annotations
import math
from pathlib import Path


class Callback:
    """Base class for all training callbacks."""

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        pass


class EarlyStopping(Callback):
    """Stops training when the monitored metric stagnates for `patience` epochs."""

    def __init__(self, monitor: str = "val_loss", patience: int = 5, mode: str = "min") -> None:
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self._best = math.inf if mode == "min" else -math.inf
        self._counter = 0
        self._stop = False

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        value = logs.get(self.monitor)
        if value is None:
            return
        improved = (value < self._best) if self.mode == "min" else (value > self._best)
        if improved:
            self._best = value
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.patience:
                self._stop = True

    @property
    def should_stop(self) -> bool:
        return self._stop


class ModelCheckpoint(Callback):
    """Saves model state dict whenever the monitored metric improves."""

    def __init__(self, model, save_path: Path, monitor: str = "val_loss", mode: str = "min") -> None:
        self.model = model
        self.save_path = Path(save_path)
        self.monitor = monitor
        self.mode = mode
        self._best = math.inf if mode == "min" else -math.inf

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        import torch
        value = logs.get(self.monitor)
        if value is None:
            return
        improved = (value < self._best) if self.mode == "min" else (value > self._best)
        if improved:
            self._best = value
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), self.save_path)
            print(f"  Checkpoint saved — {self.monitor}: {value:.4f}")
