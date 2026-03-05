"""
Full training loop for the ForgeryDetectionModel.
"""

from __future__ import annotations
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from .callbacks import Callback


class Trainer:
    """Manages epoch-level train/val loops with gradient clipping and callback support."""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: dict,
        callbacks: List[Callback] | None = None,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.callbacks = callbacks or []
        self.device = device

        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(config.get("class_weights", [1.0, 1.0])).float().to(device)
        )
        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.get("learning_rate", 1e-4),
            weight_decay=config.get("weight_decay", 1e-4),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.get("epochs", 50),
            eta_min=1e-6,
        )
        self.grad_clip = config.get("grad_clip", 1.0)

    def _run_epoch(self, loader, train: bool) -> dict:
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if train else torch.no_grad()

        with ctx:
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                if train:
                    self.optimizer.zero_grad()

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()

                total_loss += loss.item() * images.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += images.size(0)

        return {"loss": total_loss / total, "accuracy": correct / total}

    def train_epoch(self) -> dict:
        return self._run_epoch(self.train_loader, train=True)

    def val_epoch(self) -> dict:
        metrics = self._run_epoch(self.val_loader, train=False)
        return {f"val_{k}": v for k, v in metrics.items()}

    def fit(self, epochs: int) -> None:
        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch()
            val_metrics = self.val_epoch()
            self.scheduler.step()

            logs = {"epoch": epoch, **train_metrics, **val_metrics}
            print(f"Epoch {epoch}/{epochs} — " + " | ".join(f"{k}: {v:.4f}" for k, v in logs.items() if k != "epoch"))

            for cb in self.callbacks:
                cb.on_epoch_end(epoch, logs)
                if hasattr(cb, "should_stop") and cb.should_stop:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    return
