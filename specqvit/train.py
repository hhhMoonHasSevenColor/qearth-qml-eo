"""
specqvit.train
==============

Training utilities per §5.5.3 fairness protocol:
  - Optimizer: AdamW (weight_decay=1e-4)
  - LR schedule: cosine annealing with 5-epoch warmup
  - Epochs: up to 100 with early stopping (patience 10 on val loss)
  - Per-method wall-clock logging

Usage:
    from specqvit.train import train_full
    metrics = train_full(model, train_loader, val_loader, test_loader,
                         num_epochs=50, lr=1e-3, device='cpu', seed=42)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader


# ============================================================================
# Training configuration
# ============================================================================


@dataclass
class TrainConfig:
    """Per-method training config per §5.5.3."""
    num_epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    warmup_epochs: int = 5
    early_stop_patience: int = 10
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class TrainResult:
    """Outcome of a training run."""
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_accuracies: List[float] = field(default_factory=list)
    test_accuracy: float = 0.0
    test_macro_f1: float = 0.0
    best_epoch: int = 0
    converged: bool = False
    wall_clock_seconds: float = 0.0
    final_epoch: int = 0


# ============================================================================
# LR schedule: cosine annealing with linear warmup
# ============================================================================


def cosine_warmup_schedule(epoch: int, num_epochs: int, warmup_epochs: int) -> float:
    """Multiplier on base LR. Linear warmup for `warmup_epochs`, then cosine to 0."""
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    # Cosine annealing from epoch=warmup_epochs (= 1.0) to epoch=num_epochs (= 0.0)
    progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ============================================================================
# Metrics
# ============================================================================


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


def compute_macro_f1(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    preds = logits.argmax(dim=-1)
    f1_per_class = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()
        if tp + fp == 0 or tp + fn == 0:
            f1_per_class.append(0.0)
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        f1_per_class.append(f1)
    return float(np.mean(f1_per_class))


# ============================================================================
# Train one epoch
# ============================================================================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
) -> float:
    """Run one training epoch. Returns mean train loss."""
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


# ============================================================================
# Evaluate
# ============================================================================


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Tuple[float, float, float]:
    """Evaluate model on a loader. Returns (loss, accuracy, macro_f1)."""
    model.eval()
    losses = []
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        losses.append(loss.item())
        all_preds.append(logits)
        all_labels.append(y)
    logits = torch.cat(all_preds, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return (
        float(np.mean(losses)),
        compute_accuracy(logits, labels),
        compute_macro_f1(logits, labels, num_classes),
    )


# ============================================================================
# Full training loop with early stopping
# ============================================================================


def train_full(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    config: Optional[TrainConfig] = None,
    device: str = "cpu",
    verbose: bool = True,
) -> TrainResult:
    """Train a model end-to-end with §5.5.3 fairness protocol.

    Returns TrainResult with all metrics and timing info.
    """
    if config is None:
        config = TrainConfig()
    device = torch.device(device)
    model = model.to(device)

    torch.manual_seed(config.seed)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    result = TrainResult()
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    start_time = time.time()

    for epoch in range(config.num_epochs):
        # LR schedule
        lr_mult = cosine_warmup_schedule(epoch, config.num_epochs, config.warmup_epochs)
        for pg in optimizer.param_groups:
            pg["lr"] = config.lr * lr_mult

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, grad_clip=config.grad_clip
        )
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device, num_classes)

        result.train_losses.append(train_loss)
        result.val_losses.append(val_loss)
        result.val_accuracies.append(val_acc)
        result.final_epoch = epoch

        if verbose:
            print(
                f"  Epoch {epoch + 1:3d}/{config.num_epochs}: "
                f"train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
                f"lr_mult={lr_mult:.3f}"
            )

        # Early stopping on val loss
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            result.best_epoch = epoch
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= config.early_stop_patience:
                if verbose:
                    print(
                        f"  Early stopping at epoch {epoch + 1} "
                        f"(no improvement for {config.early_stop_patience} epochs)"
                    )
                result.converged = True
                break

    if not result.converged and result.final_epoch == config.num_epochs - 1:
        # Hit hard cap without early-stopping
        result.converged = False  # explicitly flag as did-not-early-stop

    # Final test evaluation
    _, result.test_accuracy, result.test_macro_f1 = evaluate(
        model, test_loader, device, num_classes
    )
    result.wall_clock_seconds = time.time() - start_time

    if verbose:
        print(
            f"  Final: test_acc={result.test_accuracy:.4f}  "
            f"test_F1={result.test_macro_f1:.4f}  "
            f"wall_clock={result.wall_clock_seconds:.1f}s"
        )

    return result


__all__ = [
    "TrainConfig",
    "TrainResult",
    "cosine_warmup_schedule",
    "compute_accuracy",
    "compute_macro_f1",
    "train_one_epoch",
    "evaluate",
    "train_full",
]
