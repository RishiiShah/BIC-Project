"""Shared PyTorch training and evaluation loops for Direct SNN, Rate SNN, and ANN models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import snntorch.functional as SF

from emg_snn.encoding.encoders import rate_encode

ModelMode = Literal["direct_snn", "rate_snn", "ann"]


@dataclass
class TrainingHistory:
    """Container for per-epoch metrics and final evaluation predictions."""

    loss_history: List[float] = field(default_factory=list)
    train_acc_history: List[float] = field(default_factory=list)
    test_acc_history: List[float] = field(default_factory=list)
    best_test_acc: float = 0.0
    final_preds: List[int] = field(default_factory=list)
    final_targets: List[int] = field(default_factory=list)


def _forward_and_predict(
    model: nn.Module,
    data: torch.Tensor,
    mode: ModelMode,
    snn_timesteps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run model forward pass and return ``(loss_input, predicted_class_indices)``."""
    if mode == "direct_snn":
        spk_rec = model(data)
        preds = spk_rec.sum(0).argmax(dim=1)
        return spk_rec, preds
    if mode == "rate_snn":
        spike_train = rate_encode(data, snn_timesteps)
        spike_counts = model(spike_train)
        preds = spike_counts.argmax(dim=1)
        return spike_counts, preds
    if mode == "ann":
        logits = model(data)
        preds = logits.argmax(dim=1)
        return logits, preds
    raise ValueError(f"Unsupported model mode: {mode!r}")


def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    mode: ModelMode = "direct_snn",
    snn_timesteps: int = 30,
) -> Tuple[float, List[int], List[int]]:
    """Evaluate a trained SNN, converted SNN, or ANN on a DataLoader."""
    model.eval()
    preds: List[int] = []
    targets: List[int] = []

    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            target = target.to(device)
            if mode == "ann":
                out = model(data)
                batch_preds = out.argmax(dim=1)
            elif mode == "rate_snn":
                spike_train = rate_encode(data, snn_timesteps)
                batch_preds = model(spike_train).argmax(dim=1)
            elif mode == "direct_snn":
                out = model(data)
                # Direct models return (T, B, C) spike trains; converted SNNs return (B, C) counts.
                counts = out.sum(0) if out.ndim == 3 else out
                batch_preds = counts.argmax(dim=1)
            else:
                raise ValueError(f"Unsupported model mode: {mode!r}")

            preds.extend(batch_preds.cpu().tolist())
            targets.extend(target.cpu().tolist())

    correct = sum(int(p == t) for p, t in zip(preds, targets))
    acc = correct / max(1, len(targets))
    return acc, preds, targets


def train_model(
    model: nn.Module,
    train_loader,
    test_loader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 2e-3,
    weight_decay: float = 0.0,
    mode: ModelMode = "direct_snn",
    snn_timesteps: int = 30,
    grad_clip: Optional[float] = None,
    use_cosine_scheduler: bool = False,
    use_adamw: bool = False,
    checkpoint_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> TrainingHistory:
    """Train an SNN or ANN model and track epoch-wise train/test metrics."""
    opt_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if use_cosine_scheduler
        else None
    )
    loss_fn = SF.ce_rate_loss() if mode == "direct_snn" else nn.CrossEntropyLoss()

    history = TrainingHistory()
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        train_correct = 0
        train_total = 0

        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            loss_input, batch_preds = _forward_and_predict(
                model, data, mode=mode, snn_timesteps=snn_timesteps
            )
            loss = loss_fn(loss_input, target)
            loss.backward()

            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            optimizer.step()

            total_loss += float(loss.item())
            train_correct += int((batch_preds == target).sum().item())
            train_total += int(target.size(0))

        avg_loss = total_loss / max(1, len(train_loader))
        train_acc = train_correct / max(1, train_total)
        test_acc, preds, targets = evaluate_model(
            model, test_loader, device=device, mode=mode, snn_timesteps=snn_timesteps
        )

        history.loss_history.append(avg_loss)
        history.train_acc_history.append(train_acc)
        history.test_acc_history.append(test_acc)
        history.final_preds = preds
        history.final_targets = targets

        marker = ""
        if test_acc > history.best_test_acc:
            history.best_test_acc = test_acc
            marker = " [best]"
            if ckpt_file is not None:
                torch.save(model.state_dict(), ckpt_file)

        if scheduler is not None:
            scheduler.step()

        if verbose:
            print(
                f"Epoch {epoch + 1:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                f"Train Acc: {train_acc * 100:5.2f}% | Test Acc: {test_acc * 100:5.2f}%{marker}"
            )

    if ckpt_file is not None and ckpt_file.exists():
        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        _, history.final_preds, history.final_targets = evaluate_model(
            model, test_loader, device=device, mode=mode, snn_timesteps=snn_timesteps
        )

    return history
