#!/usr/bin/env python3
"""Controlled SNN vs. ANN comparison on the 7/1/2 Ninapro DB2 Exercise B split."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import snntorch.functional as SF

from _cli_utils import build_base_parser, load_and_override_config, resolve_device
from emg_snn.config import EXERCISE_B_CLASSES, describe_device, set_seed, synchronize_device
from emg_snn.data.subject_split import (
    _load_group_raw,
    _extract_subject_windows,
    build_split_dataloaders,
    load_subject_split_datasets,
)
from emg_snn.data.dataset import balance_classes
from emg_snn.evaluation.metrics import compute_accuracy, compute_macro_f1
from emg_snn.models.ann_to_snn import MediumCNN, SNNFromANN
from emg_snn.models.proposal_snn import FeedForwardSNN, RecurrentSNN
from emg_snn.models.pure_snn import DirectPureSNN
from emg_snn.training.trainer import evaluate_model


class PerStepReLUMLP(nn.Module):
    """Non-spiking ReLU MLP matching FeedForwardSNN dimensions (24 -> 128 -> 17)."""

    def __init__(self, input_size: int = 24, hidden_size: int = 128, num_classes: int = 17) -> None:
        super().__init__()
        self.fc_in = nn.Linear(input_size, hidden_size)
        self.act = nn.ReLU()
        self.fc_out = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Process each timestep with shared weights and average logits over the window.
        out = self.fc_out(self.act(self.fc_in(x)))
        return out.mean(dim=1)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _load_analog_split(cfg, use_synthetic: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load 12-channel analog EMG windows using the exact same 7/1/2 train-only stats."""
    dir_path = Path(cfg.data_dir)
    rng = np.random.default_rng(cfg.seed)
    targets = cfg.target_classes or EXERCISE_B_CLASSES

    train_raw = _load_group_raw(cfg.train_subjects, dir_path, cfg.num_inputs, cfg.moving_avg_window, cfg.downsample_factor, use_synthetic, cfg.seed)
    val_raw = _load_group_raw(cfg.val_subjects, dir_path, cfg.num_inputs, cfg.moving_avg_window, cfg.downsample_factor, use_synthetic, cfg.seed)
    test_raw = _load_group_raw(cfg.test_subjects, dir_path, cfg.num_inputs, cfg.moving_avg_window, cfg.downsample_factor, use_synthetic, cfg.seed)

    active_chunks = [sig[np.isin(lbl, targets)] for sig, lbl in train_raw]
    concat = np.concatenate(active_chunks, axis=0)
    mean = concat.mean(axis=0).astype(np.float32)
    std = (concat.std(axis=0) + 1e-6).astype(np.float32)

    def _build(group):
        xs, ys = [], []
        for sig, lbl in group:
            wx, wy = _extract_subject_windows(
                sig, lbl, mean, std, targets, cfg.window_size, cfg.stride, cfg.subsample_ratio, rng
            )
            if len(wx) > 0:
                xs.append(wx)
                ys.append(wy)
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    x_tr, y_tr = _build(train_raw)
    x_va, y_va = _build(val_raw)
    x_te, y_te = _build(test_raw)
    x_tr, y_tr = balance_classes(x_tr, y_tr, rng=rng)
    return x_tr, y_tr, x_va, y_va, x_te, y_te


def _make_loaders(x_tr, y_tr, x_va, y_va, x_te, y_te, batch_size: int, pin_memory: bool):
    from torch.utils.data import DataLoader, TensorDataset

    def _dl(x, y, shuffle: bool):
        ds = TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)

    return _dl(x_tr, y_tr, True), _dl(x_va, y_va, False), _dl(x_te, y_te, False)


def _train_eval_model(
    name: str,
    model: nn.Module,
    is_spike_train_out: bool,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> Dict[str, float]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = SF.ce_rate_loss() if is_spike_train_out else nn.CrossEntropyLoss()

    best_val = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = loss_fn(out, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for data, target in val_loader:
                out = model(data.to(device))
                pred = (out.sum(dim=0) if is_spike_train_out else out).argmax(dim=1)
                vp.extend(pred.cpu().tolist())
                vt.extend(target.tolist())
        val_acc = compute_accuracy(vt, vp)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{name}] Epoch {ep + 1:2d}/{epochs} | Val Acc: {val_acc * 100:5.2f}%")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return _evaluate_only(name, model, is_spike_train_out, test_loader, device, best_val)


def _evaluate_only(
    name: str,
    model: nn.Module,
    is_spike_train_out: bool,
    test_loader,
    device: torch.device,
    best_val: float,
) -> Dict[str, float]:
    model.eval()
    preds, targets = [], []
    total = 0

    with torch.no_grad():
        for data, _ in test_loader:
            _ = model(data.to(device))
            break
        synchronize_device(device)
        t0 = time.perf_counter()
        for data, target in test_loader:
            out = model(data.to(device))
            pred = (out.sum(dim=0) if (is_spike_train_out and out.ndim == 3) else out).argmax(dim=1)
            preds.extend(pred.cpu().tolist())
            targets.extend(target.tolist())
            total += int(data.size(0))
        synchronize_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    res = {
        "model": name,
        "params": int(_count_params(model)),
        "best_val_accuracy": float(best_val),
        "test_accuracy": compute_accuracy(targets, preds),
        "macro_f1": compute_macro_f1(targets, preds),
        "latency_ms_per_window": elapsed_ms / max(1, total),
    }
    print(
        f"-> {name:<24} | Test Acc: {res['test_accuracy']*100:5.2f}% | "
        f"Macro F1: {res['macro_f1']*100:5.2f}% | Params: {res['params']:,} | "
        f"Latency: {res['latency_ms_per_window']:.4f} ms/win"
    )
    return res


def _plot_benchmark(rows: List[Dict[str, float]], out_path: Path) -> None:
    names = [r["model"] for r in rows]
    accs = [r["test_accuracy"] * 100 for r in rows]
    f1s = [r["macro_f1"] * 100 for r in rows]
    colors = ["#64748b" if "ANN" in n and "->SNN" not in n else "#2563eb" for n in names]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - w / 2, accs, w, label="Test Accuracy (%)", color=colors, alpha=0.92)
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro F1 (%)", color="#f59e0b", alpha=0.88)
    ax.axhline(100.0 / 17.0, color="red", linestyle="--", linewidth=1.2, label="Random Baseline (5.88%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_title("Cross-Subject SNN vs. ANN Benchmark (Ninapro DB2 Exercise B, Subjects 9 & 10)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = build_base_parser(
        description="Controlled SNN vs. ANN benchmark on 7/1/2 subject-wise split.",
        default_config="configs/proposal_ff_vs_rlif.json",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.epochs is None:
        cfg.epochs = 8

    set_seed(cfg.seed)
    device = resolve_device(args)
    pin = device.type == "cuda"
    out_dir = Path(args.output_dir or "outputs/snn_vs_ann_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Delta-spike models (FeedForwardSNN, RecurrentSNN, PerStepReLUMLP)
    delta_split = load_subject_split_datasets(
        data_dir=cfg.data_dir,
        train_subjects=cfg.train_subjects,
        val_subjects=cfg.val_subjects,
        test_subjects=cfg.test_subjects,
        target_classes=EXERCISE_B_CLASSES,
        num_inputs=cfg.num_inputs,
        window_size=cfg.window_size,
        stride=cfg.stride,
        moving_avg_window=cfg.moving_avg_window,
        downsample_factor=cfg.downsample_factor,
        delta_threshold=0.1,
        balance_train=True,
        use_synthetic=args.synthetic,
        seed=cfg.seed,
    )
    d_tr, d_va, d_te = build_split_dataloaders(delta_split, batch_size=cfg.batch_size, pin_memory=pin)

    # 2) Analog-input models (MediumCNN, SNNFromANN, DirectPureSNN)
    ax_tr, ay_tr, ax_va, ay_va, ax_te, ay_te = _load_analog_split(cfg, args.synthetic)
    a_tr, a_va, a_te = _make_loaders(ax_tr, ay_tr, ax_va, ay_va, ax_te, ay_te, cfg.batch_size, pin)

    rows = []
    set_seed(cfg.seed)
    rows.append(_train_eval_model("ANN_Delta_MLP", PerStepReLUMLP(24, cfg.hidden_size, 17), False, d_tr, d_va, d_te, device, cfg.epochs, cfg.learning_rate))

    set_seed(cfg.seed)
    rows.append(_train_eval_model("FeedForwardSNN", FeedForwardSNN(24, cfg.hidden_size, 17, beta=cfg.v_decay, threshold=cfg.threshold), True, d_tr, d_va, d_te, device, cfg.epochs, cfg.learning_rate))

    set_seed(cfg.seed)
    rows.append(_train_eval_model("RecurrentSNN", RecurrentSNN(24, cfg.hidden_size, 17, beta=cfg.v_decay, threshold=cfg.threshold), True, d_tr, d_va, d_te, device, cfg.epochs, cfg.learning_rate))

    set_seed(cfg.seed)
    cnn_ann = MediumCNN(num_inputs=12, num_classes=17)
    rows.append(_train_eval_model("MediumCNN (ANN)", cnn_ann, False, a_tr, a_va, a_te, device, cfg.epochs, cfg.learning_rate))

    converted_snn = SNNFromANN(cnn_ann, timesteps=10, beta=0.9).to(device)
    converted_val, _, _ = evaluate_model(converted_snn, a_va, device)
    converted_result = _evaluate_only("MediumCNN->SNN", converted_snn, False, a_te, device, converted_val)
    converted_result["validation_accuracy"] = converted_result.pop("best_val_accuracy")
    rows.append(converted_result)

    set_seed(cfg.seed)
    rows.append(_train_eval_model("DirectPureSNN", DirectPureSNN(num_inputs=12, hidden_size=cfg.hidden_size, num_outputs=17, v_decay=0.8, threshold=0.25), True, a_tr, a_va, a_te, device, cfg.epochs, cfg.learning_rate))

    payload = {"device": describe_device(device), "epochs": cfg.epochs, "results": rows}
    (out_dir / "snn_vs_ann_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_benchmark(rows, out_dir / "snn_vs_ann_comparison.png")


if __name__ == "__main__":
    main()
