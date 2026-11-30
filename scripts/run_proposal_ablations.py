#!/usr/bin/env python3
"""Controlled ablation study for Feed-Forward vs. Recurrent LIF SNN (hidden size & beta)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import snntorch.functional as SF

from _cli_utils import build_base_parser, load_and_override_config, resolve_device
from emg_snn.config import EXERCISE_B_CLASSES, describe_device, set_seed
from emg_snn.data.subject_split import (
    build_split_dataloaders,
    load_subject_split_datasets,
)
from emg_snn.evaluation.metrics import evaluate_proposal_model
from emg_snn.models.proposal_snn import FeedForwardSNN, RecurrentSNN
from emg_snn.training.trainer import evaluate_model


def _quick_train_eval(
    model_cls,
    input_channels: int,
    hidden_size: int,
    num_classes: int,
    beta: float,
    threshold: float,
    grad_slope: float,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    epochs: int,
    lr: float,
    grad_clip: float,
    seed: int,
) -> dict:
    set_seed(seed)
    model = model_cls(
        input_size=input_channels,
        hidden_size=hidden_size,
        num_classes=num_classes,
        beta=beta,
        threshold=threshold,
        grad_slope=grad_slope,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = SF.ce_rate_loss()

    best_val = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)
            optimizer.zero_grad()
            spk_rec = model(data)
            loss = loss_fn(spk_rec, target)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        val_acc, _, _ = evaluate_model(model, val_loader, device=device, mode="direct_snn")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    metrics, _, _ = evaluate_proposal_model(model, test_loader, device)
    metrics["best_val_accuracy"] = float(best_val)
    return metrics


def _plot_ablation_summary(records: List[dict], output_path: Path) -> None:
    labels = [f"H={r['hidden_size']}, b={r['beta']}" for r in records if r["model"] == "FeedForwardSNN"]
    ff_acc = [r["accuracy"] * 100 for r in records if r["model"] == "FeedForwardSNN"]
    rl_acc = [r["accuracy"] * 100 for r in records if r["model"] == "RecurrentSNN"]
    ff_spk = [r["avg_spikes_per_sample"] for r in records if r["model"] == "FeedForwardSNN"]
    rl_spk = [r["avg_spikes_per_sample"] for r in records if r["model"] == "RecurrentSNN"]

    x = list(range(len(labels)))
    width = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    ax1.bar([i - width / 2 for i in x], ff_acc, width, label="Feed-Forward LIF", color="#3b82f6")
    ax1.bar([i + width / 2 for i in x], rl_acc, width, label="Recurrent LIF (RLIF)", color="#ef4444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Test Accuracy Across Hidden Size & Decay")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    ax2.bar([i - width / 2 for i in x], ff_spk, width, label="Feed-Forward LIF", color="#3b82f6")
    ax2.bar([i + width / 2 for i in x], rl_spk, width, label="Recurrent LIF (RLIF)", color="#ef4444")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel("Avg Spikes / Window")
    ax2.set_title("Spiking Activity Across Configurations")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = build_base_parser(
        description="Run controlled ablations for Feed-Forward vs. Recurrent LIF SNN.",
        default_config="configs/proposal_ff_vs_rlif.json",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with S*_E1_A1_combined.csv files.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 128, 256], help="Hidden sizes to test.")
    parser.add_argument("--betas", type=float, nargs="+", default=[0.7, 0.9], help="Membrane decays to test.")
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if cfg.target_classes is None:
        cfg.target_classes = list(EXERCISE_B_CLASSES)
        cfg.num_classes = len(cfg.target_classes)

    set_seed(cfg.seed)
    device = resolve_device(args)
    out_dir = Path(cfg.output_dir) / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_data = load_subject_split_datasets(
        data_dir=cfg.data_dir,
        train_subjects=cfg.train_subjects,
        val_subjects=cfg.val_subjects,
        test_subjects=cfg.test_subjects,
        target_classes=cfg.target_classes,
        num_inputs=cfg.num_inputs,
        window_size=cfg.window_size,
        stride=cfg.stride,
        moving_avg_window=cfg.moving_avg_window,
        downsample_factor=cfg.downsample_factor,
        subsample_ratio=cfg.subsample_ratio,
        delta_threshold=cfg.delta_threshold,
        delta_candidates=cfg.delta_candidates,
        balance_train=True,
        use_synthetic=args.synthetic,
        seed=cfg.seed,
    )
    train_loader, val_loader, test_loader = build_split_dataloaders(
        split_data,
        batch_size=cfg.batch_size,
        pin_memory=(device.type == "cuda"),
    )
    input_channels = split_data.x_train.shape[2]

    records = []
    for hidden_size in args.hidden_sizes:
        for beta in args.betas:
            for model_name, model_cls in [("FeedForwardSNN", FeedForwardSNN), ("RecurrentSNN", RecurrentSNN)]:
                m = _quick_train_eval(
                    model_cls=model_cls,
                    input_channels=input_channels,
                    hidden_size=hidden_size,
                    num_classes=cfg.num_classes,
                    beta=beta,
                    threshold=cfg.threshold,
                    grad_slope=cfg.grad_slope,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    device=device,
                    epochs=cfg.epochs,
                    lr=cfg.learning_rate,
                    grad_clip=cfg.grad_clip,
                    seed=cfg.seed,
                )
                row = {
                    "model": model_name,
                    "hidden_size": hidden_size,
                    "beta": beta,
                    "device": describe_device(device),
                    **m,
                }
                records.append(row)
                print(
                    f"[{model_name:<14} | H={hidden_size:3d} | beta={beta:.1f}] "
                    f"Acc: {m['accuracy']*100:5.2f}% | Macro F1: {m['macro_f1']*100:5.2f}% | "
                    f"Spikes: {m['avg_spikes_per_sample']:7.1f} | Latency: {m['latency_ms_per_window']:.4f} ms/win"
                )

    (out_dir / "ablation_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    _plot_ablation_summary(records, out_dir / "ablation_summary.png")

    md_lines = [
        "# Hidden Width and Decay Sweep",
        "",
        "Each setting is evaluated on the same test subjects. Use validation accuracy to select a setting.",
        "",
        "| Model | Hidden Size | Beta | Val Acc | Test Acc | Macro F1 | Avg Spikes/Win | Latency (ms/win) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        md_lines.append(
            f"| {r['model']} | {r['hidden_size']} | {r['beta']:.1f} | "
            f"{r['best_val_accuracy']*100:.2f}% | {r['accuracy']*100:.2f}% | "
            f"{r['macro_f1']*100:.2f}% | {r['avg_spikes_per_sample']:.1f} | {r['latency_ms_per_window']:.4f} |"
        )
    (out_dir / "ablation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
