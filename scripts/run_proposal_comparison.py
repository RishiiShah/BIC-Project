#!/usr/bin/env python3
"""Controlled comparison of Feed-Forward LIF SNN vs. Recurrent LIF SNN (Team 6 Proposal)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import snntorch.functional as SF

from _cli_utils import build_base_parser, load_and_override_config, resolve_device
from emg_snn.config import EXERCISE_B_CLASSES, describe_device, set_seed
from emg_snn.data.subject_split import (
    build_split_dataloaders,
    load_subject_split_datasets,
)
from emg_snn.evaluation.metrics import (
    compute_per_class_f1,
    evaluate_proposal_model,
    format_classification_report,
    save_predictions_csv,
    summarize_top_confusions,
)
from emg_snn.evaluation.plotting import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_model_comparison,
    plot_per_class_f1,
)
from emg_snn.models.proposal_snn import FeedForwardSNN, RecurrentSNN
from emg_snn.training.trainer import evaluate_model


def _train_with_val_selection(
    model: torch.nn.Module,
    name: str,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    lr: float,
    grad_clip: float,
    ckpt_path: Path,
):
    """Train model using BPTT and restore weights achieving highest validation Macro F1."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = SF.ce_rate_loss()

    train_acc_hist, val_acc_hist, loss_hist = [], [], []
    best_val_acc = -1.0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Training {name} ===")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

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

            total_loss += float(loss.item())
            preds = spk_rec.sum(dim=0).argmax(dim=1)
            correct += int((preds == target).sum().item())
            total += int(target.size(0))

        avg_loss = total_loss / max(1, len(train_loader))
        train_acc = correct / max(1, total)
        val_acc, _, _ = evaluate_model(model, val_loader, device=device, mode="direct_snn")

        loss_hist.append(avg_loss)
        train_acc_hist.append(train_acc)
        val_acc_hist.append(val_acc)

        tag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            tag = " [best val]"

        print(
            f"[{name}] Epoch {epoch + 1:2d}/{epochs} | Loss: {avg_loss:.4f} | "
            f"Train Acc: {train_acc * 100:5.2f}% | Val Acc: {val_acc * 100:5.2f}%{tag}"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return train_acc_hist, val_acc_hist, loss_hist, best_val_acc


def main() -> None:
    parser = build_base_parser(
        description="Controlled Feed-Forward vs. Recurrent LIF SNN experiment (Ninapro DB2 Exercise B).",
        default_config="configs/proposal_ff_vs_rlif.json",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with S*_E1_A1_combined.csv files.")
    parser.add_argument("--delta-th", type=float, default=None, help="Override delta UP/DOWN encoding threshold.")
    parser.add_argument("--hidden-size", type=int, default=None, help="Override hidden LIF layer size.")
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.delta_th is not None:
        cfg.delta_threshold = args.delta_th
    if args.hidden_size is not None:
        cfg.hidden_size = args.hidden_size
    if cfg.target_classes is None:
        cfg.target_classes = list(EXERCISE_B_CLASSES)
        cfg.num_classes = len(cfg.target_classes)

    set_seed(cfg.seed)
    device = resolve_device(args)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Subject split -> Train: {cfg.train_subjects} | Val: {cfg.val_subjects} | Test: {cfg.test_subjects}"
    )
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
    print(
        f"Windows -> Train: {len(split_data.y_train):,}, Val: {len(split_data.y_val):,}, "
        f"Test: {len(split_data.y_test):,} | Delta threshold: {split_data.delta_threshold} | "
        f"Input spike channels: {split_data.x_train.shape[2]} (12 UP + 12 DOWN)"
    )

    train_loader, val_loader, test_loader = build_split_dataloaders(
        split_data,
        batch_size=cfg.batch_size,
        pin_memory=(device.type == "cuda"),
    )
    input_channels = split_data.x_train.shape[2]
    class_names = cfg.resolved_class_names()

    results = {
        "config": {
            "device": describe_device(device),
            "train_subjects": cfg.train_subjects,
            "val_subjects": cfg.val_subjects,
            "test_subjects": cfg.test_subjects,
            "num_classes": cfg.num_classes,
            "window_size": cfg.window_size,
            "stride": cfg.stride,
            "downsample_factor": cfg.downsample_factor,
            "delta_threshold": split_data.delta_threshold,
            "hidden_size": cfg.hidden_size,
            "v_decay": cfg.v_decay,
            "threshold": cfg.threshold,
            "epochs": cfg.epochs,
            "learning_rate": cfg.learning_rate,
            "train_windows": int(len(split_data.y_train)),
            "val_windows": int(len(split_data.y_val)),
            "test_windows": int(len(split_data.y_test)),
        },
        "per_class_f1": {},
        "top_confusions": {},
    }

    for key, label, model_cls in [
        ("feedforward", "FeedForwardSNN", FeedForwardSNN),
        ("recurrent", "RecurrentSNN", RecurrentSNN),
    ]:
        set_seed(cfg.seed)
        model = model_cls(
            input_size=input_channels,
            hidden_size=cfg.hidden_size,
            num_classes=cfg.num_classes,
            beta=cfg.v_decay,
            threshold=cfg.threshold,
            grad_slope=cfg.grad_slope,
        ).to(device)

        tr_acc, va_acc, loss_hist, best_val = _train_with_val_selection(
            model,
            name=label,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=cfg.epochs,
            lr=cfg.learning_rate,
            grad_clip=cfg.grad_clip,
            ckpt_path=out_dir / f"best_{key}.pth",
        )
        test_metrics, preds, targets = evaluate_proposal_model(model, test_loader, device)
        test_metrics["best_val_accuracy"] = float(best_val)
        results[key] = test_metrics
        results["per_class_f1"][key] = compute_per_class_f1(targets, preds, class_names)
        results["top_confusions"][key] = summarize_top_confusions(targets, preds, class_names, top_k=8)

        plot_learning_curves(
            tr_acc,
            va_acc,
            loss_hist,
            out_dir / f"{key}_learning_curves.png",
            title=f"{label}: Train vs. Val Subject Accuracy",
        )
        plot_confusion_matrix(
            targets,
            preds,
            class_names=class_names,
            accuracy=test_metrics["accuracy"],
            output_path=out_dir / f"{key}_confusion_matrix.png",
            title=f"{label} Test Confusion Matrix (Acc: {test_metrics['accuracy'] * 100:.2f}%)",
            cmap="Blues",
        )
        save_predictions_csv(
            targets,
            preds,
            out_dir / f"{key}_test_predictions.csv",
            class_names=class_names,
        )
        report = format_classification_report(targets, preds, class_names=class_names)
        (out_dir / f"{key}_classification_report.txt").write_text(report, encoding="utf-8")

    plot_model_comparison(
        results["feedforward"],
        results["recurrent"],
        out_dir / "ff_vs_rlif_comparison.png",
    )
    plot_per_class_f1(
        results["per_class_f1"]["feedforward"],
        results["per_class_f1"]["recurrent"],
        class_names=class_names,
        output_path=out_dir / "per_class_f1_comparison.png",
    )
    (out_dir / "comparison_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    summary_lines = [
        "# Controlled Feed-Forward vs. Recurrent LIF Comparison",
        "",
        f"- **Device:** `{results['config']['device']}`",
        f"- **Subject Split (7/1/2):** Train `{cfg.train_subjects}` | Val `{cfg.val_subjects}` | Test `{cfg.test_subjects}`",
        f"- **Delta Threshold:** `{split_data.delta_threshold}` | **Hidden Size:** `{cfg.hidden_size}` | **Epochs:** `{cfg.epochs}`",
        "",
        "| Architecture | Val Acc | Test Acc | Macro F1 | Avg Spikes/Win (Hidden / Out) | Latency (ms/win) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label in [("feedforward", "Feed-Forward LIF"), ("recurrent", "Recurrent LIF (RLIF)")]:
        m = results[key]
        summary_lines.append(
            f"| {label} | {m['best_val_accuracy'] * 100:.2f}% | {m['accuracy'] * 100:.2f}% | "
            f"{m['macro_f1'] * 100:.2f}% | {m['avg_spikes_per_sample']:.1f} "
            f"({m['avg_hidden_spikes_per_sample']:.1f} / {m['avg_output_spikes_per_sample']:.1f}) | "
            f"{m['latency_ms_per_window']:.4f} |"
        )
    summary_lines.extend(["", "## Top Confused Gesture Pairs (Feed-Forward LIF)", ""])
    for item in results["top_confusions"]["feedforward"][:5]:
        summary_lines.append(
            f"- `{item['true_gesture']}` -> `{item['pred_gesture']}`: {item['count']} windows ({item['true_class_rate'] * 100:.1f}%)"
        )
    summary_lines.extend(["", "## Top Confused Gesture Pairs (Recurrent LIF)", ""])
    for item in results["top_confusions"]["recurrent"][:5]:
        summary_lines.append(
            f"- `{item['true_gesture']}` -> `{item['pred_gesture']}`: {item['count']} windows ({item['true_class_rate'] * 100:.1f}%)"
        )
    (out_dir / "comparison_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n================ HELD-OUT TEST COMPARISON ================")
    for key, label in [("feedforward", "Feed-Forward LIF"), ("recurrent", "Recurrent LIF (RLIF)")]:
        m = results[key]
        print(
            f"{label:<22} | Acc: {m['accuracy'] * 100:5.2f}% | Macro F1: {m['macro_f1'] * 100:5.2f}% | "
            f"Avg Spikes: {m['avg_spikes_per_sample']:7.2f} (hid={m['avg_hidden_spikes_per_sample']:.1f}, out={m['avg_output_spikes_per_sample']:.1f}) | "
            f"Latency: {m['latency_ms_per_window']:.4f} ms/win"
        )


if __name__ == "__main__":
    main()
