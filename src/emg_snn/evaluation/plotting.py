"""Matplotlib visualization helpers for training curves, confusion matrices, and sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def _prepare_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_learning_curves(
    train_acc: Sequence[float],
    test_acc: Sequence[float],
    loss_history: Optional[Sequence[float]],
    output_path: str | Path,
    title: str = "Accuracy over Epochs",
) -> Path:
    """Save training/test accuracy (and optional loss) plots to disk."""
    out = _prepare_output_path(output_path)
    epochs = list(range(1, len(test_acc) + 1))

    if loss_history:
        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))
        ax_loss.plot(epochs, loss_history, color="tab:blue", linewidth=2, label="Train Loss")
        ax_loss.set_title("Training Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend()
    else:
        fig, ax_acc = plt.subplots(figsize=(8, 6))

    ax_acc.plot(epochs, [a * 100 for a in train_acc], label="Train Accuracy", color="blue", linewidth=2)
    ax_acc.plot(epochs, [a * 100 for a in test_acc], label="Validation / Test Accuracy", color="red", linewidth=2)
    ax_acc.set_title(title)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    targets: Sequence[int],
    preds: Sequence[int],
    class_names: Sequence[str],
    accuracy: float,
    output_path: str | Path,
    title: Optional[str] = None,
    cmap: str = "viridis",
) -> Path:
    """Compute and save a labeled confusion matrix figure."""
    out = _prepare_output_path(output_path)
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))

    size = 8 if len(class_names) <= 8 else 11
    fig, ax = plt.subplots(figsize=(size, size - 1))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(class_names))
    disp.plot(cmap=cmap, ax=ax)
    if len(class_names) > 6 or any(len(n) > 10 for n in class_names):
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title(title or f"Confusion Matrix (Acc: {accuracy * 100:.2f}%)")

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_hyperparameter_curve(
    x_values: Sequence[float],
    accuracies: Sequence[float],
    xlabel: str,
    title: str,
    output_path: str | Path,
    color: str = "blue",
) -> Path:
    """Save a line plot showing test accuracy across a hyperparameter sweep."""
    out = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        x_values,
        [a * 100 for a in accuracies],
        marker="o",
        color=color,
        linewidth=2,
        markersize=8,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(
    ff_metrics: dict,
    rlif_metrics: dict,
    output_path: str | Path,
) -> Path:
    """Plot side-by-side comparison of Feed-Forward vs. Recurrent SNN metrics."""
    out = _prepare_output_path(output_path)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    panels = [
        ("Test Accuracy (%)", ff_metrics["accuracy"] * 100, rlif_metrics["accuracy"] * 100),
        ("Macro F1 (%)", ff_metrics["macro_f1"] * 100, rlif_metrics["macro_f1"] * 100),
        ("Avg Spikes / Window", ff_metrics["avg_spikes_per_sample"], rlif_metrics["avg_spikes_per_sample"]),
        ("Latency (ms / window)", ff_metrics["latency_ms_per_window"], rlif_metrics["latency_ms_per_window"]),
    ]

    for ax, (title, ff_val, rlif_val) in zip(axes, panels):
        bars = ax.bar(
            ["Feed-Forward", "Recurrent (RLIF)"],
            [ff_val, rlif_val],
            color=["#3b82f6", "#ef4444"],
            width=0.55,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.suptitle(
        "Controlled Architecture Comparison (Held-Out Subjects 9 & 10)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_class_f1(
    ff_f1: dict,
    rlif_f1: dict,
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Save grouped horizontal bar plot comparing per-gesture F1 scores."""
    import numpy as np

    out = _prepare_output_path(output_path)
    y_pos = np.arange(len(class_names))
    height = 0.38

    ff_vals = [ff_f1.get(name, 0.0) * 100 for name in class_names]
    rlif_vals = [rlif_f1.get(name, 0.0) * 100 for name in class_names]

    fig, ax = plt.subplots(figsize=(11, max(6, len(class_names) * 0.42)))
    ax.barh(y_pos - height / 2, ff_vals, height, label="Feed-Forward LIF", color="#3b82f6")
    ax.barh(y_pos + height / 2, rlif_vals, height, label="Recurrent LIF (RLIF)", color="#ef4444")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("F1 Score (%)")
    ax.set_title("Per-Gesture F1 Comparison on Held-Out Test Subjects", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
