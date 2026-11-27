"""Shared CLI helpers for training and evaluation scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# Ensure src/ is importable even when running scripts directly without `pip install -e .`
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emg_snn.config import ExperimentConfig, describe_device, get_device, load_config


def build_base_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    """Create an ArgumentParser pre-populated with shared dataset/training options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT_DIR / default_config),
        help="Path to JSON experiment configuration file.",
    )
    parser.add_argument("--data-glob", type=str, default=None, help="Glob pattern for subject CSVs.")
    parser.add_argument("--max-files", type=int, default=None, help="Maximum CSV files to load.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override mini-batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for plots, logs, and checkpoints.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic EMG data instead of Ninapro DB2 CSV files (for offline verification).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Compute device: 'auto' (CUDA > Apple MPS > CPU), 'cuda', 'mps', or 'cpu'.",
    )
    parser.add_argument("--cpu", action="store_true", help="Alias for '--device cpu'.")
    return parser


def resolve_device(args: argparse.Namespace):
    """Resolve PyTorch device dynamically from CLI flags and available hardware."""
    pref = "cpu" if getattr(args, "cpu", False) else getattr(args, "device", "auto")
    device = get_device(device_preference=pref)
    print(f"Using compute device: {describe_device(device)}")
    return device


def load_and_override_config(args: argparse.Namespace) -> ExperimentConfig:
    """Load base JSON config and apply any CLI overrides."""
    cfg = load_config(args.config) if Path(args.config).exists() else ExperimentConfig()
    if args.data_glob is not None:
        cfg.data_glob = args.data_glob
    if args.max_files is not None:
        cfg.max_files = args.max_files
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    return cfg


def save_standard_artifacts(
    out_dir: Path,
    prefix: str,
    targets,
    preds,
    class_names,
    train_acc,
    test_acc,
    loss_hist,
    final_acc: float,
    report_text: Optional[str] = None,
) -> None:
    """Persist learning curves, confusion matrix, classification report, and predictions CSV."""
    from emg_snn.evaluation.metrics import format_classification_report, save_predictions_csv
    from emg_snn.evaluation.plotting import plot_confusion_matrix, plot_learning_curves

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(
        train_acc,
        test_acc,
        loss_hist,
        out_dir / f"{prefix}_accuracy_over_epochs.png",
        title=f"{prefix} Accuracy over Epochs",
    )
    plot_confusion_matrix(
        targets,
        preds,
        class_names=class_names,
        accuracy=final_acc,
        output_path=out_dir / f"{prefix}_confusion_matrix.png",
    )
    save_predictions_csv(
        targets,
        preds,
        out_dir / f"{prefix}_predictions.csv",
        class_names=class_names,
    )
    report = report_text or format_classification_report(targets, preds, class_names=class_names)
    (out_dir / f"{prefix}_classification_report.txt").write_text(report, encoding="utf-8")
    print("\n=== Classification Report ===")
    print(report)
