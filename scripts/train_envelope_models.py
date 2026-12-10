#!/usr/bin/env python3
"""Compare log-envelope ANN and SNN classifiers on held-out Ninapro subjects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from snntorch.functional import ce_rate_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from _cli_utils import build_base_parser, load_and_override_config, resolve_device
from emg_snn.config import EXERCISE_B_CLASSES, describe_device, set_seed
from emg_snn.data.dataset import balance_classes
from emg_snn.data.subject_split import _extract_subject_windows, _load_group_raw, validate_subject_split
from emg_snn.evaluation.metrics import compute_macro_f1, save_predictions_csv
from emg_snn.models.pure_snn import DirectPureSNN
from emg_snn.training.trainer import evaluate_model


def envelope_features(windows):
    """Pool five intervals and retain absolute and relative log amplitudes."""
    pooled = windows.reshape(len(windows), 5, windows.shape[1] // 5, windows.shape[2]).mean(axis=2)
    log_amplitude = np.log(np.maximum(pooled, 1e-7))
    relative = log_amplitude - log_amplitude.mean(axis=-1, keepdims=True)
    return np.concatenate((log_amplitude, relative), axis=-1)


def load_windows(subjects, cfg, synthetic):
    rng = np.random.default_rng(cfg.seed)
    chunks = []
    for subject in subjects:
        (signal, labels), = _load_group_raw(
            [subject], Path(cfg.data_dir), cfg.num_inputs, cfg.moving_avg_window,
            cfg.downsample_factor, synthetic, cfg.seed,
        )
        windows, targets = _extract_subject_windows(
            signal, labels, 0.0, 1.0, cfg.target_classes, cfg.window_size,
            cfg.stride, cfg.subsample_ratio, rng,
        )
        chunks.append((envelope_features(windows), targets))
    features, targets = zip(*chunks)
    return np.concatenate(features), np.concatenate(targets)


def build_classifier(name, channels, width, classes):
    if name == "ann":
        model = nn.Sequential(
            nn.Flatten(), nn.Linear(5 * channels, width), nn.LayerNorm(width),
            nn.GELU(), nn.Dropout(0.2), nn.Linear(width, classes),
        )
        return model, nn.CrossEntropyLoss(), "ann"
    return DirectPureSNN(channels, width, classes), ce_rate_loss(), "direct_snn"


def main():
    parser = build_base_parser(
        "Train log-envelope ANN and SNN classifiers on the 7/1/2 subject split (Ninapro DB2 Exercise B).",
        "configs/envelope_17class.json",
    )
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = """examples:
  python scripts/train_envelope_models.py --device cpu
  python scripts/train_envelope_models.py --device cpu --gain-jitter 0.35 --output-dir outputs/envelope_gain_jitter
  python scripts/train_envelope_models.py --synthetic --epochs 1 --device cpu --output-dir outputs/smoke_envelope"""
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with S*_E1_A1_combined.csv files.")
    parser.add_argument(
        "--gain-jitter", type=float, default=0.0,
        help="Training-only standard deviation of independent channel gains in log space.",
    )
    args = parser.parse_args()
    cfg = load_and_override_config(args)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    cfg.target_classes = cfg.target_classes or list(EXERCISE_B_CLASSES)
    cfg.num_classes = len(cfg.target_classes)
    validate_subject_split(cfg.train_subjects, cfg.val_subjects, cfg.test_subjects)
    if cfg.window_size < 5 or cfg.window_size % 5:
        parser.error("Window size must be a positive multiple of five.")
    if cfg.epochs < 1:
        parser.error("At least one epoch is required.")
    if not np.isfinite(args.gain_jitter) or args.gain_jitter < 0:
        parser.error("Gain jitter must be finite and nonnegative.")

    device = resolve_device(args)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_x, train_y = load_windows(cfg.train_subjects, cfg, args.synthetic)
    val_x, val_y = load_windows(cfg.val_subjects, cfg, args.synthetic)
    train_x, train_y = balance_classes(train_x, train_y, np.random.default_rng(cfg.seed))
    mean = train_x.mean(axis=(0, 1))
    scale = np.maximum(train_x.std(axis=(0, 1)), 1e-6)
    np.savez(out / "normalization.npz", mean=mean, scale=scale)
    print(f"Windows: train={len(train_y):,}, validation={len(val_y):,}")

    def loader(x, y, shuffle=False):
        x = np.clip((x - mean) / scale, -5.0, 5.0)
        data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        return DataLoader(data, batch_size=cfg.batch_size, shuffle=shuffle)

    train = loader(train_x, train_y, shuffle=True)
    val = loader(val_x, val_y)
    channels = train_x.shape[-1]
    feature_scale = torch.from_numpy(scale).to(device)
    width = cfg.hidden_size
    fitted = {}
    for name in ("ann", "snn"):
        set_seed(cfg.seed)
        model, loss_fn, mode = build_classifier(name, channels, width, cfg.num_classes)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        best = -1.0
        metrics = {}
        path = out / f"{name}.pth"
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            for x, y in train:
                x = x.to(device)
                if args.gain_jitter:
                    gain = torch.randn_like(x[:, :1, :channels // 2]) * args.gain_jitter
                    offsets = torch.cat((gain, gain - gain.mean(dim=-1, keepdim=True)), dim=-1)
                    x = (x + offsets / feature_scale).clamp(-5.0, 5.0)
                optimizer.zero_grad()
                loss = loss_fn(model(x), y.to(device))
                loss.backward()
                optimizer.step()
            accuracy, preds, targets = evaluate_model(model, val, device, mode)
            f1 = compute_macro_f1(targets, preds)
            if f1 > best:
                best = f1
                metrics = {"epoch": epoch, "accuracy": accuracy, "macro_f1": f1}
                torch.save(model.state_dict(), path)
            print(f"{name.upper()} {epoch:02}/{cfg.epochs}: validation accuracy {accuracy:.2%}, macro F1 {f1:.2%}")
        model.load_state_dict(torch.load(path, map_location=device))
        fitted[name] = (model, mode, metrics)

    rows = {}
    by_subject = {}
    # Load the held-out recordings after all checkpoints have been selected.
    for subject in cfg.test_subjects:
        x, y = load_windows([subject], cfg, args.synthetic)
        by_subject[subject] = loader(x, y)
    for name, (model, mode, metrics) in fitted.items():
        all_targets, all_preds, scores = [], [], {}
        for subject, split in by_subject.items():
            accuracy, preds, targets = evaluate_model(model, split, device, mode)
            scores[subject] = {"accuracy": accuracy, "macro_f1": compute_macro_f1(targets, preds)}
            all_targets.extend(targets)
            all_preds.extend(preds)
        accuracy = float(np.mean(np.asarray(all_targets) == all_preds))
        f1 = compute_macro_f1(all_targets, all_preds)
        rows[name] = {"validation": metrics, "test": {"accuracy": accuracy, "macro_f1": f1}, "subjects": scores}
        save_predictions_csv(all_targets, all_preds, out / f"{name}_test_predictions.csv", cfg.resolved_class_names())
        print(f"{name.upper()} held-out: accuracy {accuracy:.2%}, macro F1 {f1:.2%}")
    (out / "metrics.json").write_text(json.dumps({
        "device": describe_device(device), "synthetic": args.synthetic, "seed": cfg.seed,
        "epochs": cfg.epochs, "batch_size": cfg.batch_size, "learning_rate": cfg.learning_rate,
        "gain_jitter": args.gain_jitter,
        "train_subjects": cfg.train_subjects, "val_subjects": cfg.val_subjects,
        "test_subjects": cfg.test_subjects, "results": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
