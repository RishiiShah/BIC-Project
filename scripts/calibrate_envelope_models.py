#!/usr/bin/env python3
"""Measure supervised one-repetition personalization against zero-shot inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from train_envelope_models import build_classifier, envelope_features
from emg_snn.config import EXERCISE_B_CLASSES, load_config, set_seed
from emg_snn.data.subject_split import _load_subject_envelope, validate_subject_split
from emg_snn.evaluation.metrics import compute_macro_f1
from emg_snn.training.trainer import evaluate_model


def repetition_masks(labels, repetitions, window_size, stride, classes):
    """Return per-window labels and disjoint enrollment and evaluation masks."""
    if len(labels) != len(repetitions) or len(labels) < window_size:
        raise ValueError("Need aligned labels and repetitions for at least one window.")
    count = max(0, (len(labels) - window_size) // stride)
    labels = sliding_window_view(labels, window_size)[::stride][:count]
    repetitions = sliding_window_view(repetitions, window_size)[::stride][:count]
    gesture, rep = labels[:, 0], repetitions[:, 0]
    pure = (labels == gesture[:, None]).all(axis=1) & (repetitions == rep[:, None]).all(axis=1)
    eligible = pure & (rep > 0) & np.isin(gesture, classes)
    enroll = eligible & (rep == 1)
    evaluate = eligible & (rep > 1)
    if set(gesture[enroll]) != set(classes) or set(gesture[evaluate]) != set(classes):
        raise ValueError("Every gesture needs windows in repetition 1 and in later repetitions.")
    return gesture, enroll, evaluate


def subject_loaders(subject, cfg, mean, scale):
    path = Path(cfg.data_dir) / f"S{subject}_E1_A1_combined.csv"
    envelope, labels = _load_subject_envelope(
        path, cfg.num_inputs, cfg.moving_avg_window, cfg.downsample_factor,
    )
    repetitions = pd.read_csv(path, usecols=["repetition"])["repetition"].to_numpy()[::cfg.downsample_factor]
    classes = cfg.target_classes or list(EXERCISE_B_CLASSES)
    gesture, enroll, evaluate = repetition_masks(labels, repetitions, cfg.window_size, cfg.stride, classes)
    windows = sliding_window_view(envelope, cfg.window_size, axis=0)[::cfg.stride][:len(gesture)]
    mapping = {label: index for index, label in enumerate(classes)}

    def loader(mask, shuffle):
        selected = windows[mask].transpose(0, 2, 1)
        features = np.clip((envelope_features(selected) - mean) / scale, -5.0, 5.0)
        targets = np.array([mapping[label] for label in gesture[mask]], dtype=np.int64)
        dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
        return DataLoader(dataset, batch_size=128, shuffle=shuffle)

    return loader(enroll, True), loader(evaluate, False)


def accuracy_curve(model, loss_fn, mode, enrollment, evaluation, epochs, *, endpoints_only=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    device = torch.device("cpu")
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            for features, targets in enrollment:
                optimizer.zero_grad()
                loss = loss_fn(model(features), targets)
                loss.backward()
                optimizer.step()
        if not endpoints_only or epoch in (0, epochs):
            accuracy, preds, labels = evaluate_model(model, evaluation, device, mode)
            yield epoch, {"accuracy": accuracy, "macro_f1": compute_macro_f1(labels, preds)}


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune log-envelope checkpoints on each test subject's first repetition and "
            "compare against zero-shot inference (Ninapro DB2 Exercise B, CPU)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python scripts/calibrate_envelope_models.py
  python scripts/calibrate_envelope_models.py --pretrained outputs/envelope_models --data-dir data/first_10_subs

Run train_envelope_models.py first. Calibration needs the per-repetition labels in the
real Ninapro CSVs, so it has no --synthetic mode.""",
    )
    parser.add_argument(
        "--config", default="configs/envelope_17class.json", help="Path to JSON experiment configuration file.",
    )
    parser.add_argument(
        "--pretrained", type=Path, default=Path("outputs/envelope_models"),
        help="Directory with ann.pth, snn.pth and normalization.npz from train_envelope_models.py; "
             "results are written here.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with S*_E1_A1_combined.csv files.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    validate_subject_split(cfg.train_subjects, cfg.val_subjects, cfg.test_subjects)
    if cfg.window_size < 5 or cfg.window_size % 5:
        parser.error("Window size must be a positive multiple of five.")
    with np.load(args.pretrained / "normalization.npz") as norms:
        mean, scale = norms["mean"], norms["scale"]
    device = torch.device("cpu")
    classes = len(cfg.target_classes or EXERCISE_B_CLASSES)

    def restore(name):
        set_seed(cfg.seed)
        model, loss, mode = build_classifier(name, len(mean), cfg.hidden_size, classes)
        model.load_state_dict(torch.load(args.pretrained / f"{name}.pth", map_location=device))
        return model, loss, mode

    validation_curves = {"ann": [], "snn": []}
    for subject in cfg.val_subjects:
        enrollment, evaluation = subject_loaders(subject, cfg, mean, scale)
        for name, curves in validation_curves.items():
            curves.append(dict(accuracy_curve(*restore(name), enrollment, evaluation, 15)))

    choices = {}
    for name, validation in validation_curves.items():
        epoch = max(range(16), key=lambda e: np.mean([row[e]["macro_f1"] for row in validation]))
        choices[name] = {"epochs": epoch, "validation": validation, "subjects": {}}
        print(f"{name.upper()}: selected {epoch} calibration epochs on validation subjects")

    checkpoints = args.pretrained / "calibrated"
    checkpoints.mkdir(exist_ok=True)
    for subject in cfg.test_subjects:
        enrollment, evaluation = subject_loaders(subject, cfg, mean, scale)
        for name, row in choices.items():
            model, loss, mode = restore(name)
            curve = dict(accuracy_curve(
                model, loss, mode, enrollment, evaluation, row["epochs"], endpoints_only=True,
            ))
            torch.save(model.state_dict(), checkpoints / f"S{subject}_{name}.pth")
            row["subjects"][subject] = {
                "enrollment_windows": len(enrollment.dataset),
                "evaluation_windows": len(evaluation.dataset),
                "zero_shot": curve[0], "calibrated": curve[row["epochs"]],
            }
            print(f"S{subject} {name.upper()}: accuracy {curve[0]['accuracy']:.2%} → "
                  f"{curve[row['epochs']]['accuracy']:.2%}; macro F1 "
                  f"{curve[0]['macro_f1']:.2%} → {curve[row['epochs']]['macro_f1']:.2%}")

    (args.pretrained / "calibration_metrics.json").write_text(json.dumps(choices, indent=2) + "\n")


if __name__ == "__main__":
    main()
