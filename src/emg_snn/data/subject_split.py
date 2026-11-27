"""Subject-wise 7/1/2 dataset loader with train-only normalization and delta encoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from emg_snn.config import EXERCISE_B_CLASSES
from emg_snn.data.dataset import _extract_emg_and_labels, balance_classes
from emg_snn.data.preprocessing import (
    create_sliding_windows,
    generate_synthetic_emg_dataframe,
    moving_average,
)
from emg_snn.encoding.encoders import delta_encode


@dataclass
class SubjectSplitData:
    """Container holding train, validation, and test spike windows and labels."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_mean: np.ndarray
    train_std: np.ndarray
    delta_threshold: float


def _load_subject_envelope(
    csv_path: Path,
    num_inputs: int,
    moving_avg_window: int,
    downsample_factor: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one subject CSV, rectify, smooth, and optionally decimate."""
    df = pd.read_csv(csv_path).fillna(0)
    x_raw, y_raw = _extract_emg_and_labels(df, num_inputs=num_inputs)
    if x_raw is None or y_raw is None:
        raise ValueError(f"Missing EMG or stimulus columns in {csv_path}")

    x_rect = np.abs(x_raw).astype(np.float32)
    x_smooth = np.zeros_like(x_rect, dtype=np.float32)
    for ch in range(x_rect.shape[1]):
        x_smooth[:, ch] = moving_average(x_rect[:, ch], moving_avg_window)

    if downsample_factor > 1:
        x_smooth = x_smooth[::downsample_factor]
        y_raw = y_raw[::downsample_factor]

    return x_smooth, y_raw


def _extract_subject_windows(
    signals: np.ndarray,
    labels: np.ndarray,
    train_mean: np.ndarray,
    train_std: np.ndarray,
    target_classes: Sequence[int],
    window_size: int,
    stride: int,
    subsample_ratio: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize using frozen train stats, slice windows, and filter target gestures."""
    normed = ((signals - train_mean) / train_std).astype(np.float32)
    windows, win_labels = create_sliding_windows(
        normed,
        labels,
        window_size=window_size,
        stride=stride,
        subsample_ratio=subsample_ratio,
        rng=rng,
    )
    if len(windows) == 0:
        return windows, win_labels

    class_map: Dict[int, int] = {orig: i for i, orig in enumerate(target_classes)}
    mask = np.isin(win_labels, target_classes)
    filtered_x = windows[mask]
    filtered_y = np.asarray(
        [class_map[int(lbl)] for lbl in win_labels[mask]], dtype=np.int64
    )
    return filtered_x, filtered_y


def _load_group_raw(
    subject_ids: Sequence[int],
    data_dir: Path,
    num_inputs: int,
    moving_avg_window: int,
    downsample_factor: int,
    use_synthetic: bool,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    records: List[Tuple[np.ndarray, np.ndarray]] = []
    for sid in subject_ids:
        if use_synthetic:
            df = generate_synthetic_emg_dataframe(
                num_samples=6000,
                num_channels=num_inputs,
                classes=tuple(EXERCISE_B_CLASSES),
                seed=seed + sid,
            )
            x_raw, y_raw = _extract_emg_and_labels(df, num_inputs=num_inputs)
            assert x_raw is not None and y_raw is not None
            x_rect = np.abs(x_raw).astype(np.float32)
            x_smooth = np.zeros_like(x_rect, dtype=np.float32)
            for ch in range(x_rect.shape[1]):
                x_smooth[:, ch] = moving_average(x_rect[:, ch], moving_avg_window)
            if downsample_factor > 1:
                x_smooth = x_smooth[::downsample_factor]
                y_raw = y_raw[::downsample_factor]
            records.append((x_smooth, y_raw))
        else:
            csv_path = data_dir / f"S{sid}_E1_A1_combined.csv"
            if not csv_path.exists():
                raise FileNotFoundError(
                    f"Missing subject CSV: {csv_path}. Run scripts/download_ninapro_db2.py first."
                )
            records.append(
                _load_subject_envelope(
                    csv_path,
                    num_inputs=num_inputs,
                    moving_avg_window=moving_avg_window,
                    downsample_factor=downsample_factor,
                )
            )
    return records


def validate_subject_split(
    train_subjects: Sequence[int], val_subjects: Sequence[int], test_subjects: Sequence[int]
) -> None:
    groups = (train_subjects, val_subjects, test_subjects)
    if not all(len(group) for group in groups):
        raise ValueError("Train, validation, and test each need at least one subject.")
    subjects = [subject for group in groups for subject in group]
    if len(subjects) != len(set(subjects)):
        raise ValueError("Each subject must appear exactly once across the splits.")


def load_subject_split_datasets(
    data_dir: str | Path,
    train_subjects: Sequence[int],
    val_subjects: Sequence[int],
    test_subjects: Sequence[int],
    target_classes: Sequence[int] = EXERCISE_B_CLASSES,
    num_inputs: int = 12,
    window_size: int = 50,
    stride: int = 25,
    moving_avg_window: int = 50,
    downsample_factor: int = 4,
    subsample_ratio: float = 1.0,
    delta_threshold: Optional[float] = 0.05,
    delta_candidates: Sequence[float] = (0.02, 0.04, 0.06, 0.10),
    balance_train: bool = True,
    use_synthetic: bool = False,
    seed: int = 42,
) -> SubjectSplitData:
    """Build subject-wise 7/1/2 train/val/test delta-encoded datasets without data leakage.

    Channel normalization statistics (mean, std) are computed exclusively from active
    gesture samples in ``train_subjects`` and applied identically to validation and test
    subjects. If ``delta_threshold`` is ``None``, the threshold producing the target
    non-trivial spike density (~10% active UP/DOWN spikes) on validation is selected.
    """
    validate_subject_split(train_subjects, val_subjects, test_subjects)

    dir_path = Path(data_dir)
    rng = np.random.default_rng(seed)

    train_raw = _load_group_raw(
        train_subjects, dir_path, num_inputs, moving_avg_window, downsample_factor, use_synthetic, seed
    )
    val_raw = _load_group_raw(
        val_subjects, dir_path, num_inputs, moving_avg_window, downsample_factor, use_synthetic, seed
    )
    test_raw = _load_group_raw(
        test_subjects, dir_path, num_inputs, moving_avg_window, downsample_factor, use_synthetic, seed
    )

    # Fit channel statistics exclusively on training subjects' active Exercise B samples.
    train_active_chunks = []
    for sig, lbl in train_raw:
        active_mask = np.isin(lbl, target_classes)
        train_active_chunks.append(sig[active_mask] if active_mask.any() else sig)
    train_concat = np.concatenate(train_active_chunks, axis=0)
    train_mean = train_concat.mean(axis=0).astype(np.float32)
    train_std = (train_concat.std(axis=0) + 1e-6).astype(np.float32)

    def _build_group(group_raw: List[Tuple[np.ndarray, np.ndarray]], sub: float) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for sig, lbl in group_raw:
            wx, wy = _extract_subject_windows(
                sig,
                lbl,
                train_mean=train_mean,
                train_std=train_std,
                target_classes=target_classes,
                window_size=window_size,
                stride=stride,
                subsample_ratio=sub,
                rng=rng,
            )
            if len(wx) > 0:
                xs.append(wx)
                ys.append(wy)
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    x_train_analog, y_train = _build_group(train_raw, subsample_ratio)
    x_val_analog, y_val = _build_group(val_raw, subsample_ratio)
    x_test_analog, y_test = _build_group(test_raw, subsample_ratio)

    if balance_train:
        x_train_analog, y_train = balance_classes(x_train_analog, y_train, rng=rng)

    # Calibrate the delta threshold on validation windows if not fixed.
    if delta_threshold is None:
        target_rate = 0.10
        best_th = float(delta_candidates[0])
        best_dist = float("inf")
        val_sample = x_val_analog[: min(2000, len(x_val_analog))]
        for cand in delta_candidates:
            rate = float(delta_encode(val_sample, threshold=cand).mean())
            dist = abs(rate - target_rate)
            if dist < best_dist:
                best_dist = dist
                best_th = float(cand)
        chosen_th = best_th
    else:
        chosen_th = float(delta_threshold)

    x_train = delta_encode(x_train_analog, threshold=chosen_th)
    x_val = delta_encode(x_val_analog, threshold=chosen_th)
    x_test = delta_encode(x_test_analog, threshold=chosen_th)

    return SubjectSplitData(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        train_mean=train_mean,
        train_std=train_std,
        delta_threshold=chosen_th,
    )


def build_split_dataloaders(
    split_data: SubjectSplitData,
    batch_size: int = 64,
    pin_memory: bool = False,
):
    """Wrap subject-wise train, val, and test spike arrays into PyTorch DataLoaders."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    def _make_loader(x_arr: np.ndarray, y_arr: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.as_tensor(x_arr, dtype=torch.float32),
            torch.as_tensor(y_arr, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)

    return (
        _make_loader(split_data.x_train, split_data.y_train, shuffle=True),
        _make_loader(split_data.x_val, split_data.y_val, shuffle=False),
        _make_loader(split_data.x_test, split_data.y_test, shuffle=False),
    )
