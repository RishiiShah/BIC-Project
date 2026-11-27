"""Signal preprocessing, sliding-window segmentation, and augmentation for sEMG."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def moving_average(signal: np.ndarray, window_size: int) -> np.ndarray:
    """Apply zero-phase-padded moving-average smoothing to a 1D EMG channel."""
    if window_size <= 1:
        return signal.copy()
    pad_left = window_size // 2
    pad_right = window_size // 2
    padded = np.pad(signal, (pad_left, pad_right), mode="edge")
    smoothed = np.convolve(padded, np.ones(window_size) / window_size, mode="valid")
    return smoothed[: len(signal)]


def preprocess_emg_signals(
    x_raw: np.ndarray,
    moving_avg_window: int = 50,
    standardize: bool = False,
) -> np.ndarray:
    """Full-wave rectify, smooth, min-max normalize, and optionally standardize EMG channels.

    Args:
        x_raw: Raw sEMG array of shape ``(num_samples, num_channels)``.
        moving_avg_window: Moving-average filter length in samples.
        standardize: If True, apply per-channel zero-mean/unit-variance scaling after
            ``[0, 1]`` min-max normalization.

    Returns:
        Preprocessed float32 array of shape ``(num_samples, num_channels)``.
    """
    x_rect = np.abs(x_raw).astype(np.float32)
    x_smooth = np.zeros_like(x_rect, dtype=np.float32)

    for ch in range(x_rect.shape[1]):
        x_smooth[:, ch] = moving_average(x_rect[:, ch], moving_avg_window)

    for ch in range(x_smooth.shape[1]):
        col_min = x_smooth[:, ch].min()
        col_max = x_smooth[:, ch].max()
        if col_max > col_min:
            x_smooth[:, ch] = (x_smooth[:, ch] - col_min) / (col_max - col_min)

    if standardize:
        means = x_smooth.mean(axis=0)
        stds = x_smooth.std(axis=0) + 1e-6
        x_smooth = (x_smooth - means) / stds

    return x_smooth.astype(np.float32)


def create_sliding_windows(
    signals: np.ndarray,
    labels: np.ndarray,
    window_size: int = 50,
    stride: int = 40,
    subsample_ratio: float = 1.0,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice continuous EMG signals into overlapping windows with majority-vote labels."""
    if rng is None:
        rng = np.random.default_rng()

    num_windows = (len(signals) - window_size) // stride
    if num_windows <= 0:
        return np.empty((0, window_size, signals.shape[1]), dtype=np.float32), np.empty(
            (0,), dtype=np.int64
        )

    windows = []
    window_labels = []
    for idx in range(num_windows):
        if subsample_ratio < 1.0 and rng.random() > subsample_ratio:
            continue
        start = idx * stride
        end = start + window_size
        majority_label = int(np.bincount(labels[start:end]).argmax())
        windows.append(signals[start:end])
        window_labels.append(majority_label)

    if not windows:
        return np.empty((0, window_size, signals.shape[1]), dtype=np.float32), np.empty(
            (0,), dtype=np.int64
        )

    return np.asarray(windows, dtype=np.float32), np.asarray(
        window_labels, dtype=np.int64
    )


def augment_emg(
    window: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply stochastic Gaussian noise, amplitude scaling, or temporal shift augmentation."""
    if rng is None:
        rng = np.random.default_rng()

    aug_type = rng.choice(["noise", "scale", "shift"])
    if aug_type == "noise":
        return (window + rng.normal(0.0, 0.03, size=window.shape)).astype(np.float32)
    if aug_type == "scale":
        return (window * rng.uniform(0.95, 1.05)).astype(np.float32)

    shift = int(rng.integers(-2, 3))
    return np.roll(window, shift, axis=0).astype(np.float32)


def generate_synthetic_emg_dataframe(
    num_samples: int = 4000,
    num_channels: int = 12,
    classes: Tuple[int, ...] = (0, 1, 5, 6, 11, 13),
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic Ninapro-compatible DataFrame for smoke tests and offline demos."""
    rng = np.random.default_rng(seed)
    block_len = max(60, num_samples // len(classes))
    emg_data = np.zeros((num_samples, num_channels), dtype=np.float32)
    labels = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        cls_idx = (i // block_len) % len(classes)
        cls_id = classes[cls_idx]
        labels[i] = cls_id
        # Give each gesture a distinct spatial channel activation signature.
        active_ch = cls_idx % num_channels
        emg_data[i] = rng.normal(0.0, 0.05, size=num_channels)
        emg_data[i, active_ch] += 0.6 + 0.2 * np.sin(0.2 * i)
        emg_data[i, (active_ch + 1) % num_channels] += 0.3

    df_dict = {f"EMG_{ch + 1}": emg_data[:, ch] for ch in range(num_channels)}
    df_dict["stimulus"] = labels
    return pd.DataFrame(df_dict)
