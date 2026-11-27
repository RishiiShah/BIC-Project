"""Neural encoding schemes: Direct current pass-through, Poisson rate coding, and threshold coding."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def normalize_to_unit_interval(data):
    """Scale a PyTorch tensor to ``[0, 1]`` for Poisson rate encoding."""
    import torch

    d_min = data.min()
    d_max = data.max()
    normed = (data - d_min) / (d_max - d_min + 1e-6)
    return torch.clamp(normed, 0.0, 1.0)


def rate_encode(data, timesteps: int):
    """Convert analog EMG tensors ``(B, T, C)`` into Poisson spike trains ``(timesteps, B, T, C)``."""
    from snntorch import spikegen

    unit_data = normalize_to_unit_interval(data)
    return spikegen.rate(unit_data, num_steps=timesteps)


def multi_threshold_encode(
    emg_window: np.ndarray,
    timesteps: int,
    thresholds: Tuple[float, ...] = (0.3, 0.5, 0.7),
) -> np.ndarray:
    """Encode an analog EMG window into multi-level threshold-crossing spike channels."""
    t_len, channels = emg_window.shape
    num_steps = min(t_len, timesteps)
    spikes = np.zeros((timesteps, channels * len(thresholds)), dtype=np.float32)

    for level_idx, thresh in enumerate(thresholds):
        start_ch = level_idx * channels
        end_ch = (level_idx + 1) * channels
        spikes[:num_steps, start_ch:end_ch] = (
            emg_window[:num_steps] > thresh
        ).astype(np.float32)

    return spikes


def rate_temporal_encode(
    emg_window: np.ndarray,
    timesteps: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Combine stochastic rate coding with normalized temporal derivative spikes."""
    if rng is None:
        rng = np.random.default_rng()

    t_len, channels = emg_window.shape
    num_steps = min(t_len, timesteps)
    spikes = np.zeros((timesteps, channels * 2), dtype=np.float32)

    mean_act = np.mean(emg_window, axis=0, keepdims=True)
    for t in range(num_steps):
        prob = emg_window[t] * 0.5 + mean_act * 0.5
        spikes[t, :channels] = (rng.random(channels) < prob).astype(np.float32)

    diff = np.diff(emg_window, axis=0, prepend=emg_window[0:1])
    diff_min, diff_max = diff.min(), diff.max()
    diff_norm = (diff - diff_min) / (diff_max - diff_min + 1e-8)
    spikes[:num_steps, channels:] = (diff_norm[:num_steps] > 0.5).astype(np.float32)
    return spikes


def delta_encode(
    windows: np.ndarray,
    threshold: float = 0.05,
) -> np.ndarray:
    """Convert normalized EMG windows ``(N, T, C)`` into UP/DOWN delta spikes ``(N, T, 2*C)``.

    Following Donati et al. (2019), an UP spike fires when ``x[t] - x[t-1] > threshold``
    (channels ``0..C-1``) and a DOWN spike fires when ``x[t] - x[t-1] < -threshold``
    (channels ``C..2C-1``).
    """
    if windows.ndim == 2:
        diff = np.diff(windows, axis=0, prepend=windows[:1, :])
        up_spikes = (diff > threshold).astype(np.float32)
        down_spikes = (diff < -threshold).astype(np.float32)
        return np.concatenate([up_spikes, down_spikes], axis=-1)

    if windows.ndim == 3:
        diff = np.diff(windows, axis=1, prepend=windows[:, :1, :])
        up_spikes = (diff > threshold).astype(np.float32)
        down_spikes = (diff < -threshold).astype(np.float32)
        return np.concatenate([up_spikes, down_spikes], axis=-1)

    raise ValueError(f"Expected 2D or 3D EMG array for delta_encode, got shape {windows.shape}")


def encode_emg_numpy(
    emg_window: np.ndarray,
    timesteps: int,
    method: str = "multi_threshold",
) -> np.ndarray:
    """Dispatch NumPy spike encoding by name (``multi_threshold`` or ``rate_temporal``)."""
    if method == "multi_threshold":
        return multi_threshold_encode(emg_window, timesteps)
    if method == "rate_temporal":
        return rate_temporal_encode(emg_window, timesteps)
    raise ValueError(f"Unsupported NumPy spike encoding method: {method!r}")
