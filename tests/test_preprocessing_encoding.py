"""Unit tests for sEMG preprocessing, windowing, and delta spike encoding (CPU, synthetic only)."""

from __future__ import annotations

import numpy as np
import pytest

from emg_snn.data.preprocessing import (
    augment_emg,
    create_sliding_windows,
    generate_synthetic_emg_dataframe,
    moving_average,
    preprocess_emg_signals,
)
from emg_snn.encoding.encoders import delta_encode, encode_emg_numpy, multi_threshold_encode


def test_moving_average_preserves_length_and_constants():
    signal = np.full(37, 3.0)
    smoothed = moving_average(signal, 5)
    assert smoothed.shape == signal.shape
    np.testing.assert_allclose(smoothed, 3.0)


def test_moving_average_window_of_one_returns_copy():
    signal = np.arange(10, dtype=np.float32)
    out = moving_average(signal, 1)
    np.testing.assert_array_equal(out, signal)
    assert out is not signal


def test_preprocess_rectifies_and_scales_to_unit_interval():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(400, 4)).astype(np.float32)
    out = preprocess_emg_signals(raw, moving_avg_window=10)
    assert out.shape == raw.shape
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0 + 1e-6
    np.testing.assert_allclose(out.min(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(out.max(axis=0), 1.0, atol=1e-6)
    # Rectification makes the output sign-invariant.
    np.testing.assert_allclose(preprocess_emg_signals(-raw, moving_avg_window=10), out, atol=1e-6)


def test_preprocess_standardize_gives_zero_mean_unit_std():
    rng = np.random.default_rng(1)
    out = preprocess_emg_signals(rng.normal(size=(500, 3)), moving_avg_window=5, standardize=True)
    np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(out.std(axis=0), 1.0, atol=1e-3)


def test_decimation_by_slicing_matches_subject_split_convention():
    """subject_split decimates 2 kHz envelopes by keeping every Nth sample."""
    signals = np.arange(2000 * 12, dtype=np.float32).reshape(2000, 12)
    decimated = signals[::4]
    assert decimated.shape == (500, 12)
    np.testing.assert_array_equal(decimated[1], signals[4])


def test_sliding_windows_shapes_and_contents():
    signals = np.arange(100 * 2, dtype=np.float32).reshape(100, 2)
    labels = np.zeros(100, dtype=np.int64)
    windows, window_labels = create_sliding_windows(signals, labels, window_size=20, stride=10)
    # The loader uses (len - window_size) // stride windows.
    assert windows.shape == (8, 20, 2)
    assert window_labels.shape == (8,)
    np.testing.assert_array_equal(windows[0], signals[0:20])
    np.testing.assert_array_equal(windows[3], signals[30:50])


def test_sliding_windows_use_majority_label():
    signals = np.zeros((40, 1), dtype=np.float32)
    labels = np.array([1] * 12 + [2] * 28, dtype=np.int64)
    _, window_labels = create_sliding_windows(signals, labels, window_size=20, stride=10)
    assert window_labels.tolist() == [1, 2]


def test_sliding_windows_short_signal_returns_empty():
    windows, window_labels = create_sliding_windows(
        np.zeros((10, 3), dtype=np.float32), np.zeros(10, dtype=np.int64), window_size=20, stride=5
    )
    assert windows.shape == (0, 20, 3)
    assert window_labels.shape == (0,)


def test_sliding_windows_subsample_is_reproducible():
    signals = np.random.default_rng(2).normal(size=(1000, 2)).astype(np.float32)
    labels = np.zeros(1000, dtype=np.int64)
    a, _ = create_sliding_windows(signals, labels, 20, 10, subsample_ratio=0.5, rng=np.random.default_rng(7))
    b, _ = create_sliding_windows(signals, labels, 20, 10, subsample_ratio=0.5, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    assert 0 < len(a) < (1000 - 20) // 10


def test_augment_emg_keeps_shape_and_dtype():
    window = np.ones((50, 12), dtype=np.float32)
    rng = np.random.default_rng(3)
    for _ in range(10):
        out = augment_emg(window, rng=rng)
        assert out.shape == window.shape
        assert out.dtype == np.float32


def test_synthetic_dataframe_has_requested_classes():
    df = generate_synthetic_emg_dataframe(num_samples=600, num_channels=4, classes=(0, 1, 5), seed=0)
    assert df.shape == (600, 5)
    assert [c for c in df.columns if c.startswith("EMG_")] == ["EMG_1", "EMG_2", "EMG_3", "EMG_4"]
    assert set(df["stimulus"].unique()) == {0, 1, 5}


def test_delta_encode_up_down_channels_3d():
    windows = np.array([[[0.0], [0.3], [0.3], [0.0]]], dtype=np.float32)
    spikes = delta_encode(windows, threshold=0.1)
    assert spikes.shape == (1, 4, 2)
    assert spikes[0, :, 0].tolist() == [0.0, 1.0, 0.0, 0.0]  # UP
    assert spikes[0, :, 1].tolist() == [0.0, 0.0, 0.0, 1.0]  # DOWN


def test_delta_encode_2d_matches_3d():
    window = np.random.default_rng(4).normal(size=(30, 5)).astype(np.float32)
    np.testing.assert_array_equal(delta_encode(window, 0.2), delta_encode(window[None], 0.2)[0])


def test_delta_encode_first_step_is_silent_and_binary():
    windows = np.random.default_rng(5).normal(size=(6, 25, 3)).astype(np.float32)
    spikes = delta_encode(windows, threshold=0.05)
    assert set(np.unique(spikes)) <= {0.0, 1.0}
    assert spikes[:, 0].sum() == 0
    # A sample cannot fire UP and DOWN on the same channel at once.
    assert not np.any(spikes[..., :3] * spikes[..., 3:])


def test_delta_event_density_decreases_with_threshold():
    windows = np.random.default_rng(6).normal(scale=0.1, size=(50, 50, 12)).astype(np.float32)
    densities = [float(delta_encode(windows, th).mean()) for th in (0.02, 0.04, 0.06, 0.10)]
    assert densities == sorted(densities, reverse=True)
    assert densities[0] > densities[-1]


def test_delta_encode_rejects_other_ranks():
    with pytest.raises(ValueError):
        delta_encode(np.zeros(5, dtype=np.float32))


def test_multi_threshold_encode_levels():
    window = np.array([[0.2], [0.4], [0.6], [0.8]], dtype=np.float32)
    spikes = multi_threshold_encode(window, timesteps=4, thresholds=(0.3, 0.5, 0.7))
    assert spikes.shape == (4, 3)
    assert spikes.sum(axis=1).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_encode_emg_numpy_rejects_unknown_method():
    with pytest.raises(ValueError):
        encode_emg_numpy(np.zeros((4, 2), dtype=np.float32), timesteps=4, method="unknown")
