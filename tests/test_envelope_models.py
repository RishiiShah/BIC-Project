"""Checks for the feature representation and repetition-level isolation."""

from pathlib import Path

import numpy as np


def test_relative_amplitude_is_gain_invariant(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_envelope_models import envelope_features

    windows = np.arange(1, 31, dtype=np.float32).reshape(1, 10, 3)
    features = envelope_features(windows)
    amplified = envelope_features(windows * 2)
    assert features.shape == (1, 5, 6)
    np.testing.assert_allclose(amplified[..., 3:], features[..., 3:], atol=1e-6)
    np.testing.assert_allclose(amplified[..., :3] - features[..., :3], np.log(2), atol=1e-6)


def test_calibration_excludes_windows_crossing_repetitions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from calibrate_envelope_models import repetition_masks

    labels = np.repeat([1, 2, 2, 1, 0], 4)
    repetitions = np.repeat([1, 1, 2, 2, 0], 4)
    _, enroll, evaluate = repetition_masks(labels, repetitions, 4, 2, [1, 2])
    np.testing.assert_array_equal(np.flatnonzero(enroll), [0, 2])
    np.testing.assert_array_equal(np.flatnonzero(evaluate), [4, 6])
