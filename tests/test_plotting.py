"""Headless tests for the matplotlib helpers in emg_snn.evaluation.plotting."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from emg_snn.evaluation.plotting import (
    plot_confusion_matrix,
    plot_hyperparameter_curve,
    plot_learning_curves,
    plot_model_comparison,
    plot_per_class_f1,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
CLASS_NAMES = ["Fist", "Point", "Wrist Flexion"]


def _assert_png(path) -> None:
    assert path.exists()
    assert path.stat().st_size > 1000
    assert path.read_bytes()[:8] == PNG_MAGIC


@pytest.fixture(autouse=True)
def _no_leaked_figures():
    plt.close("all")
    yield
    assert plt.get_fignums() == [], "plot helper left a figure open"


@pytest.mark.parametrize("loss", [[1.2, 0.9, 0.7], None])
def test_learning_curves(tmp_path, loss):
    out = plot_learning_curves([0.3, 0.5, 0.6], [0.2, 0.4, 0.45], loss, tmp_path / "curves.png")
    _assert_png(out)


def test_learning_curves_creates_parent_dirs(tmp_path):
    out = plot_learning_curves([0.1], [0.1], None, tmp_path / "nested" / "dir" / "curves.png")
    _assert_png(out)


def test_confusion_matrix(tmp_path):
    targets = [0, 1, 2, 2, 1, 0]
    preds = [0, 2, 2, 1, 1, 0]
    out = plot_confusion_matrix(targets, preds, CLASS_NAMES, accuracy=4 / 6, output_path=tmp_path / "cm.png")
    _assert_png(out)


def test_confusion_matrix_with_unseen_class(tmp_path):
    # Class 2 never appears; the matrix should still be built with every label.
    out = plot_confusion_matrix([0, 1, 0], [0, 1, 1], CLASS_NAMES, accuracy=2 / 3, output_path=tmp_path / "cm.png")
    _assert_png(out)


def test_hyperparameter_curve(tmp_path):
    out = plot_hyperparameter_curve([0.5, 0.7, 0.9], [0.15, 0.17, 0.16], "beta", "Decay sweep", tmp_path / "hp.png")
    _assert_png(out)


def test_model_comparison(tmp_path):
    ff = {"accuracy": 0.17, "macro_f1": 0.16, "avg_spikes_per_sample": 1200.0, "latency_ms_per_window": 0.05}
    rlif = {"accuracy": 0.17, "macro_f1": 0.15, "avg_spikes_per_sample": 1500.0, "latency_ms_per_window": 0.07}
    _assert_png(plot_model_comparison(ff, rlif, tmp_path / "comparison.png"))


def test_per_class_f1_tolerates_missing_names(tmp_path):
    ff = {"Fist": 0.3, "Point": 0.1, "Wrist Flexion": 0.2}
    rlif = {"Fist": 0.25}
    _assert_png(plot_per_class_f1(ff, rlif, CLASS_NAMES, tmp_path / "f1.png"))
