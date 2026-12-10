"""Schema checks for the frozen run records in docs/experiment_runs/.

These files are the committed evidence behind the README and report tables. The tests only
read them; nothing is retrained.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "docs" / "experiment_runs"

EXPECTED_FILES = (
    "calibration.json",
    "envelope.json",
    "gain-jitter.json",
    "original-ablation.json",
    "original-benchmark.json",
    "original-comparison.json",
    "reference-rerun.json",
    "reference-serial-timing.json",
)
PROPOSAL_METRIC_KEYS = {
    "accuracy",
    "macro_f1",
    "avg_spikes_per_sample",
    "avg_hidden_spikes_per_sample",
    "avg_output_spikes_per_sample",
    "hidden_firing_rate",
    "latency_ms_per_window",
    "num_samples",
}
NUM_CLASSES = 17
TEST_WINDOWS = 22500


def _load(name: str):
    return json.loads((RUNS / name).read_text(encoding="utf-8"))


def _is_fraction(value) -> bool:
    return isinstance(value, (int, float)) and 0.0 <= value <= 1.0


def _assert_scores(block: dict) -> None:
    assert _is_fraction(block["accuracy"]), block
    assert _is_fraction(block["macro_f1"]), block


def test_all_expected_records_exist_and_parse():
    found = {p.name for p in RUNS.glob("*.json")}
    assert set(EXPECTED_FILES) <= found
    for name in found:
        _load(name)


@pytest.mark.parametrize("name", ["original-comparison.json", "reference-rerun.json"])
def test_comparison_records(name):
    data = _load(name)
    assert {"config", "per_class_f1", "top_confusions", "feedforward", "recurrent"} <= set(data)

    cfg = data["config"]
    assert cfg["train_subjects"] == [1, 2, 3, 4, 5, 6, 7]
    assert cfg["val_subjects"] == [8]
    assert cfg["test_subjects"] == [9, 10]
    assert cfg["num_classes"] == NUM_CLASSES
    assert cfg["test_windows"] == TEST_WINDOWS

    for model in ("feedforward", "recurrent"):
        metrics = data[model]
        assert PROPOSAL_METRIC_KEYS <= set(metrics)
        _assert_scores(metrics)
        assert _is_fraction(metrics["best_val_accuracy"])
        assert _is_fraction(metrics["hidden_firing_rate"])
        assert metrics["num_samples"] == TEST_WINDOWS
        assert metrics["latency_ms_per_window"] > 0
        assert metrics["avg_spikes_per_sample"] == pytest.approx(
            metrics["avg_hidden_spikes_per_sample"] + metrics["avg_output_spikes_per_sample"]
        )

        per_class = data["per_class_f1"][model]
        assert len(per_class) == NUM_CLASSES
        assert all(_is_fraction(v) for v in per_class.values())

        for confusion in data["top_confusions"][model]:
            assert confusion["true_gesture"] in per_class
            assert confusion["pred_gesture"] in per_class
            assert confusion["count"] > 0
            assert _is_fraction(confusion["true_class_rate"])


def test_rerun_reproduces_original_scores():
    original, rerun = _load("original-comparison.json"), _load("reference-rerun.json")
    for model in ("feedforward", "recurrent"):
        for key in ("accuracy", "macro_f1", "avg_spikes_per_sample", "best_val_accuracy"):
            assert rerun[model][key] == pytest.approx(original[model][key])


def test_readme_headline_matches_comparison_record():
    data = _load("original-comparison.json")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for model in ("feedforward", "recurrent"):
        for key in ("accuracy", "macro_f1"):
            assert f"{data[model][key] * 100:.2f}%" in readme, (model, key)


def test_ablation_record_covers_full_grid():
    rows = _load("original-ablation.json")
    grid = {(r["model"], r["hidden_size"], r["beta"]) for r in rows}
    expected = {
        (m, h, b)
        for m in ("FeedForwardSNN", "RecurrentSNN")
        for h in (64, 128, 256)
        for b in (0.7, 0.9)
    }
    assert grid == expected
    assert len(rows) == len(expected)
    for row in rows:
        assert PROPOSAL_METRIC_KEYS <= set(row)
        _assert_scores(row)
        assert row["num_samples"] == TEST_WINDOWS


def test_benchmark_record():
    data = _load("original-benchmark.json")
    assert data["epochs"] == 8
    models = [r["model"] for r in data["results"]]
    assert len(models) == 6 == len(set(models))
    assert {"ANN_Delta_MLP", "FeedForwardSNN", "RecurrentSNN", "DirectPureSNN"} <= set(models)
    for row in data["results"]:
        assert {"params", "best_val_accuracy", "test_accuracy", "macro_f1", "latency_ms_per_window"} <= set(row)
        assert row["params"] > 0
        assert _is_fraction(row["test_accuracy"])
        assert _is_fraction(row["macro_f1"])
        assert _is_fraction(row["best_val_accuracy"])


@pytest.mark.parametrize("name", ["envelope.json", "gain-jitter.json"])
def test_envelope_records(name):
    data = _load(name)
    assert data["synthetic"] is False
    assert data["epochs"] == 30
    assert data["train_subjects"] == [1, 2, 3, 4, 5, 6, 7]
    assert data["val_subjects"] == [8]
    assert data["test_subjects"] == [9, 10]
    if name == "gain-jitter.json":
        assert data["gain_jitter"] > 0
    for model in ("ann", "snn"):
        result = data["results"][model]
        assert 1 <= result["validation"]["epoch"] <= data["epochs"]
        _assert_scores(result["validation"])
        _assert_scores(result["test"])
        assert set(result["subjects"]) == {"9", "10"}
        for scores in result["subjects"].values():
            _assert_scores(scores)


def test_calibration_record():
    data = _load("calibration.json")
    for model in ("ann", "snn"):
        block = data[model]
        assert block["epochs"] >= 1
        (curve,) = block["validation"]
        assert len(curve) >= block["epochs"]
        for scores in curve.values():
            _assert_scores(scores)
        assert set(block["subjects"]) == {"9", "10"}
        for subject in block["subjects"].values():
            assert subject["enrollment_windows"] > 0
            assert subject["evaluation_windows"] > subject["enrollment_windows"]
            _assert_scores(subject["zero_shot"])
            _assert_scores(subject["calibrated"])


def test_serial_timing_record():
    data = _load("reference-serial-timing.json")
    for model in ("feedforward", "recurrent"):
        trials = data[model]["trials"]
        assert len(trials) >= 1 and all(t > 0 for t in trials)
        assert data[model]["median_ms_per_window"] == pytest.approx(sorted(trials)[len(trials) // 2])
