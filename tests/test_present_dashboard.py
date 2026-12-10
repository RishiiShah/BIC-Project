"""Smoke tests for scripts/present_dashboard.py without a browser (synthetic data, CPU)."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 17


def _load_dashboard_module():
    spec = importlib.util.spec_from_file_location("present_dashboard", ROOT / "scripts" / "present_dashboard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dashboard():
    return _load_dashboard_module()


@pytest.fixture(scope="module")
def demo_ctx(dashboard):
    return dashboard.DemoContext(use_synthetic=True, device_pref="cpu")


def _check_model_result(result: dict, class_names: list) -> None:
    assert 0 <= result["pred_idx"] < NUM_CLASSES
    assert result["pred_label"] == class_names[result["pred_idx"]]
    assert isinstance(result["correct"], bool)
    assert result["hidden_spikes"] >= 0
    assert result["output_spikes"] >= 0
    assert result["latency_ms"] >= 0
    assert len(result["top3"]) == 3
    assert all(item["label"] in class_names for item in result["top3"])
    spikes = [item["spikes"] for item in result["top3"]]
    assert spikes == sorted(spikes, reverse=True)


def test_context_uses_synthetic_data(demo_ctx):
    assert demo_ctx.using_synthetic is True
    assert len(demo_ctx.class_names) == NUM_CLASSES
    assert len(demo_ctx.x_test) == len(demo_ctx.y_test) > 0
    assert demo_ctx.x_test.shape[2] == 24  # 12 channels x UP/DOWN


def test_predict_sample_zero(demo_ctx):
    sample = demo_ctx.predict_sample(0)
    assert sample["index"] == 0
    assert sample["total_test_windows"] == len(demo_ctx.y_test)
    assert sample["true_label"] == demo_ctx.class_names[sample["true_idx"]]
    assert sample["using_synthetic"] is True
    assert sample["device"] == "cpu"
    assert isinstance(sample["checkpoints_loaded"], bool)

    raster = sample["raster"]
    assert len(raster) == demo_ctx.x_test.shape[1]
    assert all(len(row) == 24 for row in raster)
    assert sample["input_spike_count"] == sum(map(sum, raster))

    for model in ("feedforward", "recurrent"):
        _check_model_result(sample[model], demo_ctx.class_names)

    json.dumps(sample)  # the HTTP endpoint serializes this payload


def test_predict_sample_wraps_index(demo_ctx):
    n = len(demo_ctx.y_test)
    assert demo_ctx.predict_sample(n + 2)["index"] == 2
    assert demo_ctx.predict_sample(-1)["index"] == n - 1


def test_predict_endpoint_serves_json(dashboard, demo_ctx):
    handler = dashboard.create_handler(demo_ctx, "<html>ok</html>")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urlopen(f"{base}/api/predict?index=3", timeout=10) as resp:
            assert resp.headers["Content-Type"] == "application/json"
            payload = json.loads(resp.read())
        assert payload["index"] == 3
        assert {"feedforward", "recurrent", "raster", "true_label"} <= set(payload)

        with urlopen(f"{base}/", timeout=10) as resp:
            assert resp.read() == b"<html>ok</html>"
    finally:
        server.shutdown()
        server.server_close()
