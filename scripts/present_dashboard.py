#!/usr/bin/env python3
"""Interactive local presentation and live SNN gesture inference dashboard."""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch

from emg_snn.config import EXERCISE_B_CLASSES, NINAPRO_DB2_E1_CLASSES, describe_device, get_device, load_config
from emg_snn.data.subject_split import load_subject_split_datasets
from emg_snn.models.proposal_snn import FeedForwardSNN, RecurrentSNN


class DemoContext:
    """Holds loaded test windows and trained FeedForwardSNN / RecurrentSNN models."""

    def __init__(self, use_synthetic: bool = False, device_pref: str = "auto") -> None:
        self.device = get_device(device_pref)
        self.cfg = load_config(ROOT_DIR / "configs" / "proposal_ff_vs_rlif.json")
        self.class_names = [NINAPRO_DB2_E1_CLASSES[c] for c in EXERCISE_B_CLASSES]

        has_real = (ROOT_DIR / self.cfg.data_dir / "S9_E1_A1_combined.csv").exists()
        self.using_synthetic = use_synthetic or not has_real

        split = load_subject_split_datasets(
            data_dir=ROOT_DIR / self.cfg.data_dir,
            train_subjects=self.cfg.train_subjects,
            val_subjects=self.cfg.val_subjects,
            test_subjects=self.cfg.test_subjects,
            target_classes=EXERCISE_B_CLASSES,
            num_inputs=self.cfg.num_inputs,
            window_size=self.cfg.window_size,
            stride=self.cfg.stride,
            moving_avg_window=self.cfg.moving_avg_window,
            downsample_factor=self.cfg.downsample_factor,
            delta_threshold=0.1,
            balance_train=False,
            use_synthetic=self.using_synthetic,
            seed=self.cfg.seed,
        )
        self.x_test = split.x_test
        self.y_test = split.y_test

        self.ff_model = FeedForwardSNN(
            input_size=24,
            hidden_size=self.cfg.hidden_size,
            num_classes=17,
            beta=self.cfg.v_decay,
            threshold=self.cfg.threshold,
        ).to(self.device)
        self.rlif_model = RecurrentSNN(
            input_size=24,
            hidden_size=self.cfg.hidden_size,
            num_classes=17,
            beta=self.cfg.v_decay,
            threshold=self.cfg.threshold,
        ).to(self.device)

        ff_ckpt = ROOT_DIR / self.cfg.output_dir / "best_feedforward.pth"
        rl_ckpt = ROOT_DIR / self.cfg.output_dir / "best_recurrent.pth"
        self.checkpoints_loaded = ff_ckpt.exists() and rl_ckpt.exists()
        if ff_ckpt.exists():
            self.ff_model.load_state_dict(torch.load(ff_ckpt, map_location=self.device))
        if rl_ckpt.exists():
            self.rlif_model.load_state_dict(torch.load(rl_ckpt, map_location=self.device))

        self.ff_model.eval()
        self.rlif_model.eval()

    def predict_sample(self, index: int) -> Dict[str, Any]:
        idx = int(index) % len(self.y_test)
        x_np = self.x_test[idx]
        y_true = int(self.y_test[idx])
        x_tensor = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        def _run(model) -> Dict[str, Any]:
            with torch.no_grad():
                t0 = time.perf_counter()
                spk_out, hid_spk, out_spk = model.forward_with_spike_breakdown(x_tensor)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                counts = spk_out.sum(dim=0).squeeze(0).cpu().numpy()
                pred_idx = int(np.argmax(counts))
                top3_idx = np.argsort(-counts)[:3]
                return {
                    "pred_idx": pred_idx,
                    "pred_label": self.class_names[pred_idx],
                    "correct": pred_idx == y_true,
                    "hidden_spikes": int(hid_spk.item()),
                    "output_spikes": int(out_spk.item()),
                    "latency_ms": round(dt_ms, 3),
                    "top3": [
                        {"label": self.class_names[int(k)], "spikes": int(counts[int(k)])}
                        for k in top3_idx
                    ],
                }

        # Downsample raster matrix (50 timesteps x 24 channels) as compact ints for canvas display.
        return {
            "index": idx,
            "total_test_windows": len(self.y_test),
            "true_idx": y_true,
            "true_label": self.class_names[y_true],
            "device": describe_device(self.device),
            "using_synthetic": self.using_synthetic,
            "checkpoints_loaded": self.checkpoints_loaded,
            "input_spike_count": int(x_np.sum()),
            "raster": x_np.astype(int).tolist(),
            "feedforward": _run(self.ff_model),
            "recurrent": _run(self.rlif_model),
        }


# name -> (local output written by a fresh run, frozen record committed to Git, empty default)
DASHBOARD_RECORDS: Dict[str, Tuple[str, str, Any]] = {
    "comparison": ("outputs/proposal_comparison/comparison_metrics.json", "original-comparison.json", {}),
    "ablations": ("outputs/proposal_comparison/ablations/ablation_results.json", "original-ablation.json", []),
    "snn_ann": ("outputs/snn_vs_ann_benchmark/snn_vs_ann_results.json", "original-benchmark.json", {"results": []}),
    "envelope": ("outputs/envelope_models/metrics.json", "envelope.json", {}),
    "gain_jitter": ("outputs/envelope_gain_jitter/metrics.json", "gain-jitter.json", {}),
    "calibration": ("outputs/envelope_models/calibration_metrics.json", "calibration.json", {}),
}

ENVELOPE_MODELS = (("ann", "Log-envelope ANN"), ("snn", "Log-envelope SNN"))


def _pct(value: Any) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _envelope_rows(record: dict, suffix: str = "") -> str:
    """Table rows for a train_envelope_models.py metrics record."""
    rows = []
    for key, label in ENVELOPE_MODELS:
        row = record.get("results", {}).get(key)
        if not row:
            continue
        val, test = row.get("validation", {}), row.get("test", {})
        subjects = row.get("subjects", {})
        per_subject = ", ".join(f"S{s}: {_pct(v.get('accuracy'))}" for s, v in subjects.items())
        rows.append(
            f"<tr><td>{label}{suffix}</td><td>{val.get('epoch', '—')}</td><td>{_pct(val.get('macro_f1'))}</td>"
            f"<td><b>{_pct(test.get('accuracy'))}</b></td><td>{_pct(test.get('macro_f1'))}</td><td>{per_subject}</td></tr>"
        )
    return "".join(rows)


def _calibration_rows(record: dict) -> str:
    """Table rows for a calibrate_envelope_models.py metrics record."""
    rows = []
    for key, label in ENVELOPE_MODELS:
        row = record.get(key)
        if not row:
            continue
        for subject, scores in row.get("subjects", {}).items():
            before, after = scores.get("zero_shot", {}), scores.get("calibrated", {})
            rows.append(
                f"<tr><td>{label}</td><td>{subject}</td><td>{row.get('epochs', '—')}</td>"
                f"<td>{scores.get('evaluation_windows', 0):,}</td>"
                f"<td>{_pct(before.get('accuracy'))} &rarr; <b>{_pct(after.get('accuracy'))}</b></td>"
                f"<td>{_pct(before.get('macro_f1'))} &rarr; <b>{_pct(after.get('macro_f1'))}</b></td></tr>"
            )
    return "".join(rows)


def load_dashboard_records(root: Path = ROOT_DIR) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Load each results table from ``outputs/`` or, failing that, ``docs/experiment_runs/``.

    Returns the loaded records and a label per record naming the file it came from,
    so a fresh clone shows the recorded tables without re-training.
    """
    records: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    frozen_dir = root / "docs" / "experiment_runs"
    for name, (local, frozen, default) in DASHBOARD_RECORDS.items():
        for candidate in (root / local, frozen_dir / frozen):
            if candidate.exists():
                records[name] = json.loads(candidate.read_text(encoding="utf-8"))
                sources[name] = candidate.relative_to(root).as_posix()
                break
        else:
            records[name] = default
            sources[name] = "no record found"
    return records, sources


def _source_note(sources: Dict[str, str], name: str) -> str:
    source = sources.get(name, "no record found")
    kind = "Frozen run record" if source.startswith("docs/") else "Local run output"
    if source == "no record found":
        kind = "Missing"
    return f'<p class="source">{kind}: <code>{source}</code></p>'


def _build_html(
    comp: dict,
    ablations: list,
    snn_ann: dict,
    sources: Dict[str, str] | None = None,
    envelope: dict | None = None,
    gain_jitter: dict | None = None,
    calibration: dict | None = None,
) -> str:
    sources = sources or {}
    env_rows = _envelope_rows(envelope or {}) + _envelope_rows(gain_jitter or {}, " + gain jitter")
    cal_rows = _calibration_rows(calibration or {})
    jitter_sd = (gain_jitter or {}).get("gain_jitter")
    jitter_note = "" if jitter_sd is None else f" (log-space SD {jitter_sd})"
    ff = comp.get("feedforward", {})
    rl = comp.get("recurrent", {})

    def validation_score(row: dict) -> str:
        # Older runs recorded the source ANN score for the converted model.
        key = "validation_accuracy" if row["model"] == "MediumCNN->SNN" else "best_val_accuracy"
        score = row.get(key)
        return "—" if score is None else f"{score:.2%}"

    sa_rows = "".join(
        f"<tr><td>{r['model']}</td><td>{r['params']:,}</td>"
        f"<td>{validation_score(r)}</td><td><b>{r['test_accuracy']*100:.2f}%</b></td>"
        f"<td>{r['macro_f1']*100:.2f}%</td><td>{r['latency_ms_per_window']:.4f}</td></tr>"
        for r in snn_ann.get("results", [])
    )
    abl_rows = "".join(
        f"<tr><td>{r['model']}</td><td>{r['hidden_size']}</td><td>{r['beta']:.1f}</td>"
        f"<td>{r['accuracy']*100:.2f}%</td><td>{r['macro_f1']*100:.2f}%</td>"
        f"<td>{r['avg_spikes_per_sample']:.1f}</td><td>{r['latency_ms_per_window']:.4f}</td></tr>"
        for r in ablations
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Team 6 — EMG SNN Project Presentation</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #ffffff; border-bottom: 1px solid #cbd5e1; padding: 18px 32px; display: flex; justify-content: space-between; align-items: center; }}
  header h1 {{ margin: 0; font-size: 20px; }}
  header span {{ color: #475569; font-size: 13px; }}
  nav {{ display: flex; gap: 8px; padding: 12px 32px; background: #f1f5f9; border-bottom: 1px solid #cbd5e1; flex-wrap: wrap; }}
  nav button {{ border: 1px solid #cbd5e1; background: #fff; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  nav button:hover {{ border-color: #94a3b8; }}
  nav button.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  main {{ max-width: 1180px; margin: 24px auto; padding: 0 24px 48px; }}
  .panel {{ display: none; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 24px; }}
  .panel.active {{ display: block; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 16px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13.5px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 9px 10px; text-align: left; }}
  th {{ border-top: 2px solid #0f172a; border-bottom: 2px solid #0f172a; font-weight: 700; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }}
  .card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; background: #f8fafc; }}
  .btn {{ background: #0f172a; color: #fff; border: none; padding: 9px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  canvas {{ border: 1px solid #cbd5e1; border-radius: 4px; background: #fff; width: 100%; max-width: 720px; height: 220px; }}
  .badge-ok {{ color: #15803d; font-weight: 700; }}
  .badge-err {{ color: #b91c1c; font-weight: 700; }}
  .source {{ color: #64748b; font-size: 12px; margin: 4px 0 0; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>EMG Gesture Classification Using Spiking Neural Networks</h1>
    <span>Team 6 — Brain-Inspired Computing Final Project (Ninapro DB2 Exercise B)</span>
  </div>
  <span>7/1/2 Subject-Wise Split (17 Gestures)</span>
</header>
<nav>
  <button class="active" onclick="showTab('overview', this)">1. Proposal &amp; Main Comparison</button>
  <button onclick="showTab('errors', this)">2. Confusion &amp; Per-Gesture F1</button>
  <button onclick="showTab('ablations', this)">3. Ablation Study</button>
  <button onclick="showTab('snn_ann', this)">4. SNN vs. ANN</button>
  <button onclick="showTab('envelope', this)">5. Log-Envelope Follow-Up</button>
  <button onclick="showTab('calibration', this)">6. Personalization</button>
  <button onclick="showTab('live', this)">7. Live Spike Demo</button>
</nav>
<main>
  <section id="overview" class="panel active">
    <h2>Feed-Forward LIF vs. Recurrent LIF (Held-Out Subjects 9 &amp; 10)</h2>
    <p>Baseline: Donati et al. (2019) UP/DOWN delta modulation (24 spike channels) with train-only normalization on Subjects 1–7 and threshold selection on Subject 8.</p>
    <table>
      <tr><th>Architecture</th><th>Val Acc (S8)</th><th>Test Acc (S9–S10)</th><th>Macro F1</th><th>Avg Spikes/Win</th><th>Latency (ms/win)</th></tr>
      <tr><td>FeedForwardSNN (H=128, beta=0.9)</td><td>{ff.get('best_val_accuracy',0)*100:.2f}%</td><td><b>{ff.get('accuracy',0)*100:.2f}%</b></td><td><b>{ff.get('macro_f1',0)*100:.2f}%</b></td><td>{ff.get('avg_spikes_per_sample',0):.1f}</td><td>{ff.get('latency_ms_per_window',0):.4f}</td></tr>
      <tr><td>RecurrentSNN (H=128, beta=0.9)</td><td>{rl.get('best_val_accuracy',0)*100:.2f}%</td><td>{rl.get('accuracy',0)*100:.2f}%</td><td>{rl.get('macro_f1',0)*100:.2f}%</td><td>{rl.get('avg_spikes_per_sample',0):.1f}</td><td>{rl.get('latency_ms_per_window',0):.4f}</td></tr>
    </table>
    {_source_note(sources, "comparison")}
    <img src="/assets/proposal_ff_vs_rlif_comparison.png" alt="Feed-Forward vs Recurrent Comparison">
  </section>

  <section id="errors" class="panel">
    <h2>Per-Gesture F1 and 17-Class Confusion Matrices</h2>
    <img src="/assets/proposal_per_class_f1.png" alt="Per-Class F1 Comparison">
    <div class="grid2">
      <img src="/assets/proposal_feedforward_cm.png" alt="FeedForward CM">
      <img src="/assets/proposal_recurrent_cm.png" alt="Recurrent CM">
    </div>
  </section>

  <section id="ablations" class="panel">
    <h2>Controlled Ablation Over Hidden Size and Membrane Decay</h2>
    <img src="/assets/proposal_ablation_summary.png" alt="Ablation Summary">
    <table>
      <tr><th>Model</th><th>H</th><th>Beta</th><th>Test Acc</th><th>Macro F1</th><th>Avg Spikes/Win</th><th>Latency (ms/win)</th></tr>
      {abl_rows}
    </table>
    {_source_note(sources, "ablations")}
  </section>

  <section id="snn_ann" class="panel">
    <h2>Cross-Subject SNN vs. ANN Benchmark (Subjects 9 &amp; 10)</h2>
    <table>
      <tr><th>Model</th><th>Params</th><th>Val Acc (S8)</th><th>Test Acc (S9–S10)</th><th>Macro F1</th><th>Latency (ms/win)</th></tr>
      {sa_rows}
    </table>
    {_source_note(sources, "snn_ann")}
    <img src="/assets/snn_vs_ann_comparison.png" alt="SNN vs ANN Benchmark">
  </section>

  <section id="envelope" class="panel">
    <h2>Log-Envelope Follow-Up and Channel-Gain Jitter (Subjects 9 &amp; 10)</h2>
    <p>Each 100 ms window is pooled into five 20 ms intervals of absolute and channel-relative log amplitude. Checkpoints are selected by Subject 8 macro F1; gain jitter{jitter_note} is applied to training batches only.</p>
    <table>
      <tr><th>Model</th><th>Selected Epoch</th><th>Val Macro F1 (S8)</th><th>Test Acc (S9–S10)</th><th>Test Macro F1</th><th>Per-Subject Acc</th></tr>
      {env_rows}
    </table>
    {_source_note(sources, "envelope")}
    {_source_note(sources, "gain_jitter")}
  </section>

  <section id="calibration" class="panel">
    <h2>One-Repetition Personalization</h2>
    <p>Envelope checkpoints (no gain jitter) fine-tuned per participant on the first repetition of every gesture, then scored on later repetitions. Subject 8 chose the number of fine-tuning epochs. These are within-session results with labeled data from the intended user.</p>
    <table>
      <tr><th>Model</th><th>Subject</th><th>Epochs</th><th>Scored Windows</th><th>Accuracy Before &rarr; After</th><th>Macro F1 Before &rarr; After</th></tr>
      {cal_rows}
    </table>
    {_source_note(sources, "calibration")}
  </section>

  <section id="live" class="panel">
    <h2>Live Test Window Spike Raster &amp; Model Inference</h2>
    <p>Runs real PyTorch inference on held-out test windows (Subjects 9 &amp; 10) using the trained checkpoints.</p>
    <div style="display:flex; gap:10px; align-items:center; margin-bottom:14px;">
      <label>Window Index: <input id="winIdx" type="number" value="0" min="0" style="width:90px; padding:6px;"></label>
      <button class="btn" onclick="runPredict()">Run Inference</button>
      <button class="btn" onclick="runRandom()">Random Window</button>
    </div>
    <div id="liveMeta" style="font-size:13px; color:#475569; margin-bottom:10px;"></div>
    <canvas id="rasterCanvas" width="720" height="220"></canvas>
    <div class="grid2" id="predCards"></div>
  </section>
</main>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'live' && !window._liveLoaded) {{ window._liveLoaded = true; runPredict(); }}
}}
function runRandom() {{
  const maxW = window._totalWin || 1000;
  document.getElementById('winIdx').value = Math.floor(Math.random() * maxW);
  runPredict();
}}
async function runPredict() {{
  const idx = document.getElementById('winIdx').value || 0;
  const res = await fetch('/api/predict?index=' + idx);
  const d = await res.json();
  window._totalWin = d.total_test_windows;
  document.getElementById('liveMeta').innerHTML =
    `Window <b>#${{d.index}}</b> / ${{d.total_test_windows}} | True Gesture: <b>${{d.true_label}}</b> | Input Delta Spikes: <b>${{d.input_spike_count}}</b> | Device: <b>${{d.device}}</b>`;
  drawRaster(d.raster);
  const renderCard = (title, m) => `
    <div class="card">
      <h3>${{title}}</h3>
      <p>Predicted: <b>${{m.pred_label}}</b> <span class="${{m.correct ? 'badge-ok' : 'badge-err'}}">${{m.correct ? '[MATCH]' : '[MISS]'}}</span></p>
      <p>Spikes: <b>${{m.hidden_spikes}}</b> hidden, <b>${{m.output_spikes}}</b> output | Latency: <b>${{m.latency_ms}} ms</b></p>
      <p>Top-3 Output Spike Counts: ${{m.top3.map(t => t.label + ' (' + t.spikes + ')').join(', ')}}</p>
    </div>`;
  document.getElementById('predCards').innerHTML = renderCard('FeedForwardSNN', d.feedforward) + renderCard('RecurrentSNN', d.recurrent);
}}
function drawRaster(raster) {{
  const c = document.getElementById('rasterCanvas');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const T = raster.length, C = raster[0].length;
  const dx = c.width / T, dy = c.height / C;
  for (let t = 0; t < T; t++) {{
    for (let ch = 0; ch < C; ch++) {{
      if (raster[t][ch] > 0) {{
        ctx.fillStyle = ch < 12 ? '#2563eb' : '#dc2626';
        ctx.fillRect(t * dx, ch * dy, Math.max(2, dx - 1), Math.max(2, dy - 1));
      }}
    }}
  }}
}}
</script>
</body>
</html>"""


def create_handler(demo_ctx: DemoContext, html_page: str):
    class DashboardHandler(SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = html_page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/predict":
                qs = parse_qs(parsed.query)
                idx = int(qs.get("index", ["0"])[0])
                payload = json.dumps(demo_ctx.predict_sample(idx)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path.startswith("/assets/"):
                fname = Path(parsed.path).name
                asset = ROOT_DIR / "docs" / "assets" / fname
                if asset.exists():
                    data = asset.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Team 6 interactive presentation and live inference dashboard.")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port.")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic EMG test data.")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser.")
    parser.add_argument("--check", action="store_true", help="Run a single non-interactive prediction check and exit.")
    args = parser.parse_args()

    demo_ctx = DemoContext(use_synthetic=args.synthetic, device_pref=args.device)
    if args.check:
        sample = demo_ctx.predict_sample(0)
        print(
            f"[CHECK OK] True={sample['true_label']} | FF={sample['feedforward']['pred_label']} "
            f"| RLIF={sample['recurrent']['pred_label']} | Device={sample['device']}"
        )
        return

    records, sources = load_dashboard_records()
    for name, source in sources.items():
        print(f"  {name}: {source}")
    html_page = _build_html(
        records["comparison"],
        records["ablations"],
        records["snn_ann"],
        sources,
        envelope=records["envelope"],
        gain_jitter=records["gain_jitter"],
        calibration=records["calibration"],
    )

    handler = create_handler(demo_ctx, html_page)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Serving Team 6 Presentation Dashboard at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
