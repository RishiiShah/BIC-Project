#!/usr/bin/env python3
"""Compare a fresh FF vs. RLIF comparison run against the frozen run records.

Reads the ``comparison_metrics.json`` written by ``run_proposal_comparison.py`` and
checks its split, window counts, accuracies, macro F1 and spike counts against
``docs/experiment_runs/original-comparison.json`` (or ``reference-rerun.json``).
Latency is printed but never compared, because it depends on the machine.

Exit codes: 0 when every checked field matches within tolerance, 1 when any
field differs, 2 when a file is missing or unreadable.

Example:
    python scripts/compare_reproduction.py outputs/proposal_comparison/comparison_metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

ROOT_DIR = Path(__file__).resolve().parents[1]
REFERENCES = {
    "original": ROOT_DIR / "docs" / "experiment_runs" / "original-comparison.json",
    "rerun": ROOT_DIR / "docs" / "experiment_runs" / "reference-rerun.json",
}
MODELS = ("feedforward", "recurrent")
# Must match exactly: they define the split and the data the scores come from.
EXACT_CONFIG_KEYS = (
    "train_subjects", "val_subjects", "test_subjects", "num_classes", "window_size",
    "stride", "downsample_factor", "delta_threshold", "hidden_size", "v_decay",
    "threshold", "epochs", "train_windows", "val_windows", "test_windows",
)
SCORE_KEYS = ("accuracy", "macro_f1", "best_val_accuracy")
SPIKE_KEYS = ("avg_spikes_per_sample", "avg_hidden_spikes_per_sample", "avg_output_spikes_per_sample")


class Check(NamedTuple):
    field: str
    reference: Any
    fresh: Any
    ok: bool


def _close(a: Any, b: Any, abs_tol: float = 0.0, rel_tol: float = 0.0) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), abs_tol=abs_tol, rel_tol=rel_tol)
    return a == b


def compare_records(
    fresh: Dict[str, Any],
    reference: Dict[str, Any],
    score_tol: float = 0.005,
    spike_rel_tol: float = 0.01,
) -> List[Check]:
    """Return one Check per compared field.

    ``score_tol`` is an absolute tolerance on accuracy and F1 fractions
    (0.005 = half a percentage point); ``spike_rel_tol`` is relative.
    """
    checks: List[Check] = []
    fresh_cfg, ref_cfg = fresh.get("config", {}), reference.get("config", {})
    for key in EXACT_CONFIG_KEYS:
        if key in ref_cfg:
            got = fresh_cfg.get(key)
            checks.append(Check(f"config.{key}", ref_cfg[key], got, _close(ref_cfg[key], got)))
    for model in MODELS:
        ref_row, fresh_row = reference.get(model, {}), fresh.get(model, {})
        for key in SCORE_KEYS + SPIKE_KEYS + ("num_samples",):
            if key not in ref_row:
                continue
            got = fresh_row.get(key)
            if key in SCORE_KEYS:
                ok = _close(ref_row[key], got, abs_tol=score_tol)
            elif key in SPIKE_KEYS:
                ok = _close(ref_row[key], got, rel_tol=spike_rel_tol)
            else:
                ok = _close(ref_row[key], got)
            checks.append(Check(f"{model}.{key}", ref_row[key], got, ok))
    return checks


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return "missing" if value is None else str(value)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diff a fresh comparison_metrics.json against the frozen run record.",
        epilog="Example: python scripts/compare_reproduction.py outputs/proposal_comparison/comparison_metrics.json",
    )
    parser.add_argument(
        "fresh", nargs="?", type=Path,
        default=ROOT_DIR / "outputs" / "proposal_comparison" / "comparison_metrics.json",
        help="Metrics file from run_proposal_comparison.py (default: outputs/proposal_comparison/comparison_metrics.json).",
    )
    parser.add_argument(
        "--reference", default="original",
        help="'original' (default), 'rerun', or a path to another comparison record.",
    )
    parser.add_argument("--score-tol", type=float, default=0.005, help="Absolute tolerance on accuracy and F1 fractions.")
    parser.add_argument("--spike-rel-tol", type=float, default=0.01, help="Relative tolerance on spike counts.")
    args = parser.parse_args(argv)

    ref_path = REFERENCES.get(args.reference, Path(args.reference))
    try:
        fresh = json.loads(args.fresh.read_text(encoding="utf-8"))
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    checks = compare_records(fresh, reference, args.score_tol, args.spike_rel_tol)
    print(f"Fresh:     {args.fresh}")
    print(f"Reference: {ref_path}")
    width = max(len(c.field) for c in checks)
    for check in checks:
        status = "OK  " if check.ok else "DIFF"
        print(f"  [{status}] {check.field:<{width}}  ref={_fmt(check.reference):>12}  fresh={_fmt(check.fresh):>12}")
    for model in MODELS:
        ref_ms = reference.get(model, {}).get("latency_ms_per_window")
        new_ms = fresh.get(model, {}).get("latency_ms_per_window")
        if ref_ms is not None:
            print(f"  [INFO] {model}.latency_ms_per_window ref={_fmt(ref_ms)} fresh={_fmt(new_ms)} (not compared)")

    failed = [c for c in checks if not c.ok]
    if failed:
        print(f"FAIL: {len(failed)} of {len(checks)} fields differ.")
        return 1
    print(f"PASS: all {len(checks)} fields match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
