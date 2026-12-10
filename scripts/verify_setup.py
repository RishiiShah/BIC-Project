#!/usr/bin/env python3
"""Verify Python environment, package imports, frozen run records, and Ninapro DB2 dataset availability."""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Committed evidence behind the README tables; the dashboard falls back to these.
FROZEN_RUN_RECORDS = (
    "original-comparison.json",
    "original-ablation.json",
    "original-benchmark.json",
    "reference-rerun.json",
    "reference-serial-timing.json",
    "envelope.json",
    "gain-jitter.json",
    "calibration.json",
)


def check_frozen_records(root: Path = ROOT_DIR) -> list[str]:
    """Print the status of each frozen run record and return the names that are missing or unreadable."""
    runs_dir = root / "docs" / "experiment_runs"
    bad = []
    for name in FROZEN_RUN_RECORDS:
        try:
            json.loads((runs_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"  [MISSING] docs/experiment_runs/{name}")
            bad.append(name)
    if not bad:
        print(f"  [OK] All {len(FROZEN_RUN_RECORDS)} frozen run records in docs/experiment_runs/ load")
    return bad


def check_outputs(root: Path = ROOT_DIR) -> bool:
    """Return True if outputs/ holds any JSON results; otherwise explain the dashboard fallback."""
    outputs = root / "outputs"
    if outputs.is_dir() and any(outputs.rglob("*.json")):
        print("  [OK] Local results found in outputs/")
        return True
    print("  [INFO] outputs/ has no results yet; the dashboard will show the frozen records")
    print("         from docs/experiment_runs/ until you run the experiments.")
    return False


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    required = ["numpy", "pandas", "matplotlib", "sklearn", "scipy", "seaborn", "torch", "snntorch"]
    missing = []
    for pkg in required:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg} ({ver})")
        except ImportError:
            print(f"  [MISSING] {pkg}")
            missing.append(pkg)

    data_files = sorted(glob.glob(str(ROOT_DIR / "data" / "first_10_subs" / "*.csv")))
    if data_files:
        print(f"  [OK] Found {len(data_files)} Ninapro DB2 CSV file(s) in data/first_10_subs/")
    else:
        print("  [INFO] No CSV files found in data/first_10_subs/.")
        print("         See docs/Dataset_and_External_Assets.pdf to download Ninapro DB2,")
        print("         or pass --synthetic to run without local data.")

    missing_records = check_frozen_records()
    check_outputs()

    if missing:
        print("\nInstall missing dependencies with: pip install -r requirements.txt")
        return 1
    if missing_records:
        print("\nRestore the frozen run records with: git checkout -- docs/experiment_runs/")
        return 1

    import torch
    from emg_snn.config import describe_device, get_device

    mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    print(f"  [ACCEL] CUDA available: {torch.cuda.is_available()} | Apple MPS available: {mps_avail}")
    selected = get_device("auto")
    print(f"  [ACCEL] Auto-selected device: {describe_device(selected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
