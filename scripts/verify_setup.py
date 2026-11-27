#!/usr/bin/env python3
"""Verify Python environment, package imports, and Ninapro DB2 dataset availability."""

from __future__ import annotations

import glob
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    required = ["numpy", "pandas", "matplotlib", "sklearn", "seaborn", "torch", "snntorch"]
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

    if missing:
        print("\nInstall missing dependencies with: pip install -r requirements.txt")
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
