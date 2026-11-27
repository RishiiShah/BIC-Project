#!/usr/bin/env python3
"""Download Ninapro DB2 subject archives and export Exercise 1 (.mat) to CSV."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_URL = "https://ninapro.hevs.ch/files/DB2_Preproc"


def convert_mat_to_csv(mat_path: Path, csv_path: Path) -> int:
    """Convert a Ninapro DB2 Exercise 1 .mat file to combined CSV format."""
    mat = loadmat(str(mat_path))
    emg = np.asarray(mat["emg"], dtype=np.float32)
    df_data = {f"EMG_{i + 1}": emg[:, i] for i in range(emg.shape[1])}

    if "stimulus" in mat:
        df_data["stimulus"] = np.asarray(mat["stimulus"], dtype=np.int64).ravel()
    if "restimulus" in mat:
        df_data["restimulus"] = np.asarray(mat["restimulus"], dtype=np.int64).ravel()
    if "repetition" in mat:
        df_data["repetition"] = np.asarray(mat["repetition"], dtype=np.int64).ravel()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(df_data).to_csv(csv_path, index=False)
    return len(emg)


def download_and_convert_subject(
    subject_id: int,
    output_dir: Path,
    exercise: int = 1,
    keep_zip: bool = False,
) -> Path:
    """Download DB2_s{id}.zip, extract Exercise {exercise}, and export CSV."""
    csv_out = output_dir / f"S{subject_id}_E{exercise}_A1_combined.csv"
    if csv_out.exists():
        print(f"[SKIP] Subject {subject_id}: {csv_out} already exists.")
        return csv_out

    url = f"{BASE_URL}/DB2_s{subject_id}.zip"
    target_member = f"DB2_s{subject_id}/S{subject_id}_E{exercise}_A1.mat"

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        zip_path = (output_dir if keep_zip else tmp_dir) / f"DB2_s{subject_id}.zip"

        print(f"[DOWNLOAD] {url} -> {zip_path}")
        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            matched = [m for m in members if m.endswith(f"S{subject_id}_E{exercise}_A1.mat")]
            if not matched:
                raise FileNotFoundError(
                    f"Could not find {target_member} inside {zip_path.name}: {members}"
                )
            extracted_mat = tmp_dir / Path(matched[0]).name
            with zf.open(matched[0]) as src, extracted_mat.open("wb") as dst:
                shutil.copyfileobj(src, dst)

        num_rows = convert_mat_to_csv(extracted_mat, csv_out)
        print(f"[OK] Wrote {csv_out} ({num_rows:,} rows)")

    return csv_out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download Ninapro DB2 subject archives and convert Exercise 1 to CSV."
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(range(1, 11)),
        help="Subject IDs (1..40) to download. Defaults to 1..10.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT_DIR / "data" / "first_10_subs"),
        help="Directory to store converted S*_E1_A1_combined.csv files.",
    )
    parser.add_argument(
        "--exercise",
        type=int,
        default=1,
        help="Ninapro DB2 exercise number (1, 2, or 3). Default: 1.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Retain downloaded DB2_s*.zip archives in output-dir.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in args.subjects:
        download_and_convert_subject(
            subject_id=sid,
            output_dir=out_dir,
            exercise=args.exercise,
            keep_zip=args.keep_zip,
        )


if __name__ == "__main__":
    main()
