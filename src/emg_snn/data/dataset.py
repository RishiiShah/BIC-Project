"""Ninapro DB2 CSV dataset loader, class balancing, and PyTorch DataLoader builders."""

from __future__ import annotations

import glob
import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from emg_snn.data.preprocessing import (
    augment_emg,
    create_sliding_windows,
    generate_synthetic_emg_dataframe,
    preprocess_emg_signals,
)


def _extract_emg_and_labels(
    df: pd.DataFrame,
    num_inputs: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract EMG channel columns and stimulus/restimulus labels from a DataFrame."""
    emg_cols = [c for c in df.columns if "EMG" in c or "channel" in c.lower()]
    if not emg_cols:
        return None, None
    emg_cols = emg_cols[:num_inputs]

    if "stimulus" in df.columns:
        y_raw = df["stimulus"].values.astype(np.int64)
    elif "restimulus" in df.columns:
        y_raw = df["restimulus"].values.astype(np.int64)
    else:
        return None, None

    x_raw = df[emg_cols].values.astype(np.float32)
    return x_raw, y_raw


def balance_classes(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Undersample all classes to the minority class count and shuffle."""
    if rng is None:
        rng = np.random.default_rng()

    unique_classes, counts = np.unique(y_arr, return_counts=True)
    min_count = int(counts.min())
    balanced_indices: List[int] = []

    for cls in unique_classes:
        cls_indices = np.where(y_arr == cls)[0]
        rng.shuffle(cls_indices)
        balanced_indices.extend(cls_indices[:min_count].tolist())

    rng.shuffle(balanced_indices)
    return x_arr[balanced_indices], y_arr[balanced_indices]


def _process_dataframe(
    df: pd.DataFrame,
    num_inputs: int,
    window_size: int,
    stride: int,
    moving_avg_window: int,
    standardize: bool,
    subsample_ratio: float,
    target_classes: Optional[List[int]],
    num_classes: int,
    rng: np.random.Generator,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    x_raw, y_raw = _extract_emg_and_labels(df, num_inputs=num_inputs)
    if x_raw is None or y_raw is None:
        return None, None

    x_proc = preprocess_emg_signals(
        x_raw,
        moving_avg_window=moving_avg_window,
        standardize=standardize,
    )
    windows, win_labels = create_sliding_windows(
        x_proc,
        y_raw,
        window_size=window_size,
        stride=stride,
        subsample_ratio=subsample_ratio,
        rng=rng,
    )
    if len(windows) == 0:
        return None, None

    if target_classes is not None:
        class_map: Dict[int, int] = {orig: i for i, orig in enumerate(target_classes)}
        mask = np.isin(win_labels, target_classes)
        windows = windows[mask]
        win_labels = np.asarray(
            [class_map[int(lbl)] for lbl in win_labels[mask]], dtype=np.int64
        )
    else:
        mask = (win_labels >= 0) & (win_labels < num_classes)
        windows = windows[mask]
        win_labels = win_labels[mask]

    if len(windows) == 0:
        return None, None
    return windows, win_labels


def load_emg_dataset(
    glob_path: str,
    window_size: int = 50,
    stride: int = 40,
    moving_avg_window: int = 50,
    standardize: bool = False,
    num_inputs: int = 12,
    max_files: Optional[int] = None,
    subsample_ratio: float = 1.0,
    target_classes: Optional[List[int]] = None,
    num_classes: int = 18,
    augment: bool = False,
    balance: bool = True,
    seed: int = 42,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load, preprocess, window, balance, and optionally augment Ninapro DB2 CSV files."""
    files = sorted(glob.glob(glob_path))
    if not files:
        return None, None
    if max_files is not None:
        files = files[:max_files]

    rng = np.random.default_rng(seed)
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    print(f"Loading {len(files)} subject file(s): {[os.path.basename(f) for f in files]}")
    for filepath in files:
        try:
            df = pd.read_csv(filepath).fillna(0)
            if df.empty:
                continue
            win_x, win_y = _process_dataframe(
                df,
                num_inputs=num_inputs,
                window_size=window_size,
                stride=stride,
                moving_avg_window=moving_avg_window,
                standardize=standardize,
                subsample_ratio=subsample_ratio,
                target_classes=target_classes,
                num_classes=num_classes,
                rng=rng,
            )
            if win_x is not None and win_y is not None:
                all_x.append(win_x)
                all_y.append(win_y)
        except Exception as exc:
            print(f"Warning: failed to load {filepath}: {exc}")

    if not all_x:
        return None, None

    x_arr = np.concatenate(all_x, axis=0)
    y_arr = np.concatenate(all_y, axis=0)

    if balance:
        x_arr, y_arr = balance_classes(x_arr, y_arr, rng=rng)

    if augment:
        x_aug = np.asarray([augment_emg(sample, rng=rng) for sample in x_arr], dtype=np.float32)
        x_arr = np.concatenate([x_arr, x_aug], axis=0)
        y_arr = np.concatenate([y_arr, y_arr.copy()], axis=0)

    return x_arr, y_arr


def load_or_generate_dataset(
    glob_path: str,
    use_synthetic: bool = False,
    synthetic_samples: int = 6000,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load Ninapro DB2 CSVs from disk, or generate synthetic EMG data when requested."""
    if not use_synthetic:
        x_arr, y_arr = load_emg_dataset(glob_path=glob_path, **kwargs)
        if x_arr is not None and y_arr is not None:
            return x_arr, y_arr
        raise FileNotFoundError(
            f"No Ninapro DB2 CSV files matched '{glob_path}'. "
            "See docs/Dataset_and_External_Assets.pdf for download instructions, "
            "or run scripts/download_ninapro_db2.py."
        )

    target_classes: Optional[List[int]] = kwargs.get("target_classes")
    num_classes: int = kwargs.get("num_classes", 18)
    num_inputs: int = kwargs.get("num_inputs", 12)
    seed: int = kwargs.get("seed", 42)
    classes: Tuple[int, ...] = (
        tuple(target_classes)
        if target_classes is not None
        else tuple(range(num_classes))
    )
    df = generate_synthetic_emg_dataframe(
        num_samples=synthetic_samples,
        num_channels=num_inputs,
        classes=classes,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    x_arr, y_arr = _process_dataframe(
        df,
        num_inputs=num_inputs,
        window_size=kwargs.get("window_size", 50),
        stride=kwargs.get("stride", 40),
        moving_avg_window=kwargs.get("moving_avg_window", 50),
        standardize=kwargs.get("standardize", False),
        subsample_ratio=1.0,
        target_classes=target_classes,
        num_classes=num_classes,
        rng=rng,
    )
    if x_arr is None or y_arr is None:
        raise RuntimeError("Failed to generate synthetic EMG windows.")
    if kwargs.get("balance", True):
        x_arr, y_arr = balance_classes(x_arr, y_arr, rng=rng)
    return x_arr, y_arr


def create_dataloaders(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    batch_size: int = 64,
    test_size: float = 0.2,
    seed: int = 42,
    pin_memory: bool = False,
):
    """Split windowed EMG arrays into stratified train and test PyTorch DataLoaders."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    x_train, x_test, y_train, y_test = train_test_split(
        x_arr,
        y_arr,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=y_arr,
    )
    train_ds = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.as_tensor(x_test, dtype=torch.float32),
        torch.as_tensor(y_test, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)
    return train_loader, test_loader
