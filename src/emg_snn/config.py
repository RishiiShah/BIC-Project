"""Configuration dataclasses, Ninapro DB2 gesture definitions, and runtime helpers."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ninapro DB2 Exercise 1 class labels (0 = Rest, 1..17 = 17 hand/wrist gestures).
NINAPRO_DB2_E1_CLASSES: Dict[int, str] = {
    0: "Rest",
    1: "Thumb Up",
    2: "Extension of Index and Middle, Flexion of Others",
    3: "Flexion of Ring and Little Finger, Extension of Others",
    4: "Thumb Opposing Base of Little Finger",
    5: "Abduction of All Fingers",
    6: "Fingers Fixed Together in Fist",
    7: "Pointing Index",
    8: "Adduction of Extended Fingers",
    9: "Wrist Supination (Axis: Middle Finger)",
    10: "Wrist Pronation (Axis: Middle Finger)",
    11: "Wrist Supination (Axis: Little Finger)",
    12: "Wrist Pronation (Axis: Little Finger)",
    13: "Wrist Flexion",
    14: "Wrist Extension",
    15: "Wrist Radial Deviation",
    16: "Wrist Ulnar Deviation",
    17: "Wrist Extension with Closed Hand",
}

# Default 5-gesture subset used in pure SNN benchmarks.
DEFAULT_TARGET_CLASSES: List[int] = [1, 5, 6, 11, 13]

# Ninapro DB2 Exercise B (17 basic finger and wrist movements, excluding Rest 0).
EXERCISE_B_CLASSES: List[int] = list(range(1, 18))

# Subject-wise 7 / 1 / 2 split for controlled cross-subject evaluation.
DEFAULT_TRAIN_SUBJECTS: List[int] = [1, 2, 3, 4, 5, 6, 7]
DEFAULT_VAL_SUBJECTS: List[int] = [8]
DEFAULT_TEST_SUBJECTS: List[int] = [9, 10]


@dataclass
class ExperimentConfig:
    """Unified configuration for EMG SNN and ANN-to-SNN experiments."""

    experiment_name: str = "direct_snn_5class"
    data_glob: str = "data/first_10_subs/*.csv"
    data_dir: str = "data/first_10_subs"
    target_classes: Optional[List[int]] = field(
        default_factory=lambda: list(DEFAULT_TARGET_CLASSES)
    )
    num_classes: int = 5
    num_inputs: int = 12
    window_size: int = 50
    stride: int = 40
    moving_avg_window: int = 50
    downsample_factor: int = 1
    standardize: bool = False
    max_files: Optional[int] = 5
    subsample_ratio: float = 0.5
    augment: bool = False
    batch_size: int = 64
    epochs: int = 20
    epochs_ann: int = 60
    epochs_snn: int = 40
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    hidden_size: int = 128
    hidden_sizes: List[int] = field(default_factory=lambda: [512, 256, 128])
    snn_timesteps: int = 30
    v_decay: float = 0.8
    threshold: float = 0.25
    delta_threshold: Optional[float] = 0.05
    delta_candidates: List[float] = field(
        default_factory=lambda: [0.02, 0.04, 0.06, 0.10]
    )
    grad_slope: float = 25.0
    grad_clip: float = 1.0
    test_size: float = 0.2
    train_subjects: List[int] = field(default_factory=lambda: list(DEFAULT_TRAIN_SUBJECTS))
    val_subjects: List[int] = field(default_factory=lambda: list(DEFAULT_VAL_SUBJECTS))
    test_subjects: List[int] = field(default_factory=lambda: list(DEFAULT_TEST_SUBJECTS))
    seed: int = 42
    output_dir: str = "outputs/direct_snn_5class"

    def __post_init__(self) -> None:
        if self.target_classes is not None:
            self.num_classes = len(self.target_classes)

    def resolved_class_names(self) -> List[str]:
        """Return ordered human-readable class names for the active label set."""
        if self.target_classes is not None:
            return [
                NINAPRO_DB2_E1_CLASSES.get(c, f"Class {c}")
                for c in self.target_classes
            ]
        return [
            NINAPRO_DB2_E1_CLASSES.get(c, f"Class {c}")
            for c in range(self.num_classes)
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a JSON file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw: Dict[str, Any] = json.load(handle)

    valid_fields = set(ExperimentConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return ExperimentConfig(**filtered)


def get_device(
    device_preference: str = "auto",
    prefer_cuda: bool = True,
):
    """Select accelerator dynamically: CUDA (T4/A100/etc.) -> Apple Metal (MPS) -> CPU.

    Args:
        device_preference: One of ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
        prefer_cuda: Legacy boolean preserved for backwards compatibility when
            ``device_preference == "auto"``; if ``False``, forces CPU.
    """
    import torch

    pref = device_preference.lower().strip()
    if not prefer_cuda and pref == "auto":
        pref = "cpu"

    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested '--device cuda', but CUDA is not available.")
        return torch.device("cuda")

    if pref == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("Requested '--device mps', but Apple Metal (MPS) is not available.")
        return torch.device("mps")

    if pref == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device preference: {device_preference!r}")


def describe_device(device) -> str:
    """Return a human-readable hardware description for a PyTorch device."""
    import torch

    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        return f"cuda:{idx} ({props.name}, {vram_gb:.1f} GB VRAM)"
    if device.type == "mps":
        return "mps (Apple Metal GPU)"
    return "cpu"


def synchronize_device(device) -> None:
    """Synchronize asynchronous GPU kernels (CUDA or Apple Metal MPS) before timing."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
