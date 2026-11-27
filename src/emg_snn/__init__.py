"""Modular Spiking Neural Network framework for EMG gesture classification."""

from emg_snn.config import (
    DEFAULT_TARGET_CLASSES,
    DEFAULT_TEST_SUBJECTS,
    DEFAULT_TRAIN_SUBJECTS,
    DEFAULT_VAL_SUBJECTS,
    EXERCISE_B_CLASSES,
    NINAPRO_DB2_E1_CLASSES,
    ExperimentConfig,
    describe_device,
    get_device,
    load_config,
    set_seed,
    synchronize_device,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_TARGET_CLASSES",
    "DEFAULT_TEST_SUBJECTS",
    "DEFAULT_TRAIN_SUBJECTS",
    "DEFAULT_VAL_SUBJECTS",
    "EXERCISE_B_CLASSES",
    "NINAPRO_DB2_E1_CLASSES",
    "ExperimentConfig",
    "describe_device",
    "get_device",
    "load_config",
    "set_seed",
    "synchronize_device",
]
