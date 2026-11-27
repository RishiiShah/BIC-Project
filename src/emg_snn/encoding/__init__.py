"""Spike encoding strategies for sEMG signals."""

from emg_snn.encoding.encoders import (
    delta_encode,
    encode_emg_numpy,
    multi_threshold_encode,
    normalize_to_unit_interval,
    rate_encode,
    rate_temporal_encode,
)

__all__ = [
    "delta_encode",
    "encode_emg_numpy",
    "multi_threshold_encode",
    "normalize_to_unit_interval",
    "rate_encode",
    "rate_temporal_encode",
]
