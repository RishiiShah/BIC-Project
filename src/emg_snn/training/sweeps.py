"""Hyperparameter sensitivity sweep utilities for LIF threshold and membrane decay."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import torch

from emg_snn.models.pure_snn import DirectPureSNN
from emg_snn.training.trainer import train_model


def run_hyperparameter_sweep(
    param_name: str,
    values: Sequence[float],
    build_model_fn: Callable[[float], torch.nn.Module],
    train_loader,
    test_loader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 2e-3,
) -> Tuple[List[float], List[float]]:
    """Train and evaluate a model across each candidate value of a hyperparameter."""
    val_list = list(values)
    accuracies: List[float] = []

    for val in val_list:
        print(f"   -> Sweep {param_name}={val}...")
        model = build_model_fn(val).to(device)
        history = train_model(
            model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            mode="direct_snn",
            verbose=False,
        )
        final_acc = history.test_acc_history[-1]
        accuracies.append(final_acc)
        print(f"      {param_name}={val}: Final Test Acc = {final_acc * 100:.2f}%")

    return val_list, accuracies


def run_threshold_sweep(
    train_loader,
    test_loader,
    device: torch.device,
    num_inputs: int = 12,
    hidden_size: int = 128,
    num_outputs: int = 5,
    v_decay: float = 0.9,
    thresholds: Iterable[float] = (0.25, 0.50, 1.00, 1.25, 1.50, 1.75, 2.00),
    epochs: int = 20,
    lr: float = 2e-3,
) -> Dict[str, List[float]]:
    """Analyze the effect of LIF firing threshold ``V_th`` on test accuracy."""
    vals, accs = run_hyperparameter_sweep(
        param_name="V_th",
        values=list(thresholds),
        build_model_fn=lambda th: DirectPureSNN(
            num_inputs=num_inputs,
            hidden_size=hidden_size,
            num_outputs=num_outputs,
            v_decay=v_decay,
            threshold=th,
        ),
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=epochs,
        lr=lr,
    )
    return {"values": vals, "accuracies": accs}


def run_vdecay_sweep(
    train_loader,
    test_loader,
    device: torch.device,
    num_inputs: int = 12,
    hidden_size: int = 128,
    num_outputs: int = 5,
    threshold: float = 1.0,
    v_decay_vals: Iterable[float] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    epochs: int = 20,
    lr: float = 2e-3,
) -> Dict[str, List[float]]:
    """Analyze the effect of LIF membrane potential decay ``beta`` on test accuracy."""
    vals, accs = run_hyperparameter_sweep(
        param_name="beta",
        values=list(v_decay_vals),
        build_model_fn=lambda beta: DirectPureSNN(
            num_inputs=num_inputs,
            hidden_size=hidden_size,
            num_outputs=num_outputs,
            v_decay=beta,
            threshold=threshold,
        ),
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=epochs,
        lr=lr,
    )
    return {"values": vals, "accuracies": accs}
