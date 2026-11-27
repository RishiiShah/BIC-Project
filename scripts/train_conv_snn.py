#!/usr/bin/env python3
"""Train 18-class Convolutional SNN (PyTorch BPTT) or pure-NumPy DeepConvSNN / Ensemble."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

from _cli_utils import (
    build_base_parser,
    load_and_override_config,
    resolve_device,
    save_standard_artifacts,
)
from emg_snn.config import set_seed
from emg_snn.data.dataset import create_dataloaders, load_or_generate_dataset
from emg_snn.encoding.encoders import encode_emg_numpy
from emg_snn.models.numpy_snn import DeepConvSNN, HierarchicalSNNEnsemble
from emg_snn.models.spiking_cnn import MultiClassConvSNN
from emg_snn.training.trainer import train_model


def _run_numpy_backend(cfg, x_arr: np.ndarray, y_arr: np.ndarray, backend: str, encoding: str) -> None:
    x_train, x_test, y_train, y_test = train_test_split(
        x_arr, y_arr, test_size=cfg.test_size, random_state=cfg.seed, stratify=y_arr
    )
    in_channels_encoded = cfg.num_inputs * (3 if encoding == "multi_threshold" else 2)
    if backend == "ensemble":
        model = HierarchicalSNNEnsemble(
            in_channels=in_channels_encoded,
            num_classes=cfg.num_classes,
            timesteps=cfg.window_size,
            num_experts=3,
        )
    else:
        model = DeepConvSNN(
            in_channels=in_channels_encoded,
            num_classes=cfg.num_classes,
            timesteps=cfg.window_size,
            learning_rate=cfg.learning_rate,
        )

    train_hist, test_hist = [], []
    last_preds, last_targets = [], y_test.tolist()
    rng = np.random.default_rng(cfg.seed)

    for epoch in range(cfg.epochs):
        indices = rng.permutation(len(y_train))
        correct = 0
        for idx in indices:
            spikes = encode_emg_numpy(x_train[idx], cfg.window_size, method=encoding)
            out = model(spikes)
            pred = int(np.argmax(out)) if np.sum(out) > 0 else -1
            if pred == int(y_train[idx]):
                correct += 1
            model.train_step(int(y_train[idx]))
        train_acc = correct / max(1, len(y_train))
        train_hist.append(train_acc)

        preds = []
        for idx in range(len(y_test)):
            spikes = encode_emg_numpy(x_test[idx], cfg.window_size, method=encoding)
            out = model(spikes)
            preds.append(int(np.argmax(out)) if np.sum(out) > 0 else 0)
        test_acc = float(np.mean(np.asarray(preds) == y_test))
        test_hist.append(test_acc)
        last_preds = preds
        print(f"Epoch {epoch + 1:2d}/{cfg.epochs} | Train Acc: {train_acc * 100:.2f}% | Test Acc: {test_acc * 100:.2f}%")

    save_standard_artifacts(
        out_dir=Path(cfg.output_dir),
        prefix=f"numpy_{backend}",
        targets=last_targets,
        preds=last_preds,
        class_names=cfg.resolved_class_names(),
        train_acc=train_hist,
        test_acc=test_hist,
        loss_hist=None,
        final_acc=test_hist[-1] if test_hist else 0.0,
    )


def main() -> None:
    parser = build_base_parser(
        description="Convolutional SNN trainer (PyTorch BPTT or pure-NumPy baseline).",
        default_config="configs/conv_snn_18class.json",
    )
    parser.add_argument(
        "--backend",
        choices=("torch", "numpy", "ensemble"),
        default="torch",
        help="Training backend: 'torch' (MultiClassConvSNN), 'numpy' (DeepConvSNN), or 'ensemble'.",
    )
    parser.add_argument(
        "--numpy-encoding",
        choices=("multi_threshold", "rate_temporal"),
        default="multi_threshold",
        help="Spike encoding method when using NumPy backends.",
    )
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    set_seed(cfg.seed)

    x_arr, y_arr = load_or_generate_dataset(
        glob_path=cfg.data_glob,
        use_synthetic=args.synthetic,
        window_size=cfg.window_size,
        stride=cfg.stride,
        moving_avg_window=cfg.moving_avg_window,
        standardize=cfg.standardize,
        num_inputs=cfg.num_inputs,
        max_files=cfg.max_files,
        subsample_ratio=cfg.subsample_ratio,
        target_classes=cfg.target_classes,
        num_classes=cfg.num_classes,
        seed=cfg.seed,
    )

    if args.backend in ("numpy", "ensemble"):
        print(f"Running NumPy backend ({args.backend})...")
        _run_numpy_backend(cfg, x_arr, y_arr, args.backend, args.numpy_encoding)
        return

    device = resolve_device(args)
    print("Running MultiClassConvSNN (PyTorch BPTT)")
    train_loader, test_loader = create_dataloaders(
        x_arr,
        y_arr,
        batch_size=cfg.batch_size,
        test_size=cfg.test_size,
        seed=cfg.seed,
        pin_memory=(device.type == "cuda"),
    )
    model = MultiClassConvSNN(
        num_inputs=cfg.num_inputs,
        num_classes=cfg.num_classes,
        beta=cfg.v_decay,
        grad_slope=cfg.grad_slope,
    ).to(device)

    out_dir = Path(cfg.output_dir)
    history = train_model(
        model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=cfg.epochs,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        mode="direct_snn",
        grad_clip=cfg.grad_clip,
        checkpoint_path=out_dir / "best_multiclass_conv_snn.pth",
    )

    save_standard_artifacts(
        out_dir=out_dir,
        prefix="multiclass_conv_snn",
        targets=history.final_targets,
        preds=history.final_preds,
        class_names=cfg.resolved_class_names(),
        train_acc=history.train_acc_history,
        test_acc=history.test_acc_history,
        loss_hist=history.loss_history,
        final_acc=history.best_test_acc,
    )


if __name__ == "__main__":
    main()
