#!/usr/bin/env python3
"""Train and evaluate Poisson Rate-Encoded SNN architectures (RatePureSNN or SpikingCNN)."""

from __future__ import annotations

from pathlib import Path

from _cli_utils import (
    build_base_parser,
    load_and_override_config,
    resolve_device,
    save_standard_artifacts,
)
from emg_snn.config import set_seed
from emg_snn.data.dataset import create_dataloaders, load_or_generate_dataset
from emg_snn.models.pure_snn import RatePureSNN
from emg_snn.models.spiking_cnn import SpikingCNN
from emg_snn.training.trainer import train_model


def main() -> None:
    parser = build_base_parser(
        description="Rate-Encoded PureSNN or SpikingCNN for sEMG classification.",
        default_config="configs/rate_snn_5class.json",
    )
    parser.add_argument(
        "--model",
        choices=("pure", "spiking_cnn"),
        default="pure",
        help="Rate-coded architecture: 'pure' (MLP LIF) or 'spiking_cnn' (Conv1D+TCN LIF).",
    )
    parser.add_argument("--timesteps", type=int, default=None, help="Poisson spike train timesteps.")
    parser.add_argument("--all-classes", action="store_true", help="Train on all 18 Ninapro DB2 E1 classes.")
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    if args.timesteps is not None:
        cfg.snn_timesteps = args.timesteps
    if args.all_classes:
        cfg.target_classes = None
        cfg.num_classes = 18

    set_seed(cfg.seed)
    device = resolve_device(args)
    print(f"Running Rate SNN ({args.model})")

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
    train_loader, test_loader = create_dataloaders(
        x_arr,
        y_arr,
        batch_size=cfg.batch_size,
        test_size=cfg.test_size,
        seed=cfg.seed,
        pin_memory=(device.type == "cuda"),
    )

    if args.model == "pure":
        model = RatePureSNN(
            input_size=cfg.window_size * cfg.num_inputs,
            hidden_sizes=cfg.hidden_sizes,
            num_classes=cfg.num_classes,
            beta=cfg.v_decay,
            threshold=cfg.threshold,
        ).to(device)
    else:
        model = SpikingCNN(
            num_inputs=cfg.num_inputs,
            num_classes=cfg.num_classes,
            beta=cfg.v_decay,
            threshold=cfg.threshold,
        ).to(device)

    out_dir = Path(cfg.output_dir)
    history = train_model(
        model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=cfg.epochs,
        lr=cfg.learning_rate,
        mode="rate_snn",
        snn_timesteps=cfg.snn_timesteps,
        checkpoint_path=out_dir / f"best_rate_{args.model}.pth",
    )

    save_standard_artifacts(
        out_dir=out_dir,
        prefix=f"rate_{args.model}",
        targets=history.final_targets,
        preds=history.final_preds,
        class_names=cfg.resolved_class_names(),
        train_acc=history.train_acc_history,
        test_acc=history.test_acc_history,
        loss_hist=history.loss_history,
        final_acc=history.best_test_acc,
    )
    print(f"Best Test Accuracy: {history.best_test_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
