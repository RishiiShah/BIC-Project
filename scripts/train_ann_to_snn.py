#!/usr/bin/env python3
"""Compare ANN-to-SNN conversion against Direct-Trained Conv+TCN SNN on 18-class EMG."""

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
from emg_snn.models.ann_to_snn import (
    CNN_TCN,
    CNN_TCN_Improved,
    MediumCNN,
    SNNFromANN,
    SNNFromANNV2,
)
from emg_snn.models.spiking_cnn import DirectTrainedSNN
from emg_snn.training.trainer import evaluate_model, train_model


def main() -> None:
    parser = build_base_parser(
        description="Train ANN baselines, convert ANN->SNN, and compare with DirectTrainedSNN.",
        default_config="configs/conv_snn_18class.json",
    )
    parser.add_argument(
        "--mode",
        choices=("convert", "direct", "both"),
        default="both",
        help="Run ANN->SNN conversion, direct Conv+TCN SNN training, or both.",
    )
    parser.add_argument(
        "--ann-arch",
        choices=("medium_cnn", "cnn_tcn", "cnn_tcn_improved"),
        default="cnn_tcn_improved",
        help="ANN backbone to train before conversion.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override SNN simulation timesteps for conversion and DirectTrainedSNN.",
    )
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    if args.timesteps is not None:
        cfg.snn_timesteps = args.timesteps
    set_seed(cfg.seed)
    device = resolve_device(args)
    print(f"Running ANN-vs-SNN pipeline ({args.mode})")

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
        augment=cfg.augment,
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

    out_dir = Path(cfg.output_dir)
    class_names = cfg.resolved_class_names()

    if args.mode in ("convert", "both"):
        if args.ann_arch == "medium_cnn":
            ann = MediumCNN(cfg.num_inputs, cfg.num_classes).to(device)
        elif args.ann_arch == "cnn_tcn":
            ann = CNN_TCN(cfg.num_inputs, cfg.num_classes).to(device)
        else:
            ann = CNN_TCN_Improved(cfg.num_inputs, cfg.num_classes).to(device)

        ann_epochs = args.epochs if args.epochs is not None else cfg.epochs_ann
        ann_hist = train_model(
            ann,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=ann_epochs,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            mode="ann",
            grad_clip=cfg.grad_clip,
            use_cosine_scheduler=True,
            use_adamw=True,
            checkpoint_path=out_dir / f"best_{args.ann_arch}.pth",
        )
        print(f"Best ANN Accuracy: {ann_hist.best_test_acc * 100:.2f}%")

        if isinstance(ann, CNN_TCN_Improved):
            snn_conv = SNNFromANNV2(ann, timesteps=cfg.snn_timesteps, beta=cfg.v_decay).to(device)
        else:
            snn_conv = SNNFromANN(ann, timesteps=cfg.snn_timesteps, beta=cfg.v_decay).to(device)

        conv_acc, conv_preds, conv_targets = evaluate_model(
            snn_conv, test_loader, device=device, mode="direct_snn"
        )
        print(
            f"Converted SNN Accuracy: {conv_acc * 100:.2f}% "
            f"(Drop: {(ann_hist.best_test_acc - conv_acc) * 100:.2f}%)"
        )
        save_standard_artifacts(
            out_dir=out_dir,
            prefix=f"converted_{args.ann_arch}",
            targets=conv_targets,
            preds=conv_preds,
            class_names=class_names,
            train_acc=ann_hist.train_acc_history,
            test_acc=ann_hist.test_acc_history,
            loss_hist=ann_hist.loss_history,
            final_acc=conv_acc,
        )

    if args.mode in ("direct", "both"):
        snn_epochs = args.epochs if args.epochs is not None else cfg.epochs_snn
        direct_steps = args.timesteps if args.timesteps is not None else cfg.window_size
        direct_snn = DirectTrainedSNN(
            num_inputs=cfg.num_inputs,
            num_classes=cfg.num_classes,
            timesteps=direct_steps,
            beta=cfg.v_decay,
            grad_slope=cfg.grad_slope,
        ).to(device)
        direct_hist = train_model(
            direct_snn,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=snn_epochs,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            mode="direct_snn",
            grad_clip=cfg.grad_clip,
            use_cosine_scheduler=True,
            use_adamw=True,
            checkpoint_path=out_dir / "best_direct_conv_tcn_snn.pth",
        )
        print(f"Best Direct-Trained Conv+TCN SNN Accuracy: {direct_hist.best_test_acc * 100:.2f}%")
        save_standard_artifacts(
            out_dir=out_dir,
            prefix="direct_conv_tcn",
            targets=direct_hist.final_targets,
            preds=direct_hist.final_preds,
            class_names=class_names,
            train_acc=direct_hist.train_acc_history,
            test_acc=direct_hist.test_acc_history,
            loss_hist=direct_hist.loss_history,
            final_acc=direct_hist.best_test_acc,
        )


if __name__ == "__main__":
    main()
