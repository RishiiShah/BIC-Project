#!/usr/bin/env python3
"""Train and evaluate the Direct-Encoded Pure SNN (and optional V_th / beta sweeps)."""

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
from emg_snn.evaluation.plotting import plot_hyperparameter_curve
from emg_snn.models.pure_snn import DirectPureSNN
from emg_snn.training.sweeps import run_threshold_sweep, run_vdecay_sweep
from emg_snn.training.trainer import train_model


def main() -> None:
    parser = build_base_parser(
        description="Direct-Encoded Pure SNN for sEMG gesture classification.",
        default_config="configs/direct_snn_5class.json",
    )
    parser.add_argument("--v-decay", type=float, default=None, help="LIF membrane potential decay beta.")
    parser.add_argument("--threshold", type=float, default=None, help="LIF firing threshold V_th.")
    parser.add_argument(
        "--run-sweeps",
        action="store_true",
        help="Run V_th and beta hyperparameter sensitivity sweeps after main training.",
    )
    args = parser.parse_args()

    cfg = load_and_override_config(args)
    if args.v_decay is not None:
        cfg.v_decay = args.v_decay
    if args.threshold is not None:
        cfg.threshold = args.threshold

    set_seed(cfg.seed)
    device = resolve_device(args)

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

    model = DirectPureSNN(
        num_inputs=cfg.num_inputs,
        hidden_size=cfg.hidden_size,
        num_outputs=cfg.num_classes,
        v_decay=cfg.v_decay,
        threshold=cfg.threshold,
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
        mode="direct_snn",
        checkpoint_path=out_dir / "best_direct_pure_snn.pth",
    )

    class_names = cfg.resolved_class_names()
    final_acc = history.best_test_acc
    save_standard_artifacts(
        out_dir=out_dir,
        prefix="direct_snn",
        targets=history.final_targets,
        preds=history.final_preds,
        class_names=class_names,
        train_acc=history.train_acc_history,
        test_acc=history.test_acc_history,
        loss_hist=history.loss_history,
        final_acc=final_acc,
    )
    print(f"Best Test Accuracy: {history.best_test_acc * 100:.2f}%")

    if args.run_sweeps:
        print("\n=== Experiment 2: Threshold (V_th) Sweep ===")
        th_res = run_threshold_sweep(
            train_loader,
            test_loader,
            device=device,
            num_inputs=cfg.num_inputs,
            hidden_size=cfg.hidden_size,
            num_outputs=cfg.num_classes,
            epochs=cfg.epochs,
            lr=cfg.learning_rate,
        )
        plot_hyperparameter_curve(
            th_res["values"],
            th_res["accuracies"],
            xlabel="V_th",
            title="Effect of Threshold (V_th)",
            output_path=out_dir / "plot_vth_effect.png",
            color="blue",
        )

        print("\n=== Experiment 3: Decay (beta) Sweep ===")
        decay_res = run_vdecay_sweep(
            train_loader,
            test_loader,
            device=device,
            num_inputs=cfg.num_inputs,
            hidden_size=cfg.hidden_size,
            num_outputs=cfg.num_classes,
            epochs=cfg.epochs,
            lr=cfg.learning_rate,
        )
        plot_hyperparameter_curve(
            decay_res["values"],
            decay_res["accuracies"],
            xlabel="V_decay (beta)",
            title="Effect of Voltage Decay (beta)",
            output_path=out_dir / "plot_vdecay_effect.png",
            color="red",
        )


if __name__ == "__main__":
    main()
