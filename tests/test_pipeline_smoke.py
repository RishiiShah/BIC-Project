"""Smoke tests for preprocessing, spike encoding, and SNN/ANN model forward passes."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HAS_ML_STACK = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "pandas", "sklearn", "torch", "snntorch")
)


@unittest.skipUnless(HAS_ML_STACK, "Requires numpy, pandas, scikit-learn, torch, and snntorch")
class TestPipelineSmoke(unittest.TestCase):
    """End-to-end forward and synthetic dataset smoke tests."""

    def test_synthetic_dataset_and_models(self) -> None:
        import torch

        from emg_snn.data.dataset import create_dataloaders, load_or_generate_dataset
        from emg_snn.encoding.encoders import multi_threshold_encode, rate_encode, rate_temporal_encode
        from emg_snn.models import (
            CNN_TCN,
            CNN_TCN_Improved,
            DeepConvSNN,
            DirectPureSNN,
            DirectTrainedSNN,
            HierarchicalSNNEnsemble,
            MediumCNN,
            MultiClassConvSNN,
            RatePureSNN,
            SNNFromANN,
            SNNFromANNV2,
            SpikingCNN,
        )

        x_arr, y_arr = load_or_generate_dataset(
            glob_path="",
            use_synthetic=True,
            synthetic_samples=1200,
            window_size=32,
            stride=16,
            target_classes=[1, 5, 6, 11, 13],
            num_classes=5,
        )
        self.assertEqual(x_arr.ndim, 3)
        self.assertEqual(x_arr.shape[1:], (32, 12))

        train_loader, _ = create_dataloaders(x_arr, y_arr, batch_size=4)
        batch_x, _ = next(iter(train_loader))

        # Direct & Conv SNNs
        self.assertEqual(DirectPureSNN(12, 32, 5)(batch_x).shape, (32, 4, 5))
        self.assertEqual(MultiClassConvSNN(12, 5)(batch_x).shape, (32, 4, 5))
        self.assertEqual(DirectTrainedSNN(12, 5, timesteps=6)(batch_x).shape, (6, 4, 5))

        # Rate-coded SNNs
        spk_train = rate_encode(batch_x, timesteps=6)
        self.assertEqual(RatePureSNN(32 * 12, [64, 32], 5)(spk_train).shape, (4, 5))
        self.assertEqual(SpikingCNN(12, 5)(spk_train).shape, (4, 5))

        # ANN baselines & conversion wrappers
        med = MediumCNN(12, 5)
        tcn = CNN_TCN(12, 5)
        imp = CNN_TCN_Improved(12, 5)
        self.assertEqual(med(batch_x).shape, (4, 5))
        self.assertEqual(tcn(batch_x).shape, (4, 5))
        self.assertEqual(imp(batch_x).shape, (4, 5))
        self.assertEqual(SNNFromANN(med, timesteps=4)(batch_x).shape, (4, 5))
        self.assertEqual(SNNFromANNV2(imp, timesteps=4)(batch_x).shape, (4, 5))

        # NumPy encoders & models
        mt = multi_threshold_encode(x_arr[0], timesteps=32)
        rt = rate_temporal_encode(x_arr[0], timesteps=32)
        self.assertEqual(mt.shape, (32, 36))
        self.assertEqual(rt.shape, (32, 24))
        self.assertEqual(DeepConvSNN(36, 5, 32)(mt).shape, (5,))
        self.assertEqual(HierarchicalSNNEnsemble(36, 5, 32, num_experts=2)(mt).shape, (5,))

    def test_invalid_subject_partitions(self) -> None:
        from emg_snn.data.subject_split import load_subject_split_datasets

        for train, val, test in (([1], [1], [2]), ([1], [2], [1]), ([1], [2], [2])):
            with self.subTest(train=train, val=val, test=test):
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    load_subject_split_datasets("unused", train, val, test)
        with self.assertRaisesRegex(ValueError, "at least one"):
            load_subject_split_datasets("unused", [1], [], [2])

    def test_proposal_subject_split_and_ff_vs_rlif(self) -> None:
        import numpy as np

        from emg_snn.config import EXERCISE_B_CLASSES, describe_device, get_device
        from emg_snn.data.subject_split import build_split_dataloaders, load_subject_split_datasets
        from emg_snn.encoding.encoders import delta_encode
        from emg_snn.evaluation.metrics import (
            compute_per_class_f1,
            evaluate_proposal_model,
            summarize_top_confusions,
        )
        from emg_snn.models.proposal_snn import FeedForwardSNN, RecurrentSNN

        cpu_dev = get_device("cpu")
        self.assertEqual(cpu_dev.type, "cpu")
        self.assertEqual(describe_device(cpu_dev), "cpu")
        auto_dev = get_device("auto")
        self.assertIn(auto_dev.type, ("cuda", "mps", "cpu"))
        with self.assertRaises(ValueError):
            get_device("tpu")

        # Exact UP/DOWN delta encoding verification
        toy = np.array([[[0.0, 1.0], [0.5, 0.2], [0.5, 0.2]]], dtype=np.float32)
        spikes = delta_encode(toy, threshold=0.1)
        self.assertEqual(spikes.shape, (1, 3, 4))
        self.assertEqual(spikes[0, 1].tolist(), [1.0, 0.0, 0.0, 1.0])

        split = load_subject_split_datasets(
            data_dir="data/first_10_subs",
            train_subjects=[1, 2],
            val_subjects=[3],
            test_subjects=[4],
            target_classes=EXERCISE_B_CLASSES,
            window_size=20,
            stride=10,
            downsample_factor=1,
            use_synthetic=True,
        )
        self.assertEqual(split.x_train.shape[1:], (20, 24))
        self.assertEqual(split.x_val.shape[1:], (20, 24))
        self.assertEqual(split.x_test.shape[1:], (20, 24))

        _, _, test_loader = build_split_dataloaders(split, batch_size=8)
        names = [f"G{i}" for i in range(17)]
        for model_cls in (FeedForwardSNN, RecurrentSNN):
            model = model_cls(input_size=24, hidden_size=32, num_classes=17)
            metrics, preds, targets = evaluate_proposal_model(model, test_loader, device=next(model.parameters()).device)
            self.assertEqual(len(preds), len(targets))
            self.assertIn("avg_hidden_spikes_per_sample", metrics)
            self.assertIn("avg_output_spikes_per_sample", metrics)
            self.assertGreaterEqual(metrics["avg_spikes_per_sample"], 0.0)
            self.assertGreater(metrics["latency_ms_per_window"], 0.0)
            f1s = compute_per_class_f1(targets, preds, names)
            self.assertEqual(len(f1s), 17)
            summarize_top_confusions(targets, preds, names, top_k=3)


if __name__ == "__main__":
    unittest.main()
