"""One-epoch trainer smoke tests and subject-split edge cases (synthetic, CPU-only)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from emg_snn.data.subject_split import (
    build_split_dataloaders,
    load_subject_split_datasets,
    validate_subject_split,
)
from emg_snn.models.proposal_snn import FeedForwardSNN, RecurrentSNN
from emg_snn.training.trainer import TrainingHistory, evaluate_model, train_model

NUM_CLASSES = 17
INPUT_SIZE = 24
TIMESTEPS = 10


def _tiny_loaders(n: int = 24, batch_size: int = 8):
    gen = torch.Generator().manual_seed(0)
    x = (torch.rand(n, TIMESTEPS, INPUT_SIZE, generator=gen) < 0.2).float()
    y = torch.randint(0, NUM_CLASSES, (n,), generator=gen)
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=False), DataLoader(ds, batch_size=batch_size)


@pytest.mark.parametrize("model_cls", [FeedForwardSNN, RecurrentSNN])
def test_one_epoch_direct_snn_training(tmp_path, model_cls):
    torch.manual_seed(0)
    train_loader, test_loader = _tiny_loaders()
    model = model_cls(input_size=INPUT_SIZE, hidden_size=16, num_classes=NUM_CLASSES)
    ckpt = tmp_path / "ckpt" / "best.pth"

    history = train_model(
        model,
        train_loader,
        test_loader,
        device=torch.device("cpu"),
        epochs=1,
        mode="direct_snn",
        checkpoint_path=ckpt,
        verbose=False,
    )

    assert isinstance(history, TrainingHistory)
    assert len(history.loss_history) == len(history.train_acc_history) == len(history.test_acc_history) == 1
    assert math.isfinite(history.loss_history[0])
    assert 0.0 <= history.train_acc_history[0] <= 1.0
    assert 0.0 <= history.best_test_acc <= 1.0
    assert len(history.final_preds) == len(history.final_targets) == 24
    assert all(0 <= p < NUM_CLASSES for p in history.final_preds)

    # A checkpoint is written only when test accuracy improves over 0.
    if history.best_test_acc > 0:
        assert ckpt.exists()
        state = torch.load(ckpt, map_location="cpu")
        assert set(state) == set(model.state_dict())
    else:
        assert not ckpt.exists()


def test_evaluate_model_rejects_unknown_mode():
    _, loader = _tiny_loaders()
    model = FeedForwardSNN(input_size=INPUT_SIZE, hidden_size=8, num_classes=NUM_CLASSES)
    with pytest.raises(ValueError):
        evaluate_model(model, loader, device=torch.device("cpu"), mode="bogus")


# --- subject_split edge cases -------------------------------------------------


@pytest.mark.parametrize(
    "train,val,test",
    [
        ([], [8], [9]),
        ([1], [8], []),
        ([], [], []),
    ],
)
def test_validate_split_rejects_empty_partitions(train, val, test):
    with pytest.raises(ValueError, match="at least one"):
        validate_subject_split(train, val, test)


@pytest.mark.parametrize(
    "train,val,test",
    [
        ([1, 1], [8], [9]),  # duplicate within a partition
        ([1, 2], [2], [9]),  # train/val overlap
        ([1], [8], [8, 9]),  # val/test overlap
    ],
)
def test_validate_split_rejects_repeated_subjects(train, val, test):
    with pytest.raises(ValueError, match="exactly once"):
        validate_subject_split(train, val, test)


def test_validate_split_accepts_project_partition():
    validate_subject_split([1, 2, 3, 4, 5, 6, 7], [8], [9, 10])


def test_missing_subject_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="S1_E1_A1_combined.csv"):
        load_subject_split_datasets(tmp_path, [1], [2], [3], use_synthetic=False)


def test_auto_threshold_is_selected_from_candidates():
    candidates = (0.02, 0.04, 0.06, 0.10)
    split = load_subject_split_datasets(
        "unused",
        [1],
        [2],
        [3],
        window_size=20,
        stride=10,
        downsample_factor=1,
        delta_threshold=None,
        delta_candidates=candidates,
        use_synthetic=True,
    )
    assert split.delta_threshold in candidates
    assert split.train_mean.shape == split.train_std.shape == (12,)
    assert np.all(split.train_std > 0)
    for x, y in ((split.x_train, split.y_train), (split.x_val, split.y_val), (split.x_test, split.y_test)):
        assert x.shape[1:] == (20, INPUT_SIZE)
        assert len(x) == len(y) > 0
        assert set(np.unique(x)) <= {0.0, 1.0}
        assert y.min() >= 0 and y.max() < NUM_CLASSES


def test_split_is_deterministic_for_a_seed():
    kwargs = dict(window_size=20, stride=10, downsample_factor=1, use_synthetic=True, seed=3)
    a = load_subject_split_datasets("unused", [1], [2], [3], **kwargs)
    b = load_subject_split_datasets("unused", [1], [2], [3], **kwargs)
    np.testing.assert_array_equal(a.x_train, b.x_train)
    np.testing.assert_array_equal(a.y_test, b.y_test)


def test_build_split_dataloaders_batches():
    split = load_subject_split_datasets(
        "unused", [1], [2], [3], window_size=20, stride=10, downsample_factor=1, use_synthetic=True
    )
    loaders = build_split_dataloaders(split, batch_size=5)
    assert len(loaders) == 3
    xb, yb = next(iter(loaders[0]))
    assert xb.shape[1:] == (20, INPUT_SIZE)
    assert xb.shape[0] == yb.shape[0] <= 5
    assert sum(len(b[1]) for b in loaders[2]) == len(split.y_test)
