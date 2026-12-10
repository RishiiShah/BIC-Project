"""Classification metric helpers and CSV prediction exporters.

All scores are computed on held-out windows (subjects 9 and 10 in the main split) and
returned as fractions in ``[0, 1]``; the README and reports show them as percentages.
With 17 gestures, uniform guessing scores about 5.9%. Test windows are not rebalanced
across gestures (only training is undersampled), so the project reports macro F1
alongside accuracy to keep frequent gestures from hiding weak results on rare ones.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from emg_snn.config import synchronize_device


def compute_accuracy(targets: Sequence[int], preds: Sequence[int]) -> float:
    """Return the fraction of windows whose predicted gesture equals the true gesture.

    Returns 0.0 for an empty target list instead of raising.
    """
    if not targets:
        return 0.0
    t_arr = np.asarray(targets)
    p_arr = np.asarray(preds)
    return float(np.mean(t_arr == p_arr))


def compute_macro_f1(targets: Sequence[int], preds: Sequence[int]) -> float:
    """Return the unweighted mean of per-gesture F1 scores.

    Every gesture counts equally regardless of how many windows it has, which makes this
    the main metric for comparing models across the 17 Exercise B gestures. Gestures
    with no predictions contribute 0 rather than raising a warning.
    """
    if not targets:
        return 0.0
    return float(f1_score(targets, preds, average="macro", zero_division=0))


def compute_per_class_f1(
    targets: Sequence[int],
    preds: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, float]:
    """Return F1 for each gesture, keyed by name, in ``class_names`` order.

    ``class_names[i]`` must be the name of class index ``i``. Gestures that never
    appear in ``targets`` or ``preds`` score 0.0. Used for the per-gesture F1 figure.
    """
    scores = f1_score(
        targets,
        preds,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )
    return {name: float(score) for name, score in zip(class_names, scores)}


def summarize_top_confusions(
    targets: Sequence[int],
    preds: Sequence[int],
    class_names: Sequence[str],
    top_k: int = 8,
) -> List[Dict[str, object]]:
    """Return the ``top_k`` most frequent mistakes as true/predicted gesture pairs.

    Each entry gives the raw window ``count`` and ``true_class_rate``, the share of that
    true gesture's windows sent to the wrong prediction. Sorted by count, largest first.
    """
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    row_totals = cm.sum(axis=1)
    confusions = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i == j or cm[i, j] == 0:
                continue
            confusions.append(
                {
                    "true_gesture": class_names[i],
                    "pred_gesture": class_names[j],
                    "count": int(cm[i, j]),
                    "true_class_rate": float(cm[i, j] / max(1, row_totals[i])),
                }
            )
    confusions.sort(key=lambda item: item["count"], reverse=True)
    return confusions[:top_k]


def evaluate_proposal_model(
    model,
    loader,
    device,
) -> Tuple[Dict[str, float], List[int], List[int]]:
    """Evaluate a FeedForwardSNN or RecurrentSNN and return ``(metrics, preds, targets)``.

    The predicted gesture is the output neuron with the most spikes over the window.
    ``metrics`` holds:

    - ``accuracy`` and ``macro_f1``: see :func:`compute_accuracy` and
      :func:`compute_macro_f1`.
    - ``avg_hidden_spikes_per_sample`` and ``avg_output_spikes_per_sample``: mean spike
      counts per window in each layer; ``avg_spikes_per_sample`` is their sum. These are
      the activity figures used as a proxy for neuromorphic cost.
    - ``hidden_firing_rate``: hidden spikes per neuron per timestep, in ``[0, 1]``.
    - ``latency_ms_per_window``: elapsed wall time for batched inference divided by the
      number of windows, after one warm-up batch. This is software timing on the
      evaluation device, not end-to-end response time or energy.
    - ``num_samples``: number of windows scored.
    """
    import torch

    model.eval()
    preds: List[int] = []
    targets: List[int] = []
    total_hidden_spikes = 0.0
    total_output_spikes = 0.0
    total_samples = 0
    timesteps = 1
    hidden_size = int(getattr(model, "hidden_size", 1))

    # Warm up one batch before timing inference latency.
    with torch.no_grad():
        for data, _ in loader:
            timesteps = int(data.shape[1])
            _ = model.forward_with_spike_breakdown(data.to(device))
            break

        synchronize_device(device)
        start_time = time.perf_counter()

        for data, target in loader:
            data = data.to(device)
            spk_out_rec, hid_spk, out_spk = model.forward_with_spike_breakdown(data)
            batch_preds = spk_out_rec.sum(dim=0).argmax(dim=1)

            preds.extend(batch_preds.cpu().tolist())
            targets.extend(target.tolist())
            total_hidden_spikes += float(hid_spk.sum().item())
            total_output_spikes += float(out_spk.sum().item())
            total_samples += int(data.size(0))

        synchronize_device(device)
        elapsed_s = time.perf_counter() - start_time

    avg_hid = total_hidden_spikes / max(1, total_samples)
    avg_out = total_output_spikes / max(1, total_samples)
    metrics = {
        "accuracy": compute_accuracy(targets, preds),
        "macro_f1": compute_macro_f1(targets, preds),
        "avg_spikes_per_sample": avg_hid + avg_out,
        "avg_hidden_spikes_per_sample": avg_hid,
        "avg_output_spikes_per_sample": avg_out,
        "hidden_firing_rate": avg_hid / max(1, hidden_size * timesteps),
        "latency_ms_per_window": (elapsed_s * 1000.0) / max(1, total_samples),
        "num_samples": float(total_samples),
    }
    return metrics, preds, targets


def format_classification_report(
    targets: Sequence[int],
    preds: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
) -> str:
    """Return scikit-learn's per-gesture precision, recall, and F1 table as text."""
    labels = list(range(len(class_names))) if class_names is not None else None
    return classification_report(
        targets,
        preds,
        labels=labels,
        target_names=list(class_names) if class_names is not None else None,
        zero_division=0,
    )


def save_predictions_csv(
    targets: Sequence[int],
    preds: Sequence[int],
    output_path: str | Path,
    class_names: Optional[Sequence[str]] = None,
) -> Path:
    """Write one row per test window with true and predicted indices (and names if given)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"true_idx": list(targets), "pred_idx": list(preds)}
    if class_names is not None:
        data["true_label"] = [class_names[i] for i in targets]
        data["pred_label"] = [class_names[i] for i in preds]
    pd.DataFrame(data).to_csv(out, index=False)
    return out
