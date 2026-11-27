"""Classification metric helpers and CSV prediction exporters."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from emg_snn.config import synchronize_device


def compute_accuracy(targets: Sequence[int], preds: Sequence[int]) -> float:
    """Compute fraction of exact prediction matches."""
    if not targets:
        return 0.0
    t_arr = np.asarray(targets)
    p_arr = np.asarray(preds)
    return float(np.mean(t_arr == p_arr))


def compute_macro_f1(targets: Sequence[int], preds: Sequence[int]) -> float:
    """Compute unweighted macro-averaged F1 score across classes."""
    if not targets:
        return 0.0
    return float(f1_score(targets, preds, average="macro", zero_division=0))


def compute_per_class_f1(
    targets: Sequence[int],
    preds: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, float]:
    """Compute per-gesture F1 score keyed by gesture name."""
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
    """Return the top-K most frequent off-diagonal gesture confusions."""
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
    """Measure accuracy, macro F1, spike breakdown, and latency/window on a DataLoader."""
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
    """Return a formatted scikit-learn precision/recall/F1 summary string."""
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
    """Export test targets and predictions to a CSV file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"true_idx": list(targets), "pred_idx": list(preds)}
    if class_names is not None:
        data["true_label"] = [class_names[i] for i in targets]
        data["pred_label"] = [class_names[i] for i in preds]
    pd.DataFrame(data).to_csv(out, index=False)
    return out
