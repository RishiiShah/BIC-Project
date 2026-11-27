"""Evaluation metrics, reporting, and diagnostic plotting utilities."""

from emg_snn.evaluation.metrics import (
    compute_accuracy,
    compute_macro_f1,
    compute_per_class_f1,
    evaluate_proposal_model,
    format_classification_report,
    save_predictions_csv,
    summarize_top_confusions,
)
from emg_snn.evaluation.plotting import (
    plot_confusion_matrix,
    plot_hyperparameter_curve,
    plot_learning_curves,
    plot_model_comparison,
    plot_per_class_f1,
)

__all__ = [
    "compute_accuracy",
    "compute_macro_f1",
    "compute_per_class_f1",
    "evaluate_proposal_model",
    "format_classification_report",
    "plot_confusion_matrix",
    "plot_hyperparameter_curve",
    "plot_learning_curves",
    "plot_model_comparison",
    "plot_per_class_f1",
    "save_predictions_csv",
    "summarize_top_confusions",
]
