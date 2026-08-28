"""Model evaluation, metrics calculation, and error analysis modules."""

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    format_metrics_summary,
    plot_confusion_matrix,
)
from src.evaluation.error_analysis import (
    extract_error_cases,
    extract_top_features,
    generate_error_analysis_report,
)
from src.evaluation.transformer_error_analysis import (
    analyze_transformer_errors,
    generate_transformer_error_report,
    plot_training_curves,
)

__all__ = [
    "analyze_transformer_errors",
    "compute_classification_metrics",
    "extract_error_cases",
    "extract_top_features",
    "format_metrics_summary",
    "generate_error_analysis_report",
    "generate_transformer_error_report",
    "plot_confusion_matrix",
    "plot_training_curves",
]
