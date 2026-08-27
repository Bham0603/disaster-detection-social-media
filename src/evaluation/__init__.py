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

__all__ = [
    "compute_classification_metrics",
    "format_metrics_summary",
    "plot_confusion_matrix",
    "extract_error_cases",
    "extract_top_features",
    "generate_error_analysis_report",
]
