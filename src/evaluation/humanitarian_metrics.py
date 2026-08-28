"""Humanitarian / Crisis Category Classification Metrics.

Wraps the core classification metrics logic for Phase 6 multi-class requirements.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure project root is in sys.path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    format_metrics_summary,
    plot_confusion_matrix,
)

logger = logging.getLogger(__name__)

def evaluate_humanitarian_predictions(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    target_names: Sequence[str],
) -> dict[str, Any]:
    """Compute and structure evaluation metrics for humanitarian multi-class models.

    Args:
        y_true: Ground truth class labels (0-10).
        y_pred: Predicted class labels.
        target_names: Ordered list of humanitarian category string names.

    Returns:
        Structured metrics dictionary containing macro, weighted, and per-class stats.
    """
    logger.info("Computing humanitarian multi-class classification metrics...")
    
    # We pass y_prob=None since multi-class ROC-AUC is not requested for Phase 6
    return compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=None,
        target_names=target_names,
    )

def plot_humanitarian_confusion_matrix(
    cm: np.ndarray,
    target_names: Sequence[str],
    title: str,
    output_path: Path | str,
):
    """Plot an enlarged confusion matrix suitable for 11 classes."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#E2E8F0",
        annot_kws={"size": 8}
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=10)
    ax.set_ylabel("True Label", fontsize=11, labelpad=10)
    
    # Rotate x labels for better fit on 11 classes
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    
    plt.tight_layout()
    
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
