"""Comprehensive Classification Metrics and Evaluation Visualizations.

Computes accuracy, macro/weighted precision, recall, F1, per-class breakdown,
confusion matrix, and publication-ready evaluation plots.

Usage:
    from src.evaluation.classification_metrics import (
        compute_classification_metrics,
        format_metrics_summary,
        plot_confusion_matrix,
    )

    metrics = compute_classification_metrics(y_true, y_pred, y_prob=y_prob, target_names=["not_informative", "informative"])
    print(format_metrics_summary(metrics, model_name="Logistic Regression"))
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float] | None = None,
    target_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive classification evaluation metrics.

    Args:
        y_true: Ground truth binary or multiclass labels.
        y_pred: Predicted class labels.
        y_prob: Optional predicted class probabilities or decision function scores.
        target_names: Optional sequence of human-readable class names.

    Returns:
        Structured dictionary containing all computed metrics.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    classes = sorted(np.unique(np.concatenate([y_t, y_p])))
    names = list(target_names) if target_names else [str(c) for c in classes]

    # Global Aggregate Metrics
    acc = float(accuracy_score(y_t, y_p))
    macro_p = float(precision_score(y_t, y_p, average="macro", zero_division=0))
    macro_r = float(recall_score(y_t, y_p, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))

    weighted_p = float(precision_score(y_t, y_p, average="weighted", zero_division=0))
    weighted_r = float(recall_score(y_t, y_p, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_p, average="weighted", zero_division=0))

    # Per-Class Metrics
    per_class_p = precision_score(y_t, y_p, average=None, zero_division=0)
    per_class_r = recall_score(y_t, y_p, average=None, zero_division=0)
    per_class_f1 = f1_score(y_t, y_p, average=None, zero_division=0)

    per_class_dict: dict[str, dict[str, float]] = {}
    for idx, c in enumerate(classes):
        c_name = names[idx] if idx < len(names) else str(c)
        support = int((y_t == c).sum())
        per_class_dict[c_name] = {
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1": float(per_class_f1[idx]),
            "support": support,
        }

    # Confusion Matrix
    cm = confusion_matrix(y_t, y_p, labels=classes)

    # ROC-AUC if probability / score available for binary classification
    roc_auc = None
    if y_prob is not None and len(classes) == 2:
        try:
            prob_arr = np.asarray(y_prob)
            if prob_arr.ndim == 2 and prob_arr.shape[1] == 2:
                prob_arr = prob_arr[:, 1]
            roc_auc = float(roc_auc_score(y_t, prob_arr))
        except Exception:
            roc_auc = None

    # Text Classification Report
    text_report = classification_report(y_t, y_p, target_names=names, digits=4, zero_division=0)

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "roc_auc": roc_auc,
        "per_class": per_class_dict,
        "confusion_matrix": cm,
        "classes": [int(c) for c in classes],
        "target_names": names,
        "classification_report_text": text_report,
        "total_samples": len(y_t),
    }


def format_metrics_summary(metrics: dict[str, Any], model_name: str = "Model") -> str:
    """Format metrics dictionary into a clean textual summary."""
    lines = [
        f"\n{'='*65}",
        f" Evaluation Results: {model_name.upper()}",
        f"{'='*65}",
        f"Total Samples:      {metrics['total_samples']:,}",
        f"Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)",
        f"Macro F1:           {metrics['macro_f1']:.4f}",
        f"Weighted F1:        {metrics['weighted_f1']:.4f}",
        f"Macro Precision:    {metrics['macro_precision']:.4f}",
        f"Macro Recall:       {metrics['macro_recall']:.4f}",
    ]
    if metrics.get("roc_auc") is not None:
        lines.append(f"ROC-AUC:            {metrics['roc_auc']:.4f}")

    lines.append("\nPer-Class Breakdown:")
    for c_name, scores in metrics["per_class"].items():
        lines.append(
            f"  {c_name:<18}: Prec={scores['precision']:.4f}, Rec={scores['recall']:.4f}, "
            f"F1={scores['f1']:.4f}, Support={scores['support']:,}"
        )

    lines.append(f"{'='*65}\n")
    return "\n".join(lines)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str = "Confusion Matrix",
    output_path: str | Path | None = None,
    normalize: bool = False,
) -> plt.Figure:
    """Plot and optionally save a publication-quality confusion matrix heatmap.

    Args:
        cm: Confusion matrix array of shape (n_classes, n_classes).
        class_names: Labels for matrix axes.
        title: Plot title.
        output_path: Path to save the figure image.
        normalize: If True, normalizes row values to percentages.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)

    if normalize:
        cm_display = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2%"
    else:
        cm_display = cm
        fmt = ",d"

    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#E2E8F0",
    )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10, labelpad=8)
    ax.set_ylabel("True Label", fontsize=10, labelpad=8)
    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300, bbox_inches="tight")

    return fig
