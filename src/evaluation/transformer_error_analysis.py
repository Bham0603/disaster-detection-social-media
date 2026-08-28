"""Transformer Error Analysis and Model Comparison Module.

Performs qualitative and quantitative error analysis on Transformer predictions:
- False Positives and False Negatives identification
- High-confidence errors and uncertain prediction detection
- Comparative error tracking against classical baseline (Logistic Regression)
- Training & validation curve visualization

Usage:
    from src.evaluation.transformer_error_analysis import (
        analyze_transformer_errors,
        generate_transformer_error_report,
        plot_training_curves,
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


def analyze_transformer_errors(
    df_test: pd.DataFrame,
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    baseline_pred: np.ndarray | Sequence[int] | None = None,
    target_names: Sequence[str] = ("not_informative", "informative"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze classification errors, confidence margins, and baseline comparison.

    Args:
        df_test: Test split metadata DataFrame.
        y_true: Ground truth integer labels.
        y_pred: Transformer predicted labels.
        y_prob: Predicted positive class ('informative') probabilities.
        baseline_pred: Optional predicted labels from classical baseline model.
        target_names: Class label names.

    Returns:
        Tuple of (errors_df: pd.DataFrame, stats: dict[str, Any]).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    is_error = y_true_arr != y_pred_arr
    total_samples = len(y_true_arr)
    total_errors = int(np.sum(is_error))

    # Error type tags
    error_types = []
    confidence = []
    for true, pred, prob in zip(y_true_arr, y_pred_arr, y_prob_arr, strict=False):
        conf = float(prob if pred == 1 else (1.0 - prob))
        confidence.append(conf)
        if true == 0 and pred == 1:
            error_types.append("False Positive")
        elif true == 1 and pred == 0:
            error_types.append("False Negative")
        else:
            error_types.append("Correct")

    analysis_df = df_test.copy()
    analysis_df["y_true"] = y_true_arr
    analysis_df["y_pred"] = y_pred_arr
    analysis_df["y_prob"] = y_prob_arr
    analysis_df["confidence"] = confidence
    analysis_df["error_type"] = error_types

    if baseline_pred is not None:
        base_arr = np.asarray(baseline_pred, dtype=int)
        analysis_df["baseline_pred"] = base_arr
        analysis_df["transformer_won"] = (y_pred_arr == y_true_arr) & (base_arr != y_true_arr)
        analysis_df["baseline_won"] = (base_arr == y_true_arr) & (y_pred_arr != y_true_arr)
        analysis_df["both_failed"] = (y_pred_arr != y_true_arr) & (base_arr != y_true_arr)
    else:
        analysis_df["baseline_pred"] = np.nan
        analysis_df["transformer_won"] = False
        analysis_df["baseline_won"] = False
        analysis_df["both_failed"] = False

    errors_df = analysis_df[analysis_df["error_type"] != "Correct"].copy()

    fp_count = int(np.sum(analysis_df["error_type"] == "False Positive"))
    fn_count = int(np.sum(analysis_df["error_type"] == "False Negative"))
    high_conf_errors = int(np.sum((analysis_df["error_type"] != "Correct") & (analysis_df["confidence"] >= 0.85)))
    borderline_cases = int(np.sum((analysis_df["confidence"] >= 0.45) & (analysis_df["confidence"] <= 0.55)))

    stats = {
        "total_samples": total_samples,
        "total_errors": total_errors,
        "error_rate": float(total_errors / total_samples) if total_samples > 0 else 0.0,
        "false_positives": fp_count,
        "false_negatives": fn_count,
        "high_confidence_errors": high_conf_errors,
        "borderline_uncertain_cases": borderline_cases,
    }

    if baseline_pred is not None:
        stats["transformer_recovered_from_baseline"] = int(np.sum(analysis_df["transformer_won"]))
        stats["baseline_outperformed_transformer"] = int(np.sum(analysis_df["baseline_won"]))
        stats["both_failed_cases"] = int(np.sum(analysis_df["both_failed"]))

    logger.info(
        "Transformer Error Analysis: Total Errors=%d (%.2f%%) [FP=%d, FN=%d, HighConf=%d]",
        total_errors,
        stats["error_rate"] * 100,
        fp_count,
        fn_count,
        high_conf_errors,
    )

    return errors_df, stats


def plot_training_curves(
    log_history: Sequence[dict[str, Any]],
    output_path: Path | str,
    title: str = "DistilBERT Fine-Tuning Learning Curves",
) -> plt.Figure | None:
    """Plot training loss, validation loss, and validation metrics across training steps.

    Args:
        log_history: List of log dictionaries recorded by Hugging Face Trainer.
        output_path: Destination image path.
        title: Plot super-title.

    Returns:
        Matplotlib Figure object.
    """
    train_steps, train_losses = [], []
    eval_epochs, eval_losses, eval_macro_f1s, eval_accuracies = [], [], [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_epochs.append(entry.get("epoch", len(eval_epochs) + 1))
            eval_losses.append(entry["eval_loss"])
            if "eval_macro_f1" in entry:
                eval_macro_f1s.append(entry["eval_macro_f1"])
            if "eval_accuracy" in entry:
                eval_accuracies.append(entry["eval_accuracy"])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    # Plot 1: Loss Curves
    ax1 = axes[0]
    if train_losses:
        ax1.plot(train_steps, train_losses, label="Training Loss", color="#2b5c8f", alpha=0.7, linewidth=1.5)
    if eval_losses:
        eval_step_indices = np.linspace(train_steps[0] if train_steps else 0, train_steps[-1] if train_steps else len(eval_losses), len(eval_losses))
        ax1.plot(eval_step_indices, eval_losses, label="Validation Loss", color="#d95f02", marker="o", linewidth=2.0)
    ax1.set_title("Loss Progression", fontweight="semibold")
    ax1.set_xlabel("Optimization Steps")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Plot 2: Evaluation Metrics
    ax2 = axes[1]
    if eval_macro_f1s:
        ax2.plot(range(1, len(eval_macro_f1s) + 1), eval_macro_f1s, label="Validation Macro F1", color="#1b9e77", marker="s", linewidth=2.0)
    if eval_accuracies:
        ax2.plot(range(1, len(eval_accuracies) + 1), eval_accuracies, label="Validation Accuracy", color="#7570b3", marker="^", linewidth=2.0)
    ax2.set_title("Validation Metric Trajectory", fontweight="semibold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim([0.75, 1.0])
    ax2.legend(frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves plot to: %s", out_path)
    return fig


def generate_transformer_error_report(
    errors_df: pd.DataFrame,
    stats: dict[str, Any],
    output_path: Path | str,
    top_examples: int = 10,
) -> str:
    """Generate Markdown report detailing Transformer error analysis.

    Args:
        errors_df: DataFrame of error samples.
        stats: Statistics dictionary.
        output_path: Output markdown filepath.
        top_examples: Number of example cases to render per error category.

    Returns:
        Markdown report content as string.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fp_samples = errors_df[errors_df["error_type"] == "False Positive"].sort_values("confidence", ascending=False).head(top_examples)
    fn_samples = errors_df[errors_df["error_type"] == "False Negative"].sort_values("confidence", ascending=False).head(top_examples)
    recovered_samples = errors_df[errors_df["transformer_won"]].head(top_examples) if "transformer_won" in errors_df.columns else pd.DataFrame()

    lines = [
        "# Transformer Error Analysis & Diagnostic Report",
        "",
        "**Model:** DistilBERT (`distilbert-base-uncased`)  ",
        "**Task:** Disaster Informativeness Classification (`informative` vs `not_informative`)  ",
        f"**Total Test Errors:** {stats['total_errors']:,} / {stats['total_samples']:,} ({stats['error_rate'] * 100:.2f}%)  ",
        f"**False Positives (FP):** {stats['false_positives']:,} ({stats['false_positives'] / max(1, stats['total_errors']) * 100:.1f}%)  ",
        f"**False Negatives (FN):** {stats['false_negatives']:,} ({stats['false_negatives'] / max(1, stats['total_errors']) * 100:.1f}%)  ",
        f"**High-Confidence Errors (P >= 0.85):** {stats['high_confidence_errors']:,}  ",
        "",
        "---",
        "",
        "## 1. Qualitative Failure Mode Breakdown",
        "",
        "### 1.1 False Positives (Predicted `informative`, Actual `not_informative`):",
        "False positives typically occur when users use vivid disaster metaphors, express prayers/condolences, or discuss news headlines without sharing primary on-the-ground situational updates.",
        "",
        "| ID | Event | Predicted Prob | Processed Text |",
        "|---|---|---|---|",
    ]

    for _, row in fp_samples.iterrows():
        text_snip = str(row.get("text_processed", ""))[:120].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{row.get('id', 'N/A')}` | {row.get('event', 'N/A')} | {row.get('y_prob', 0.0):.4f} | {text_snip} |")

    lines.extend([
        "",
        "### 1.2 False Negatives (Predicted `not_informative`, Actual `informative`):",
        "False negatives commonly feature implicit situational reporting (e.g., local road names, subtle utility outage updates, or dialect-specific phrasing) where explicit disaster keywords are omitted.",
        "",
        "| ID | Event | Predicted Prob | Processed Text |",
        "|---|---|---|---|",
    ])

    for _, row in fn_samples.iterrows():
        text_snip = str(row.get("text_processed", ""))[:120].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{row.get('id', 'N/A')}` | {row.get('event', 'N/A')} | {row.get('y_prob', 0.0):.4f} | {text_snip} |")

    if not recovered_samples.empty:
        lines.extend([
            "",
            "### 1.3 Examples Recovered by Transformer (Transformer Correct, Baseline Failed):",
            "Cases where self-attention successfully disambiguated linguistic context that confounded the classical bag-of-words baseline:",
            "",
            "| ID | Event | True Label | Processed Text |",
            "|---|---|---|---|",
        ])
        for _, row in recovered_samples.iterrows():
            text_snip = str(row.get("text_processed", ""))[:120].replace("|", "\\|").replace("\n", " ")
            label_str = "informative" if row.get("y_true") == 1 else "not_informative"
            lines.append(f"| `{row.get('id', 'N/A')}` | {row.get('event', 'N/A')} | `{label_str}` | {text_snip} |")

    report_content = "\n".join(lines) + "\n"
    out_path.write_text(report_content, encoding="utf-8")
    logger.info("Saved Transformer error analysis report to: %s", out_path)
    return report_content
