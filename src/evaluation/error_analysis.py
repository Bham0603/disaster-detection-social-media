"""Error Analysis and Feature Interpretability for Classical Baselines.

Identifies, extracts, and summarizes False Positives and False Negatives from
test predictions. Extracts most informative TF-IDF n-gram features from model weights.

Usage:
    from src.evaluation.error_analysis import (
        extract_error_cases,
        extract_top_features,
        generate_error_analysis_report,
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def extract_error_cases(
    df_test: pd.DataFrame,
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float] | None = None,
    target_names: Sequence[str] = ("not_informative", "informative"),
) -> pd.DataFrame:
    """Extract all misclassified test cases with metadata and confidence scores.

    Args:
        df_test: Test partition DataFrame containing metadata and raw/processed text.
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        y_prob: Optional predicted probabilities or decision scores for positive class.
        target_names: Class label names corresponding to indices 0 and 1.

    Returns:
        DataFrame containing misclassified instances sorted by prediction confidence.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    error_mask = y_t != y_p
    errors_df = df_test[error_mask].copy().reset_index(drop=True)

    errors_df["true_class_id"] = y_t[error_mask]
    errors_df["pred_class_id"] = y_p[error_mask]
    errors_df["true_label_name"] = [target_names[i] for i in y_t[error_mask]]
    errors_df["pred_label_name"] = [target_names[i] for i in y_p[error_mask]]

    # Error type: FP (predicted 1, true 0) or FN (predicted 0, true 1)
    errors_df["error_type"] = np.where(
        (errors_df["true_class_id"] == 0) & (errors_df["pred_class_id"] == 1),
        "False Positive",
        "False Negative",
    )

    if y_prob is not None:
        prob_arr = np.asarray(y_prob)
        if prob_arr.ndim == 2 and prob_arr.shape[1] == 2:
            prob_arr = prob_arr[:, 1]
        errors_df["pred_prob_informative"] = prob_arr[error_mask]
        # Confidence: for FP, higher prob = higher error confidence; for FN, lower prob = higher error confidence
        errors_df["error_severity"] = np.where(
            errors_df["error_type"] == "False Positive",
            errors_df["pred_prob_informative"],
            1.0 - errors_df["pred_prob_informative"],
        )
        errors_df = errors_df.sort_values(by="error_severity", ascending=False)

    return errors_df


def extract_top_features(
    vectorizer: Any,
    model: Any,
    top_n: int = 30,
    target_names: Sequence[str] = ("not_informative", "informative"),
) -> dict[str, list[tuple[str, float]]]:
    """Extract the strongest positive and negative TF-IDF feature coefficients.

    For binary linear models:
    - Positive weights ($w > 0$) predict target_names[1] ("informative").
    - Negative weights ($w < 0$) predict target_names[0] ("not_informative").

    Args:
        vectorizer: Fitted TfidfVectorizer or TfidfFeatureExtractor.
        model: Fitted LogisticRegression or LinearSVC model.
        top_n: Number of top features to return per class.
        target_names: Binary class names.

    Returns:
        Dictionary mapping class names to lists of (feature_name, coefficient_weight).
    """
    raw_vec = getattr(vectorizer, "vectorizer", vectorizer)
    feature_names = raw_vec.get_feature_names_out()

    if not hasattr(model, "coef_"):
        raise ValueError("Model does not expose linear coefficients 'coef_'.")

    coefs = model.coef_[0]  # Shape: (n_features,)

    # Sort indices by coefficient value
    sorted_indices = np.argsort(coefs)

    top_negative_idx = sorted_indices[:top_n]  # Most negative -> not_informative
    top_positive_idx = sorted_indices[::-1][:top_n]  # Most positive -> informative

    neg_features = [(feature_names[i], float(coefs[i])) for i in top_negative_idx]
    pos_features = [(feature_names[i], float(coefs[i])) for i in top_positive_idx]

    return {
        target_names[0]: neg_features,
        target_names[1]: pos_features,
    }


def generate_error_analysis_report(
    errors_df: pd.DataFrame,
    top_features: dict[str, list[tuple[str, float]]],
    model_name: str,
    output_report_path: str | Path | None = None,
    output_csv_path: str | Path | None = None,
    top_n_examples: int = 10,
) -> str:
    """Generate a structured Markdown report summarizing error patterns and features.

    Args:
        errors_df: DataFrame of extracted error cases.
        top_features: Dictionary of top positive and negative features.
        model_name: Name of evaluated baseline model.
        output_report_path: Path to save markdown report.
        output_csv_path: Path to save CSV error table.
        top_n_examples: Number of example cases to render per error category.

    Returns:
        Generated Markdown report string.
    """
    total_errors = len(errors_df)
    fp_df = errors_df[errors_df["error_type"] == "False Positive"]
    fn_df = errors_df[errors_df["error_type"] == "False Negative"]

    lines = [
        f"# Error Analysis & Interpretability Report — {model_name}",
        "",
        f"**Model:** {model_name}  ",
        f"**Total Test Errors:** {total_errors:,}  ",
        f"**False Positives (FP):** {len(fp_df):,} ({len(fp_df)/total_errors*100:.1f}%)  ",
        f"**False Negatives (FN):** {len(fn_df):,} ({len(fn_df)/total_errors*100:.1f}%)  ",
        "",
        "---",
        "",
        "## 1. Top Informative Features (Model Weights)",
        "",
        "### Top Predictive Features for `informative` (Positive Coefficients):",
        "| Rank | Feature N-gram | Coefficient Weight | Linguistic Interpretation |",
        "|---|---|---|---|",
    ]

    for rank, (feat, w) in enumerate(top_features.get("informative", []), 1):
        lines.append(f"| {rank} | `{feat}` | {w:+.4f} | Urgent disaster signal / entity |")

    lines.extend([
        "",
        "### Top Predictive Features for `not_informative` (Negative Coefficients):",
        "| Rank | Feature N-gram | Coefficient Weight | Linguistic Interpretation |",
        "|---|---|---|---|",
    ])

    for rank, (feat, w) in enumerate(top_features.get("not_informative", []), 1):
        lines.append(f"| {rank} | `{feat}` | {w:+.4f} | Non-crisis / casual conversational marker |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Qualitative Error Case Breakdown",
        "",
        "### 2.1 False Positives (Predicted `informative`, Ground Truth `not_informative`)",
        "> **Pattern:** Posts containing disaster keywords, prayers, or weather references that do not convey actionable situational awareness or factual reports.",
        "",
    ])

    for i, (_, row) in enumerate(fp_df.head(top_n_examples).iterrows(), 1):
        prob_str = f" (Confidence: {row.get('pred_prob_informative', 0.0):.3f})" if "pred_prob_informative" in row else ""
        lines.extend([
            f"**FP Case {i}:** [Event: `{row['event']}` | ID: `{row['id']}`]{prob_str}",
            f"- **Raw Text:** *\"{row['text_raw']}\"*",
            f"- **Processed Text:** *\"{row['text_processed']}\"*",
            f"- **Ground Truth:** `{row['true_label_name']}` | **Predicted:** `{row['pred_label_name']}`",
            "",
        ])

    lines.extend([
        "### 2.2 False Negatives (Predicted `not_informative`, Ground Truth `informative`)",
        "> **Pattern:** Genuine disaster updates using subtle phrasing, implicit damage descriptions, or missing explicit high-weight disaster keywords.",
        "",
    ])

    for i, (_, row) in enumerate(fn_df.head(top_n_examples).iterrows(), 1):
        prob_str = f" (Confidence: {row.get('pred_prob_informative', 0.0):.3f})" if "pred_prob_informative" in row else ""
        lines.extend([
            f"**FN Case {i}:** [Event: `{row['event']}` | ID: `{row['id']}`]{prob_str}",
            f"- **Raw Text:** *\"{row['text_raw']}\"*",
            f"- **Processed Text:** *\"{row['text_processed']}\"*",
            f"- **Ground Truth:** `{row['true_label_name']}` | **Predicted:** `{row['pred_label_name']}`",
            "",
        ])

    report_text = "\n".join(lines)

    if output_csv_path:
        csv_p = Path(output_csv_path)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        errors_df.to_csv(csv_p, index=False, encoding="utf-8")
        logger.info("Saved error analysis CSV -> %s", csv_p)

    if output_report_path:
        rep_p = Path(output_report_path)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        with open(rep_p, "w", encoding="utf-8") as f:
            f.write(report_text)
        logger.info("Saved error analysis report -> %s", rep_p)

    return report_text
