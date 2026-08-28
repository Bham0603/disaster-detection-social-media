"""Error Analysis for Humanitarian Classification Models.

Generates CSVs of misclassified examples and an aggregate Markdown report.
"""
from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any, Sequence

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

def analyze_humanitarian_errors(
    df_test: pd.DataFrame,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[np.ndarray],
    target_names: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    logger.info("Analyzing humanitarian classification errors...")
    
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    
    errors_mask = y_t != y_p
    errors_idx = np.where(errors_mask)[0]
    
    df_errors = df_test.iloc[errors_idx].copy()
    
    df_errors["true_class"] = [target_names[i] for i in y_t[errors_idx]]
    df_errors["pred_class"] = [target_names[i] for i in y_p[errors_idx]]
    
    # Extract prediction confidence
    if y_prob is not None and len(y_prob) > 0:
        confidences = [y_prob[i][y_p[i]] for i in errors_idx]
        df_errors["confidence"] = confidences
    else:
        df_errors["confidence"] = 0.0

    # Ensure required columns are present in output
    out_cols = ["tweet_id", "text", "text_processed", "true_class", "pred_class", "confidence"]
    if "event_name" in df_errors.columns:
        out_cols.append("event_name")
        
    for col in out_cols:
        if col not in df_errors.columns:
            df_errors[col] = "N/A"
            
    df_errors = df_errors[out_cols]
    
    stats = {
        "total_test_samples": len(y_t),
        "total_errors": len(df_errors),
        "error_rate": len(df_errors) / len(y_t) if len(y_t) > 0 else 0,
        "high_confidence_errors": len(df_errors[df_errors["confidence"] > 0.9]),
    }
    
    logger.info("Total Errors: %d (%.2f%%)", stats["total_errors"], stats["error_rate"] * 100)
    
    return df_errors, stats

def generate_humanitarian_error_report(
    errors_df: pd.DataFrame,
    stats: dict[str, Any],
    output_path: Path | str,
) -> None:
    lines = [
        "# Humanitarian Classification Error Analysis",
        "",
        "## Summary",
        f"- **Total Test Samples:** {stats['total_test_samples']:,}",
        f"- **Total Errors:** {stats['total_errors']:,} ({stats['error_rate']*100:.2f}%)",
        f"- **High Confidence Errors (>90%):** {stats['high_confidence_errors']:,}",
        "",
        "## Most Common Confusions",
        "| True Class | Predicted Class | Count |",
        "|---|---|---|",
    ]
    
    confusion_counts = errors_df.groupby(["true_class", "pred_class"]).size().reset_index(name="count")
    confusion_counts = confusion_counts.sort_values("count", ascending=False).head(10)
    
    for _, row in confusion_counts.iterrows():
        lines.append(f"| `{row['true_class']}` | `{row['pred_class']}` | {row['count']} |")
        
    lines.extend([
        "",
        "## Selected Examples (High Confidence Errors)",
        "| ID | True Class | Predicted Class | Confidence | Text |",
        "|---|---|---|---|---|",
    ])
    
    high_conf = errors_df[errors_df["confidence"] > 0.9].head(10)
    if high_conf.empty:
        high_conf = errors_df.head(10)
        
    for _, row in high_conf.iterrows():
        text = str(row['text_processed']).replace('\n', ' ').replace('|', 'I')
        if len(text) > 100:
            text = text[:100] + "..."
        lines.append(f"| {row['tweet_id']} | `{row['true_class']}` | `{row['pred_class']}` | {row['confidence']:.4f} | {text} |")
        
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")
