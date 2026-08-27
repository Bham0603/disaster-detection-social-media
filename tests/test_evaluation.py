"""Unit tests for evaluation metrics, confusion matrix plotting, and error analysis.

Tests:
- Precision, recall, F1, and accuracy computations
- Confusion matrix calculation and visualization
- False Positive / False Negative error case extraction
- Top predictive feature extraction from linear models

Usage:
    pytest tests/test_evaluation.py -v
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.evaluation.classification_metrics import (
    compute_classification_metrics,
    format_metrics_summary,
    plot_confusion_matrix,
)
from src.evaluation.error_analysis import extract_error_cases, extract_top_features


class TestClassificationMetrics:
    """Tests for classification metrics computation."""

    def test_perfect_predictions(self):
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 1, 0])
        metrics = compute_classification_metrics(y_true, y_pred, target_names=["not_inf", "inf"])

        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] == 1.0
        assert metrics["weighted_f1"] == 1.0
        assert metrics["per_class"]["inf"]["f1"] == 1.0
        assert metrics["per_class"]["not_inf"]["f1"] == 1.0
        assert metrics["total_samples"] == 6

    def test_imperfect_predictions(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])  # 1 TN, 1 FP, 1 FN, 1 TP
        metrics = compute_classification_metrics(y_true, y_pred, target_names=["not_inf", "inf"])

        assert metrics["accuracy"] == 0.5
        assert metrics["macro_f1"] == 0.5
        assert metrics["confusion_matrix"].shape == (2, 2)
        assert np.array_equal(metrics["confusion_matrix"], np.array([[1, 1], [1, 1]]))

    def test_format_metrics_summary(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        metrics = compute_classification_metrics(y_true, y_pred, target_names=["not_inf", "inf"])
        summary = format_metrics_summary(metrics, model_name="Test Model")
        assert "TEST MODEL" in summary
        assert "Accuracy:           1.0000" in summary

    def test_plot_confusion_matrix(self, tmp_path: Path):
        cm = np.array([[10, 2], [3, 15]])
        out_fig = tmp_path / "cm_test.png"
        fig = plot_confusion_matrix(
            cm,
            class_names=["Class 0", "Class 1"],
            title="Test CM",
            output_path=out_fig,
        )
        assert out_fig.is_file()
        assert fig is not None


class TestErrorAnalysis:
    """Tests for error analysis and feature interpretability."""

    def test_extract_error_cases(self):
        df_test = pd.DataFrame({
            "id": ["1", "2", "3", "4"],
            "event": ["e1", "e1", "e2", "e2"],
            "text_raw": ["raw1", "raw2", "raw3", "raw4"],
            "text_processed": ["proc1", "proc2", "proc3", "proc4"],
        })
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([1, 1, 0, 0])  # Row 0 is FP, Row 3 is FN
        y_prob = np.array([0.9, 0.8, 0.2, 0.1])

        errors_df = extract_error_cases(
            df_test,
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            target_names=["not_informative", "informative"],
        )

        assert len(errors_df) == 2
        assert set(errors_df["error_type"]) == {"False Positive", "False Negative"}
        assert errors_df.iloc[0]["id"] in ["1", "4"]

    def test_extract_top_features(self):
        class MockVectorizer:
            def get_feature_names_out(self):
                return np.array(["flood", "rescue", "movie", "breakfast"])

        class MockModel:
            coef_ = np.array([[2.5, 1.8, -2.1, -1.5]])

        features = extract_top_features(
            vectorizer=MockVectorizer(),
            model=MockModel(),
            top_n=2,
            target_names=["not_informative", "informative"],
        )

        assert "informative" in features
        assert "not_informative" in features
        # Most positive -> flood, rescue
        assert features["informative"][0][0] == "flood"
        assert features["informative"][1][0] == "rescue"
        # Most negative -> movie, breakfast
        assert features["not_informative"][0][0] == "movie"
        assert features["not_informative"][1][0] == "breakfast"
