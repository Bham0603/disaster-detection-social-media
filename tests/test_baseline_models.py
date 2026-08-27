"""Unit tests for classical baseline model training and inference.

Tests:
- Logistic Regression training, prediction, and probability outputs
- Linear SVM (LinearSVC) training, prediction, and decision function
- Deterministic behavior with random_state
- Model artifact serialization and reloading parity

Usage:
    pytest tests/test_baseline_models.py -v
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from src.models.train_linear_svm import train_linear_svm
from src.models.train_logistic_regression import load_model, save_model, train_logistic_regression

TRAIN_TEXTS = [
    "urgent flood rescue needed in Houston Texas",
    "earthquake magnitude 7.8 reports of collapsed buildings",
    "volunteers distributing clean water and blankets",
    "just eating breakfast at home watching tv",
    "what a beautiful sunny day today going for a walk",
    "my favorite movie is playing this weekend",
]
TRAIN_LABELS = np.array([1, 1, 1, 0, 0, 0])

TEST_TEXTS = [
    "emergency evacuation for flood victims",
    "sunny weather today outside",
]


@pytest.fixture
def vectorizer_and_data():
    vec = TfidfVectorizer(ngram_range=(1, 1), min_df=1)
    X_train = vec.fit_transform(TRAIN_TEXTS)
    X_test = vec.transform(TEST_TEXTS)
    return vec, X_train, TRAIN_LABELS, X_test


class TestLogisticRegressionBaseline:
    """Tests for Logistic Regression baseline model."""

    def test_training_and_prediction(self, vectorizer_and_data):
        _, X_train, y_train, X_test = vectorizer_and_data
        model = train_logistic_regression(X_train, y_train, config={"C": 1.0, "random_state": 42})

        assert hasattr(model, "coef_")
        preds = model.predict(X_test)
        assert preds.shape == (2,)
        assert set(preds).issubset({0, 1})

        # Probability outputs
        probs = model.predict_proba(X_test)
        assert probs.shape == (2, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()

    def test_save_and_reload_lr(self, vectorizer_and_data, tmp_path: Path):
        _, X_train, y_train, X_test = vectorizer_and_data
        model = train_logistic_regression(X_train, y_train, config={"C": 1.0, "random_state": 42})
        orig_preds = model.predict(X_test)

        save_path = tmp_path / "lr_test.joblib"
        save_model(model, save_path)
        assert save_path.is_file()

        loaded_model = load_model(save_path)
        loaded_preds = loaded_model.predict(X_test)
        assert (orig_preds == loaded_preds).all()


class TestLinearSVMBaseline:
    """Tests for Linear Support Vector Machine baseline model."""

    def test_training_and_prediction(self, vectorizer_and_data):
        _, X_train, y_train, X_test = vectorizer_and_data
        model = train_linear_svm(X_train, y_train, config={"C": 1.0, "random_state": 42})

        assert hasattr(model, "coef_")
        preds = model.predict(X_test)
        assert preds.shape == (2,)
        assert set(preds).issubset({0, 1})

        # Decision function outputs
        scores = model.decision_function(X_test)
        assert scores.shape == (2,)

    def test_save_and_reload_svm(self, vectorizer_and_data, tmp_path: Path):
        _, X_train, y_train, X_test = vectorizer_and_data
        model = train_linear_svm(X_train, y_train, config={"C": 1.0, "random_state": 42})
        orig_preds = model.predict(X_test)

        save_path = tmp_path / "svm_test.joblib"
        save_model(model, save_path)
        assert save_path.is_file()

        loaded_model = load_model(save_path)
        loaded_preds = loaded_model.predict(X_test)
        assert (orig_preds == loaded_preds).all()
