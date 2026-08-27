"""Logistic Regression Model Training for Disaster Detection.

Trains an L2-regularized Logistic Regression classifier on sparse TF-IDF
representations for binary disaster informativeness classification.

Usage:
    from src.models.train_logistic_regression import train_logistic_regression, save_model

    model = train_logistic_regression(X_train_vec, y_train, config={"C": 1.0})
    save_model(model, "outputs/models/logistic_regression.joblib")
"""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def train_logistic_regression(
    X_train: csr_matrix,
    y_train: np.ndarray,
    config: dict[str, Any] | None = None,
) -> LogisticRegression:
    """Train a Logistic Regression classifier on training features.

    Args:
        X_train: Sparse TF-IDF feature matrix of shape (n_samples, n_features).
        y_train: Integer array of ground-truth training labels (n_samples,).
        config: Optional configuration dictionary with hyperparameters.

    Returns:
        Fitted LogisticRegression model instance.
    """
    cfg = config or {}
    lr_cfg = cfg.get("logistic_regression", cfg)

    c_param = lr_cfg.get("C", 1.0)
    penalty = lr_cfg.get("penalty", "l2")
    solver = lr_cfg.get("solver", "lbfgs")
    max_iter = lr_cfg.get("max_iter", 1000)
    class_weight = lr_cfg.get("class_weight", "balanced")
    random_state = lr_cfg.get("random_state", 42)

    logger.info(
        "Training Logistic Regression (C=%.2f, solver=%s, class_weight=%s, max_iter=%d)...",
        c_param,
        solver,
        class_weight,
        max_iter,
    )

    model = LogisticRegression(
        C=c_param,
        solver=solver,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    logger.info(
        "Logistic Regression training complete in %.2f seconds (iterations=%d).",
        elapsed,
        model.n_iter_[0],
    )
    return model


def save_model(model: Any, output_path: str | Path) -> None:
    """Save model artifact to disk using joblib.

    Args:
        model: Trained scikit-learn estimator.
        output_path: Target path for serialization.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model artifact -> %s", path)


def load_model(input_path: str | Path) -> Any:
    """Load serialized model artifact from disk.

    Args:
        input_path: Path to the serialized joblib file.

    Returns:
        Loaded estimator object.
    """
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    model = joblib.load(path)
    logger.info("Loaded model artifact from %s", path)
    return model
