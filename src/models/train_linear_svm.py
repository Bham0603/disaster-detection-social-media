"""Linear Support Vector Machine (LinearSVC) Training Module.

Trains an L2-regularized Linear Support Vector Machine on sparse TF-IDF
representations for binary disaster informativeness classification.

Usage:
    from src.models.train_linear_svm import train_linear_svm, save_model

    model = train_linear_svm(X_train_vec, y_train, config={"C": 1.0})
    save_model(model, "outputs/models/linear_svm.joblib")
"""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)


def train_linear_svm(
    X_train: csr_matrix,
    y_train: np.ndarray,
    config: dict[str, Any] | None = None,
) -> LinearSVC:
    """Train a Linear Support Vector Machine (LinearSVC) on training features.

    Args:
        X_train: Sparse TF-IDF feature matrix of shape (n_samples, n_features).
        y_train: Integer array of ground-truth training labels (n_samples,).
        config: Optional configuration dictionary with hyperparameters.

    Returns:
        Fitted LinearSVC model instance.
    """
    cfg = config or {}
    svm_cfg = cfg.get("linear_svm", cfg)

    c_param = svm_cfg.get("C", 1.0)
    penalty = svm_cfg.get("penalty", "l2")
    loss = svm_cfg.get("loss", "squared_hinge")
    max_iter = svm_cfg.get("max_iter", 2000)
    class_weight = svm_cfg.get("class_weight", "balanced")
    random_state = svm_cfg.get("random_state", 42)

    logger.info(
        "Training Linear SVM (C=%.2f, loss=%s, class_weight=%s, max_iter=%d)...",
        c_param,
        loss,
        class_weight,
        max_iter,
    )

    model = LinearSVC(
        C=c_param,
        penalty=penalty,
        loss=loss,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
        dual="auto",
    )

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    logger.info(
        "Linear SVM training complete in %.2f seconds (iterations=%d).",
        elapsed,
        model.n_iter_,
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
