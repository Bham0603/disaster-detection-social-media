"""Tests for image evaluation metrics."""

from src.evaluation.image_metrics import compute_metrics
import numpy as np

def test_compute_metrics():
    # Dummy predictions
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 0, 2]) # one error: class 1 predicted as 0
    
    classes = ['little_or_no_damage', 'mild_damage', 'severe_damage']
    
    metrics = compute_metrics(y_true, y_pred, classes=classes)
    
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "per_class" in metrics
    
    # Accuracy should be 5/6
    assert abs(metrics["accuracy"] - (5/6)) < 1e-4
    
    # Class 1 recall should be 1/2
    assert abs(metrics["per_class"]["mild_damage"]["recall"] - 0.5) < 1e-4
