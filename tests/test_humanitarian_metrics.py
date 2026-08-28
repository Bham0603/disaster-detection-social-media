"""Tests for Humanitarian metrics module."""

import numpy as np
import pytest
from src.evaluation.humanitarian_metrics import evaluate_humanitarian_predictions

def test_humanitarian_metrics():
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 1, 2]
    
    target_names = ["class0", "class1", "class2"]
    
    metrics = evaluate_humanitarian_predictions(y_true, y_pred, target_names)
    
    assert metrics["accuracy"] == 5 / 6
    assert metrics["macro_f1"] > 0
    assert metrics["weighted_f1"] > 0
    assert len(metrics["per_class"]) == 3
    assert "class0" in metrics["per_class"]
