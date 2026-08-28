"""Unit tests for Transformer Model Construction and Inference.

Tests:
- Model instantiation with classification heads
- Forward pass output tensor shapes
- Evaluation metric callback computations
- predict_transformer inference utility

Usage:
    pytest tests/test_transformer_model.py -v
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.features.tokenization import load_tokenizer
from src.models.train_transformer import (
    build_model,
    compute_eval_metrics,
    predict_transformer,
)


class MockEvalPrediction:
    """Mock container mimicking Hugging Face EvalPrediction."""

    def __init__(self, predictions: np.ndarray, label_ids: np.ndarray) -> None:
        self.predictions = predictions
        self.label_ids = label_ids


class TestTransformerModel:
    """Tests for model building and evaluation functions."""

    def test_build_model_architecture(self):
        model = build_model(
            model_name_or_path="distilbert-base-uncased",
            num_labels=2,
            id2label={0: "not_informative", 1: "informative"},
            label2id={"not_informative": 0, "informative": 1},
        )

        assert model.num_labels == 2
        assert model.config.id2label[1] == "informative"
        assert model.config.label2id["not_informative"] == 0

    def test_model_forward_pass_logits(self):
        model = build_model("distilbert-base-uncased", num_labels=2)
        model.eval()

        input_ids = torch.randint(0, 1000, (2, 16))
        attention_mask = torch.ones((2, 16), dtype=torch.long)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert hasattr(outputs, "logits")
        assert outputs.logits.shape == (2, 2)

    def test_compute_eval_metrics(self):
        logits = np.array([[2.5, -1.2], [-0.5, 1.8], [3.0, 0.1], [-1.0, 2.0]])
        labels = np.array([0, 1, 0, 1])

        eval_pred = MockEvalPrediction(predictions=logits, label_ids=labels)
        metrics = compute_eval_metrics(eval_pred)

        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] == 1.0
        assert metrics["macro_precision"] == 1.0
        assert metrics["macro_recall"] == 1.0
        assert metrics["roc_auc"] == 1.0

    def test_predict_transformer_inference(self):
        tokenizer = load_tokenizer("distilbert-base-uncased")
        model = build_model("distilbert-base-uncased", num_labels=2)
        texts = ["Flash flood warning in city center", "Lovely breakfast today"]

        preds, probs = predict_transformer(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            device="cpu",
            max_length=16,
            batch_size=2,
        )

        assert preds.shape == (2,)
        assert probs.shape == (2,)
        assert set(preds).issubset({0, 1})
        assert (probs >= 0.0).all() and (probs <= 1.0).all()
