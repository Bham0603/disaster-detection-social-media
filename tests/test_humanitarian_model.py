"""Tests for Humanitarian Model Architecture."""

import pytest
from src.models.train_humanitarian_transformer import build_model
import torch

def test_humanitarian_build_model():
    id2label = {i: f"class{i}" for i in range(11)}
    label2id = {f"class{i}": i for i in range(11)}
    
    # We use a tiny model for fast testing
    model = build_model(
        model_name_or_path="google/bert_uncased_L-2_H-128_A-2",
        num_labels=11,
        id2label=id2label,
        label2id=label2id
    )
    
    assert model.config.num_labels == 11
    assert model.config.id2label[0] == "class0"
    
    # Check forward pass shape
    dummy_input = torch.randint(0, 100, (2, 8))
    outputs = model(input_ids=dummy_input)
    assert outputs.logits.shape == (2, 11)
