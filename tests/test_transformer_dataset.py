"""Unit tests for Transformer Dataset Pipeline.

Tests:
- CrisisTorchDataset indexing, tensor shapes, and dictionary keys
- Label alignment and tensor types
- build_transformer_datasets splitting and collation

Usage:
    pytest tests/test_transformer_dataset.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.features.load_ml_data import DatasetSplits
from src.features.tokenization import load_tokenizer
from src.features.transformer_dataset import CrisisTorchDataset, build_transformer_datasets


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer("distilbert-base-uncased")


class TestCrisisTorchDataset:
    """Tests for CrisisTorchDataset class."""

    def test_dataset_item_format(self):
        encodings = {
            "input_ids": [[101, 2054, 102], [101, 1037, 102]],
            "attention_mask": [[1, 1, 1], [1, 1, 1]],
        }
        labels = [1, 0]
        ds = CrisisTorchDataset(encodings, labels=labels)

        assert len(ds) == 2
        item0 = ds[0]
        assert "input_ids" in item0
        assert "attention_mask" in item0
        assert "labels" in item0
        assert isinstance(item0["input_ids"], torch.Tensor)
        assert isinstance(item0["attention_mask"], torch.Tensor)
        assert isinstance(item0["labels"], torch.Tensor)
        assert item0["labels"].item() == 1

    def test_build_transformer_datasets_with_mock(self, tokenizer):
        splits = DatasetSplits(
            X_train=["flood in Houston", "emergency rescue"],
            y_train=np.array([1, 1]),
            X_dev=["sunny day"],
            y_dev=np.array([0]),
            X_test=["evacuation warning"],
            y_test=np.array([1]),
            df_train=pd.DataFrame({"text_processed": ["flood in Houston", "emergency rescue"], "class_label": ["informative", "informative"]}),
            df_dev=pd.DataFrame({"text_processed": ["sunny day"], "class_label": ["not_informative"]}),
            df_test=pd.DataFrame({"text_processed": ["evacuation warning"], "class_label": ["informative"]}),
            target_names=["not_informative", "informative"],
            label_mapping={"not_informative": 0, "informative": 1},
            task="informativeness",
        )

        train_ds, dev_ds, test_ds = build_transformer_datasets(splits, tokenizer, max_length=16)

        assert len(train_ds) == 2
        assert len(dev_ds) == 1
        assert len(test_ds) == 1

        sample = train_ds[0]
        assert sample["input_ids"].shape == (16,)
        assert sample["attention_mask"].shape == (16,)
