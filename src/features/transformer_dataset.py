"""PyTorch and Hugging Face Dataset Pipeline for Transformer Models.

Converts tokenized crisis texts and labels into memory-efficient datasets
suitable for training and evaluating Transformer architectures with PyTorch and Hugging Face Trainer.

Usage:
    from src.features.transformer_dataset import build_transformer_datasets
    train_ds, dev_ds, test_ds = build_transformer_datasets(splits, tokenizer, max_length=128)
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from src.features.load_ml_data import DatasetSplits

logger = logging.getLogger(__name__)


class CrisisTorchDataset(Dataset):
    """Memory-efficient PyTorch Dataset for Transformer sequence classification."""

    def __init__(
        self,
        encodings: dict[str, Sequence[Any] | torch.Tensor],
        labels: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Initialize the CrisisTorchDataset.

        Args:
            encodings: Dictionary containing 'input_ids' and 'attention_mask' sequences or tensors.
            labels: Optional integer label sequence or tensor.
        """
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.token_type_ids = encodings.get("token_type_ids")
        self.labels = labels

    def __len__(self) -> int:
        """Return total number of samples in the dataset."""
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Fetch a single sample dictionary formatted for PyTorch models.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with 'input_ids', 'attention_mask', (optional 'token_type_ids'), and 'labels'.
        """
        item: dict[str, torch.Tensor] = {}

        # Convert to tensor if not already a tensor
        if isinstance(self.input_ids[idx], torch.Tensor):
            item["input_ids"] = self.input_ids[idx]
        else:
            item["input_ids"] = torch.tensor(self.input_ids[idx], dtype=torch.long)

        if isinstance(self.attention_mask[idx], torch.Tensor):
            item["attention_mask"] = self.attention_mask[idx]
        else:
            item["attention_mask"] = torch.tensor(self.attention_mask[idx], dtype=torch.long)

        if self.token_type_ids is not None:
            if isinstance(self.token_type_ids[idx], torch.Tensor):
                item["token_type_ids"] = self.token_type_ids[idx]
            else:
                item["token_type_ids"] = torch.tensor(self.token_type_ids[idx], dtype=torch.long)

        if self.labels is not None:
            if isinstance(self.labels[idx], torch.Tensor):
                item["labels"] = self.labels[idx]
            else:
                item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        return item


def build_transformer_datasets(
    splits: DatasetSplits,
    tokenizer: Any,
    max_length: int = 128,
) -> tuple[CrisisTorchDataset, CrisisTorchDataset, CrisisTorchDataset]:
    """Tokenize dataset splits and construct PyTorch CrisisTorchDataset objects.

    Args:
        splits: DatasetSplits containing train, dev, and test data.
        tokenizer: Pretrained Hugging Face tokenizer instance.
        max_length: Maximum sequence length in tokens.

    Returns:
        Tuple of (train_dataset, dev_dataset, test_dataset).
    """
    logger.info("Tokenizing training split (%d samples, max_length=%d)...", len(splits.X_train), max_length)
    train_enc = tokenizer(
        list(splits.X_train),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors=None,
    )
    train_ds = CrisisTorchDataset(train_enc, labels=splits.y_train)

    logger.info("Tokenizing validation (dev) split (%d samples)...", len(splits.X_dev))
    dev_enc = tokenizer(
        list(splits.X_dev),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors=None,
    )
    dev_ds = CrisisTorchDataset(dev_enc, labels=splits.y_dev)

    logger.info("Tokenizing test split (%d samples)...", len(splits.X_test))
    test_enc = tokenizer(
        list(splits.X_test),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors=None,
    )
    test_ds = CrisisTorchDataset(test_enc, labels=splits.y_test)

    logger.info(
        "Transformer datasets successfully built: Train=%d, Dev=%d, Test=%d",
        len(train_ds),
        len(dev_ds),
        len(test_ds),
    )
    return train_ds, dev_ds, test_ds
