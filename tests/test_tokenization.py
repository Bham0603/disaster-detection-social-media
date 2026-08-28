"""Unit tests for Tokenization module.

Tests:
- Tokenizer loading and initialization
- Batch tokenization with padding and truncation
- Subword sequence length distribution statistics

Usage:
    pytest tests/test_tokenization.py -v
"""

from __future__ import annotations

import pytest

from src.features.tokenization import (
    analyze_token_length_distribution,
    load_tokenizer,
    tokenize_texts,
)


@pytest.fixture(scope="module")
def tokenizer():
    """Load a lightweight tokenizer instance for unit tests."""
    return load_tokenizer("distilbert-base-uncased")


class TestTokenizationModule:
    """Tests for tokenization utilities."""

    def test_load_tokenizer_properties(self, tokenizer):
        assert tokenizer is not None
        assert hasattr(tokenizer, "vocab_size")
        assert tokenizer.vocab_size > 10000

    def test_tokenize_texts_shapes_and_keys(self, tokenizer):
        texts = [
            "Severe flood warning issued for central Texas.",
            "Normal sunny day outside having a coffee.",
        ]
        encoded = tokenize_texts(texts, tokenizer, max_length=32, padding="max_length", return_tensors="pt")

        assert "input_ids" in encoded
        assert "attention_mask" in encoded
        assert encoded["input_ids"].shape == (2, 32)
        assert encoded["attention_mask"].shape == (2, 32)

    def test_tokenize_texts_truncation(self, tokenizer):
        long_text = ["earthquake emergency rescue " * 50]
        encoded = tokenize_texts(long_text, tokenizer, max_length=16, truncation=True)

        assert len(encoded["input_ids"][0]) == 16
        assert len(encoded["attention_mask"][0]) == 16

    def test_tokenize_none_and_empty_inputs(self, tokenizer):
        texts = ["", None, "   "]
        encoded = tokenize_texts(texts, tokenizer, max_length=8, padding="max_length")

        assert len(encoded["input_ids"]) == 3
        for ids in encoded["input_ids"]:
            assert len(ids) == 8

    def test_analyze_token_length_distribution(self, tokenizer):
        texts = [
            "Flood rescue teams on site.",
            "Volunteers distributing food, clean water, blankets.",
            "Sunny afternoon in Paris.",
        ]
        stats = analyze_token_length_distribution(texts, tokenizer, sample_size=10)

        assert stats["sample_size"] == 3.0
        assert stats["mean_length"] > 0.0
        assert stats["max_length"] >= stats["min_length"]
        assert stats["pct_under_128"] == 100.0
