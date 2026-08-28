"""Tokenization Module for Transformer Models.

Provides utilities for:
- Loading pretrained tokenizers (e.g., DistilBERT, BERT)
- Batch tokenization with truncation and padding configurations
- Subword sequence length distribution analysis

Usage:
    from src.features.tokenization import load_tokenizer, tokenize_texts, analyze_token_length_distribution

    tokenizer = load_tokenizer("distilbert-base-uncased")
    encoded = tokenize_texts(["Flooding in Houston rescue teams deployed"], tokenizer, max_length=128)
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def load_tokenizer(model_name_or_path: str = "distilbert-base-uncased") -> Any:
    """Load a pretrained Hugging Face tokenizer.

    Args:
        model_name_or_path: Hugging Face model identifier or local checkpoint path.

    Returns:
        PreTrainedTokenizer / PreTrainedTokenizerFast instance.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError as err:
        msg = "Hugging Face 'transformers' package is required for tokenization."
        raise ImportError(msg) from err

    logger.info("Loading tokenizer from: '%s'...", model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    logger.info(
        "Tokenizer loaded. Model max length: %s, Vocab size: %d",
        tokenizer.model_max_length,
        tokenizer.vocab_size,
    )
    return tokenizer


def tokenize_texts(
    texts: Sequence[str],
    tokenizer: Any,
    max_length: int = 128,
    padding: str | bool = "max_length",
    truncation: bool = True,
    return_tensors: str | None = None,
) -> dict[str, Any]:
    """Tokenize a sequence of texts into input_ids and attention_mask.

    Args:
        texts: List or array of input strings.
        tokenizer: Hugging Face tokenizer instance.
        max_length: Maximum subword sequence length.
        padding: Padding strategy ('max_length', 'longest', False).
        truncation: Whether to truncate sequences exceeding max_length.
        return_tensors: Tensor format ('pt' for PyTorch, 'np' for NumPy, None for Python lists).

    Returns:
        Dictionary containing 'input_ids', 'attention_mask' (and 'token_type_ids' if supported).
    """
    if not isinstance(texts, (list, tuple, np.ndarray)):
        texts = list(texts)

    # Sanitize any non-string elements safely
    sanitized = [str(t) if t is not None else "" for t in texts]

    encoded = tokenizer(
        sanitized,
        max_length=max_length,
        padding=padding,
        truncation=truncation,
        return_tensors=return_tensors,
    )
    return encoded


def analyze_token_length_distribution(
    texts: Sequence[str],
    tokenizer: Any,
    sample_size: int = 20000,
) -> dict[str, float]:
    """Analyze subword token length statistics across a corpus sample.

    Args:
        texts: Corpus of text strings.
        tokenizer: Pretrained tokenizer instance.
        sample_size: Number of samples to inspect for distribution estimation.

    Returns:
        Dictionary of token length statistics (mean, median, p95, p99, max, etc.).
    """
    if len(texts) > sample_size:
        indices = np.random.RandomState(42).choice(len(texts), size=sample_size, replace=False)
        sample_texts = [str(texts[i]) for i in indices]
    else:
        sample_texts = [str(t) for t in texts]

    token_lengths = [len(tokenizer.encode(t, truncation=False)) for t in sample_texts]
    lengths_arr = np.array(token_lengths)

    stats = {
        "sample_size": float(len(lengths_arr)),
        "mean_length": float(np.mean(lengths_arr)),
        "std_length": float(np.std(lengths_arr)),
        "median_length": float(np.median(lengths_arr)),
        "min_length": float(np.min(lengths_arr)),
        "max_length": float(np.max(lengths_arr)),
        "p90_length": float(np.percentile(lengths_arr, 90)),
        "p95_length": float(np.percentile(lengths_arr, 95)),
        "p99_length": float(np.percentile(lengths_arr, 99)),
        "pct_under_128": float(np.mean(lengths_arr <= 128) * 100),
    }

    logger.info(
        "Token length stats (sample=%d): Mean=%.1f, Median=%.1f, P95=%.1f, P99=%.1f, Max=%.0f (%.2f%% <= 128)",
        int(stats["sample_size"]),
        stats["mean_length"],
        stats["median_length"],
        stats["p95_length"],
        stats["p99_length"],
        stats["max_length"],
        stats["pct_under_128"],
    )
    return stats
