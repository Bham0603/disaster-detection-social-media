"""TF-IDF Feature Engineering and Extraction Pipeline.

Provides a robust, leak-free TF-IDF vectorization interface specifically tuned
for sparse social media crisis text representations. Enforces strict train-only
fitting and sparse CSR matrix outputs to optimize memory and computation.

Usage:
    from src.features.tfidf_features import TfidfFeatureExtractor

    extractor = TfidfFeatureExtractor(ngram_range=(1, 2), max_features=50000, min_df=3)
    X_train_vec = extractor.fit_transform(X_train)
    X_dev_vec = extractor.transform(X_dev)
    X_test_vec = extractor.transform(X_test)
    extractor.save("outputs/models/tfidf_vectorizer.joblib")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class TfidfFeatureExtractor:
    """Encapsulates scikit-learn TfidfVectorizer with strict fitting checks and persistence."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int | None = 50000,
        min_df: int | float = 3,
        max_df: float = 0.90,
        sublinear_tf: bool = True,
        lowercase: bool = True,
        strip_accents: str | None = "unicode",
        norm: str = "l2",
    ) -> None:
        """Initialize TF-IDF vectorizer configuration.

        Args:
            ngram_range: The lower and upper boundary of the range of n-values for n-grams.
            max_features: Maximum number of vocabulary terms to retain (ordered by term frequency).
            min_df: Minimum document frequency threshold (ignores terms with doc count < min_df).
            max_df: Maximum document frequency proportion (ignores terms with doc proportion > max_df).
            sublinear_tf: If True, applies sublinear term frequency scaling: 1 + log(tf).
            lowercase: Whether to convert characters to lowercase before tokenization.
            strip_accents: Accents removal method ('unicode', 'ascii', or None).
            norm: Normalization norm ('l1', 'l2', or None).
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.lowercase = lowercase
        self.strip_accents = strip_accents
        self.norm = norm

        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            sublinear_tf=self.sublinear_tf,
            lowercase=self.lowercase,
            strip_accents=self.strip_accents,
            norm=self.norm,
        )
        self.is_fitted: bool = False

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> TfidfFeatureExtractor:
        """Instantiate extractor from a configuration dictionary."""
        cfg = config.get("tfidf", config)
        ngram_cfg = cfg.get("ngram_range", [1, 2])
        ngram_range = tuple(ngram_cfg) if isinstance(ngram_cfg, (list, tuple)) else (1, 2)

        return cls(
            ngram_range=ngram_range,
            max_features=cfg.get("max_features", 50000),
            min_df=cfg.get("min_df", 3),
            max_df=cfg.get("max_df", 0.90),
            sublinear_tf=cfg.get("sublinear_tf", True),
            lowercase=cfg.get("lowercase", True),
            strip_accents=cfg.get("strip_accents", "unicode"),
            norm=cfg.get("norm", "l2"),
        )

    def fit(self, X_train: Iterable[str]) -> TfidfFeatureExtractor:
        """Fit vectorizer strictly on training texts.

        Args:
            X_train: Iterable of training text strings.

        Returns:
            Self instance.
        """
        logger.info("Fitting TF-IDF vectorizer on training data...")
        self.vectorizer.fit(X_train)
        self.is_fitted = True
        vocab_size = len(self.vectorizer.vocabulary_)
        logger.info("TF-IDF fitted successfully. Vocabulary size: %d terms.", vocab_size)
        return self

    def fit_transform(self, X_train: Iterable[str]) -> csr_matrix:
        """Fit vectorizer on training texts and return sparse feature matrix.

        Args:
            X_train: Iterable of training text strings.

        Returns:
            Sparse CSR matrix of shape (n_samples, n_features).
        """
        logger.info("Fitting and transforming TF-IDF vectorizer on training data...")
        X_vec = self.vectorizer.fit_transform(X_train)
        self.is_fitted = True
        vocab_size = len(self.vectorizer.vocabulary_)
        logger.info(
            "TF-IDF fitted & transformed. Matrix shape: %s, Vocabulary size: %d terms.",
            X_vec.shape,
            vocab_size,
        )
        return X_vec

    def transform(self, X: Iterable[str]) -> csr_matrix:
        """Transform unseen text data into sparse TF-IDF feature representations.

        Args:
            X: Iterable of raw or processed text strings.

        Returns:
            Sparse CSR matrix.

        Raises:
            RuntimeError: If called before the vectorizer has been fitted on training data.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "TfidfFeatureExtractor must be fitted on training data before calling transform()."
            )
        return self.vectorizer.transform(X)

    def get_feature_names_out(self) -> np.ndarray:
        """Return vocabulary feature names array."""
        if not self.is_fitted:
            raise RuntimeError("Vectorizer is not fitted.")
        return self.vectorizer.get_feature_names_out()

    @property
    def vocabulary_size(self) -> int:
        """Return total number of active vocabulary terms."""
        if not self.is_fitted:
            return 0
        return len(self.vectorizer.vocabulary_)

    def save(self, output_path: str | Path) -> None:
        """Serialize extractor state to disk using joblib.

        Args:
            output_path: Target path for the joblib file.
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted TfidfFeatureExtractor.")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved TF-IDF extractor artifact -> %s", path)

    @classmethod
    def load(cls, input_path: str | Path) -> TfidfFeatureExtractor:
        """Load serialized extractor from disk.

        Args:
            input_path: Path to the serialized joblib file.

        Returns:
            Loaded TfidfFeatureExtractor instance.
        """
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"TF-IDF artifact file not found: {path}")
        extractor = joblib.load(path)
        if not isinstance(extractor, cls):
            raise TypeError(f"Loaded object is not an instance of {cls.__name__}.")
        logger.info("Loaded TF-IDF extractor artifact from %s", path)
        return extractor
