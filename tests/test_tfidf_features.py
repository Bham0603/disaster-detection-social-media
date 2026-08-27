"""Unit tests for TF-IDF feature engineering module.

Verifies:
- Fitting only on training data
- Transformation of unseen evaluation data
- Out-of-vocabulary handling
- Prevention of transforming before fitting
- Joblib serialization and reloading
- Sparse matrix formats and properties

Usage:
    pytest tests/test_tfidf_features.py -v
"""

from __future__ import annotations

from pathlib import Path
import pytest
from scipy.sparse import issparse

from src.features.tfidf_features import TfidfFeatureExtractor

SAMPLE_TRAIN = [
    "earthquake in Nepal need urgent medical supplies",
    "heavy flooding reported in Houston Texas roads closed",
    "volunteers distributing food packets and clean drinking water",
    "stay safe everyone praying for victims of hurricane",
    "casualty count rises to 50 in building collapse",
]

SAMPLE_TEST = [
    "urgent supplies needed for earthquake victims",
    "just watching the news at home",
    "completely unknown words xyz123 abc456",
]


class TestTfidfFeatureExtractor:
    """Unit tests for TfidfFeatureExtractor."""

    def test_initialization_defaults(self):
        extractor = TfidfFeatureExtractor()
        assert extractor.ngram_range == (1, 2)
        assert extractor.max_features == 50000
        assert extractor.is_fitted is False

    def test_from_config(self):
        config = {
            "tfidf": {
                "ngram_range": [1, 3],
                "max_features": 1000,
                "min_df": 1,
                "sublinear_tf": True,
                "lowercase": True,
            }
        }
        extractor = TfidfFeatureExtractor.from_config(config)
        assert extractor.ngram_range == (1, 3)
        assert extractor.max_features == 1000
        assert extractor.min_df == 1

    def test_fit_and_transform_train_only(self):
        extractor = TfidfFeatureExtractor(ngram_range=(1, 1), min_df=1)
        X_train_vec = extractor.fit_transform(SAMPLE_TRAIN)

        assert extractor.is_fitted is True
        assert issparse(X_train_vec)
        assert X_train_vec.shape[0] == len(SAMPLE_TRAIN)
        assert extractor.vocabulary_size > 0

        # Transform unseen test data
        X_test_vec = extractor.transform(SAMPLE_TEST)
        assert issparse(X_test_vec)
        assert X_test_vec.shape[0] == len(SAMPLE_TEST)
        assert X_test_vec.shape[1] == X_train_vec.shape[1]

    def test_transform_before_fit_raises_error(self):
        extractor = TfidfFeatureExtractor()
        with pytest.raises(RuntimeError, match="must be fitted on training data"):
            extractor.transform(SAMPLE_TEST)

    def test_out_of_vocabulary_handling(self):
        extractor = TfidfFeatureExtractor(ngram_range=(1, 1), min_df=1)
        extractor.fit(SAMPLE_TRAIN)

        # Completely OOV text
        oov_text = ["zzqqxx12345 non_existent_token"]
        vec = extractor.transform(oov_text)
        assert issparse(vec)
        assert vec.nnz == 0  # No nonzero elements

    def test_save_and_load_persistence(self, tmp_path: Path):
        extractor = TfidfFeatureExtractor(ngram_range=(1, 1), min_df=1)
        extractor.fit(SAMPLE_TRAIN)
        original_vocab_size = extractor.vocabulary_size

        save_file = tmp_path / "test_vectorizer.joblib"
        extractor.save(save_file)
        assert save_file.is_file()

        loaded = TfidfFeatureExtractor.load(save_file)
        assert loaded.is_fitted is True
        assert loaded.vocabulary_size == original_vocab_size

        # Check transform parity
        orig_vec = extractor.transform(SAMPLE_TEST).toarray()
        load_vec = loaded.transform(SAMPLE_TEST).toarray()
        assert (orig_vec == load_vec).all()
