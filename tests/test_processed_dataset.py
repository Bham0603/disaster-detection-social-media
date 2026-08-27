"""Tests for processed dataset integrity, schema conformity, and data preservation.

Verifies the processed datasets generated in data/processed/:
- Row count preservation across tasks and splits
- Bitwise raw text preservation
- Non-null, non-empty processed strings
- Schema conformity (columns and data types)
- Label and split assignment preservation without cross-split leakage

Usage:
    pytest tests/test_processed_dataset.py -v
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.data.load_dataset import EXPECTED_LABELS, SPLITS, TASKS, load_crisisbench
from src.preprocessing.process_dataset import PROCESSED_COLUMNS
from src.preprocessing.validate_processed import (
    EXPECTED_ROW_COUNTS,
    PROCESSED_DATA_DIR,
    load_processed_task,
    validate_processed_dataset,
)

PROCESSED_FILES_AVAILABLE = (
    PROCESSED_DATA_DIR / "crisis_consolidated_informativeness_processed.tsv"
).is_file()

skip_no_processed = pytest.mark.skipif(
    not PROCESSED_FILES_AVAILABLE,
    reason="Processed dataset not found. Run: python src/preprocessing/process_dataset.py",
)


@skip_no_processed
class TestProcessedFilesExistence:
    """Test that all required processed files exist."""

    def test_consolidated_files_exist(self):
        for task in TASKS:
            file_path = PROCESSED_DATA_DIR / f"crisis_consolidated_{task}_processed.tsv"
            assert file_path.is_file(), f"Missing consolidated file: {file_path}"

    def test_split_files_exist(self):
        for task in TASKS:
            for s in SPLITS:
                file_path = (
                    PROCESSED_DATA_DIR
                    / f"crisis_consolidated_{task}_filtered_lang_en_{s}_processed.tsv"
                )
                assert file_path.is_file(), f"Missing split file: {file_path}"


@skip_no_processed
class TestProcessedDatasetSchema:
    """Test schema and columns of processed dataset."""

    def test_informativeness_columns(self):
        df = load_processed_task("informativeness")
        assert list(df.columns) == PROCESSED_COLUMNS

    def test_humanitarian_columns(self):
        df = load_processed_task("humanitarian")
        assert list(df.columns) == PROCESSED_COLUMNS

    def test_text_columns_are_strings(self):
        df = load_processed_task("informativeness", split="dev")
        assert pd.api.types.is_string_dtype(df["text_raw"])
        assert pd.api.types.is_string_dtype(df["text_processed"])


@skip_no_processed
class TestProcessedDatasetIntegrity:
    """Test row counts, text preservation, and label integrity."""

    def test_informativeness_row_counts(self):
        df = load_processed_task("informativeness")
        assert len(df) == EXPECTED_ROW_COUNTS["informativeness"]["total"]
        assert (df["split"] == "train").sum() == EXPECTED_ROW_COUNTS["informativeness"]["train"]
        assert (df["split"] == "dev").sum() == EXPECTED_ROW_COUNTS["informativeness"]["dev"]
        assert (df["split"] == "test").sum() == EXPECTED_ROW_COUNTS["informativeness"]["test"]

    def test_humanitarian_row_counts(self):
        df = load_processed_task("humanitarian")
        assert len(df) == EXPECTED_ROW_COUNTS["humanitarian"]["total"]
        assert (df["split"] == "train").sum() == EXPECTED_ROW_COUNTS["humanitarian"]["train"]
        assert (df["split"] == "dev").sum() == EXPECTED_ROW_COUNTS["humanitarian"]["dev"]
        assert (df["split"] == "test").sum() == EXPECTED_ROW_COUNTS["humanitarian"]["test"]

    def test_raw_text_bitwise_preservation(self):
        for task in TASKS:
            raw_df = load_crisisbench(task)
            proc_df = load_processed_task(task)
            assert (proc_df["text_raw"].values == raw_df["text"].values).all(), (
                f"text_raw in processed {task} does not match raw text exactly."
            )

    def test_no_null_processed_text(self):
        for task in TASKS:
            proc_df = load_processed_task(task)
            assert proc_df["text_processed"].isna().sum() == 0

    def test_no_empty_processed_text(self):
        for task in TASKS:
            proc_df = load_processed_task(task)
            empty_count = (proc_df["text_processed"].str.strip() == "").sum()
            assert empty_count == 0, f"Found {empty_count} empty processed texts in {task}."

    def test_labels_match_raw(self):
        for task in TASKS:
            raw_df = load_crisisbench(task)
            proc_df = load_processed_task(task)
            assert (proc_df["class_label"].values == raw_df["class_label"].values).all()

    def test_splits_match_raw(self):
        for task in TASKS:
            raw_df = load_crisisbench(task)
            proc_df = load_processed_task(task)
            assert (proc_df["split"].values == raw_df["split"].values).all()


@skip_no_processed
class TestValidationFunction:
    """Test validate_processed_dataset output structure."""

    def test_validation_reports_pass(self):
        for task in TASKS:
            report = validate_processed_dataset(task)
            assert report["status"] == "PASSED"
            assert report["row_count_match"] is True
            assert report["text_raw_matches_source_text"] is True
            assert report["id_integrity_match"] is True
            assert report["label_integrity_match"] is True
            assert report["split_integrity_match"] is True
            assert len(report["issues"]) == 0
