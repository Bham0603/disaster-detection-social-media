"""Tests for dataset loading, schemas, and validation.

Verifies the CrisisBench dataset loading and exploratory infrastructure.
Tests requiring the local raw dataset are dynamically enabled when files exist.

Usage:
    pytest tests/test_dataset.py -v
"""

from __future__ import annotations

from pathlib import Path
import pytest

from src.data.load_dataset import (
    EXPECTED_COLUMNS,
    EXPECTED_LABELS,
    SPLITS,
    TASKS,
    get_default_data_dir,
    get_tsv_path,
    load_crisisbench,
    validate_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = get_default_data_dir()

# Check whether raw files are present
DATASET_AVAILABLE = (
    RAW_DATA_DIR / "data" / "all_data_en" / "crisis_consolidated_informativeness_filtered_lang_en_train.tsv"
).is_file()

skip_no_dataset = pytest.mark.skipif(
    not DATASET_AVAILABLE,
    reason="CrisisBench dataset not found. Run: python src/data/download_dataset.py",
)


class TestDatasetPaths:
    """Tests for project directory resolution."""

    def test_project_root_exists(self):
        assert PROJECT_ROOT.is_dir()

    def test_data_raw_dir_exists(self):
        assert RAW_DATA_DIR.is_dir()

    def test_src_data_modules_importable(self):
        import src.data.download_dataset  # noqa: F401
        import src.data.eda  # noqa: F401
        import src.data.load_dataset  # noqa: F401


class TestLoadDatasetFunctions:
    """Tests for parameter validation in load_dataset."""

    def test_tasks_defined(self):
        assert "informativeness" in TASKS
        assert "humanitarian" in TASKS

    def test_splits_defined(self):
        assert "train" in SPLITS
        assert "dev" in SPLITS
        assert "test" in SPLITS

    def test_expected_columns_defined(self):
        for col in ["id", "event", "source", "text", "class_label"]:
            assert col in EXPECTED_COLUMNS

    def test_expected_labels_defined(self):
        assert len(EXPECTED_LABELS["informativeness"]) == 2
        assert len(EXPECTED_LABELS["humanitarian"]) == 11

    def test_invalid_task_raises(self):
        with pytest.raises(ValueError, match="Invalid task"):
            get_tsv_path("unsupported_task", "train")

    def test_invalid_split_raises(self):
        with pytest.raises(ValueError, match="Invalid split"):
            get_tsv_path("informativeness", "unsupported_split")


@skip_no_dataset
class TestDatasetContent:
    """Tests that verify actual downloaded CrisisBench records."""

    def test_load_informativeness_train(self):
        df = load_crisisbench("informativeness", split="train")
        assert len(df) == 109796
        assert set(EXPECTED_COLUMNS).issubset(set(df.columns))
        assert "split" in df.columns
        assert df["split"].iloc[0] == "train"

    def test_load_humanitarian_train(self):
        df = load_crisisbench("humanitarian", split="train")
        assert len(df) == 61235
        assert set(EXPECTED_COLUMNS).issubset(set(df.columns))

    def test_informativeness_labels_match(self):
        df = load_crisisbench("informativeness", split="train")
        unique_labels = set(df["class_label"].unique())
        assert unique_labels == {"informative", "not_informative"}

    def test_humanitarian_labels_match(self):
        df = load_crisisbench("humanitarian", split="train")
        unique_labels = set(df["class_label"].unique())
        assert unique_labels == set(EXPECTED_LABELS["humanitarian"])

    def test_no_empty_text(self):
        for task in TASKS:
            df = load_crisisbench(task, split="train")
            empty_count = (df["text"].str.strip() == "").sum()
            assert empty_count == 0, f"Found {empty_count} empty texts in {task} train."

    def test_load_all_splits_combined(self):
        df = load_crisisbench("informativeness")
        assert len(df) == 156899
        assert set(df["split"].unique()) == {"train", "dev", "test"}

    def test_validation_report_structure(self):
        df = load_crisisbench("informativeness", split="dev")
        report = validate_dataset(df, task="informativeness")
        assert report["total_rows"] == 16008
        assert report["empty_text_count"] == 0
        assert len(report["unique_labels"]) == 2
        assert len(report["missing_columns"]) == 0
