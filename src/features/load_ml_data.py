"""Data Loading and Split Management for Machine Learning Models.

Loads Phase 3 processed CrisisBench datasets, validates schemas and labels,
applies deterministic label encoding, and yields train/dev/test partitions
without data leakage or reshuffling.

Usage:
    from src.features.load_ml_data import load_ml_splits

    splits = load_ml_splits(task="informativeness")
    print(f"Train: {len(splits.X_train):,}, Dev: {len(splits.X_dev):,}, Test: {len(splits.X_test):,}")
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_dataset import SPLITS

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Default binary label mapping for informativeness
INFORMATIVENESS_LABEL_MAPPING = {
    "not_informative": 0,
    "informative": 1,
}


@dataclass
class DatasetSplits:
    """Container holding partitioned text arrays, labels, and underlying DataFrames."""

    X_train: list[str]
    y_train: np.ndarray
    X_dev: list[str]
    y_dev: np.ndarray
    X_test: list[str]
    y_test: np.ndarray

    df_train: pd.DataFrame
    df_dev: pd.DataFrame
    df_test: pd.DataFrame

    target_names: list[str]
    label_mapping: dict[str, int]
    task: str


def load_ml_splits(
    task: str = "informativeness",
    processed_dir: Path | None = None,
    text_col: str = "text_processed",
    label_col: str = "class_label",
    label_mapping: dict[str, int] | None = None,
) -> DatasetSplits:
    """Load and validate train, dev, and test splits for ML training.

    Args:
        task: Classification task ("informativeness" or "humanitarian").
        processed_dir: Directory containing processed TSV files.
        text_col: Name of column containing processed text features.
        label_col: Name of column containing ground-truth class labels.
        label_mapping: Optional dict mapping string labels to integer class IDs.

    Returns:
        DatasetSplits dataclass instance with typed arrays and split DataFrames.

    Raises:
        FileNotFoundError: If processed dataset files are not found.
        ValueError: If required columns or splits are missing or invalid.
    """
    base_dir = Path(processed_dir) if processed_dir else DEFAULT_PROCESSED_DIR

    # 1. Resolve and load split files
    split_dfs: dict[str, pd.DataFrame] = {}
    for s in SPLITS:
        file_path = (
            base_dir
            / f"crisis_consolidated_{task}_filtered_lang_en_{s}_processed.tsv"
        )
        if not file_path.is_file():
            # Fallback to consolidated file if per-split files are absent
            consolidated_path = base_dir / f"crisis_consolidated_{task}_processed.tsv"
            if consolidated_path.is_file():
                logger.info("Loading splits from consolidated file: %s", consolidated_path)
                full_df = pd.read_csv(
                    consolidated_path,
                    sep="\t",
                    dtype=str,
                    keep_default_na=False,
                    encoding="utf-8",
                )
                split_dfs[s] = full_df[full_df["split"] == s].copy()
            else:
                raise FileNotFoundError(
                    f"Processed dataset file not found at: {file_path}\n"
                    f"Run 'python src/preprocessing/process_dataset.py' to generate processed datasets."
                )
        else:
            print(f"Reading {file_path}...")
            split_dfs[s] = pd.read_csv(
                file_path,
                sep="\t",
                dtype=str,
                keep_default_na=False,
                encoding="utf-8",
            )
            print(f"Read {file_path} successfully!")

    # 2. Validate columns and filter unusable rows
    cleaned_splits: dict[str, pd.DataFrame] = {}
    for s, df in split_dfs.items():
        if text_col not in df.columns:
            raise ValueError(f"Split '{s}' is missing required text column '{text_col}'.")
        if label_col not in df.columns:
            raise ValueError(f"Split '{s}' is missing required label column '{label_col}'.")

        # Sanity check: remove only null or empty texts if any exist
        initial_len = len(df)
        valid_mask = df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")
        valid_df = df[valid_mask].copy()

        removed = initial_len - len(valid_df)
        if removed > 0:
            logger.warning("Removed %d empty/null rows from split '%s'.", removed, s)
        else:
            logger.debug("Split '%s': 0 unusable rows detected.", s)

        cleaned_splits[s] = valid_df

    # 3. Label Encoding
    mapping = label_mapping or INFORMATIVENESS_LABEL_MAPPING
    inv_mapping = {v: k for k, v in mapping.items()}
    target_names = [inv_mapping[i] for i in range(len(mapping))]

    # Validate that all labels exist in mapping
    for s, df in cleaned_splits.items():
        unknown = set(df[label_col].unique()) - set(mapping.keys())
        if unknown:
            raise ValueError(f"Unknown class labels detected in split '{s}': {unknown}")

    y_train = np.array([mapping[lbl] for lbl in cleaned_splits["train"][label_col]], dtype=int)
    y_dev = np.array([mapping[lbl] for lbl in cleaned_splits["dev"][label_col]], dtype=int)
    y_test = np.array([mapping[lbl] for lbl in cleaned_splits["test"][label_col]], dtype=int)

    X_train = cleaned_splits["train"][text_col].tolist()
    X_dev = cleaned_splits["dev"][text_col].tolist()
    X_test = cleaned_splits["test"][text_col].tolist()

    logger.info(
        "Loaded '%s' ML splits: Train=%d, Dev=%d, Test=%d (Total=%d)",
        task,
        len(X_train),
        len(X_dev),
        len(X_test),
        len(X_train) + len(X_dev) + len(X_test),
    )

    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        X_dev=X_dev,
        y_dev=y_dev,
        X_test=X_test,
        y_test=y_test,
        df_train=cleaned_splits["train"],
        df_dev=cleaned_splits["dev"],
        df_test=cleaned_splits["test"],
        target_names=target_names,
        label_mapping=mapping,
        task=task,
    )
