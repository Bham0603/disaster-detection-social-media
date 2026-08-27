"""Batch Preprocessing Script for CrisisBench Dataset.

Applies the text preprocessing pipeline to the CrisisBench dataset,
generating processed datasets for both informativeness (binary) and
humanitarian (multi-class) tasks.

Key Guarantees:
- Never modifies files in data/raw/
- Preserves 100% of raw text in 'text_raw' column
- Creates cleaned text in 'text_processed' column
- Preserves all metadata, labels, and original train/dev/test split assignments
- 100% reproducible and configurable via configs/preprocessing.yaml

Usage:
    python src/preprocessing/process_dataset.py
    python src/preprocessing/process_dataset.py --task informativeness
    python src/preprocessing/process_dataset.py --config configs/preprocessing.yaml
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Resolve project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_dataset import (
    SPLITS,
    TASKS,
    load_crisisbench,
)
from src.preprocessing.text_cleaner import PreprocessingConfig, preprocess_text

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Standard columns for processed dataset
PROCESSED_COLUMNS = [
    "id",
    "event",
    "source",
    "text_raw",
    "text_processed",
    "lang",
    "lang_conf",
    "class_label",
    "split",
]


def process_dataframe(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Apply text preprocessing to a CrisisBench DataFrame.

    Creates 'text_raw' from original 'text', computes 'text_processed',
    and reorders columns to conform to PROCESSED_COLUMNS schema.

    Args:
        df: Input DataFrame containing CrisisBench schema.
        config: Preprocessing configuration.
        show_progress: Whether to display a tqdm progress bar.

    Returns:
        New DataFrame with processed text and preserved schema.
    """
    if "text" not in df.columns:
        raise ValueError("Input DataFrame missing required 'text' column.")

    result_df = df.copy()
    result_df["text_raw"] = result_df["text"].astype(str)

    texts = result_df["text_raw"].tolist()

    if show_progress:
        processed_texts = [
            preprocess_text(t, config)
            for t in tqdm(texts, desc="  Cleaning texts", unit="post", leave=False)
        ]
    else:
        processed_texts = [preprocess_text(t, config) for t in texts]

    result_df["text_processed"] = processed_texts

    # Drop original 'text' column if present to avoid ambiguity
    if "text" in result_df.columns:
        result_df = result_df.drop(columns=["text"])

    # Reorder columns: prioritize standard columns, append any additional metadata
    ordered_cols = [c for c in PROCESSED_COLUMNS if c in result_df.columns]
    extra_cols = [c for c in result_df.columns if c not in ordered_cols]
    return result_df[ordered_cols + extra_cols]


def process_and_save_task(
    task: str,
    config: PreprocessingConfig,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    save_splits_individually: bool = True,
) -> pd.DataFrame:
    """Load, preprocess, and save datasets for a specific task.

    Args:
        task: Task name ("informativeness" or "humanitarian").
        config: Preprocessing configuration.
        data_dir: Directory containing raw dataset.
        output_dir: Directory to save processed TSV files.
        save_splits_individually: If True, writes per-split TSV files in addition
            to the consolidated task file.

    Returns:
        Full processed DataFrame containing all splits.
    """
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{task.upper()}] Loading raw dataset...")
    raw_df = load_crisisbench(task=task, split=None, data_dir=data_dir)
    print(f"[{task.upper()}] Loaded {len(raw_df):,} raw records.")

    print(f"[{task.upper()}] Preprocessing text records...")
    start_time = time.perf_counter()
    processed_df = process_dataframe(raw_df, config=config, show_progress=True)
    elapsed = time.perf_counter() - start_time
    rate = len(processed_df) / elapsed if elapsed > 0 else 0
    print(f"[{task.upper()}] Processed {len(processed_df):,} rows in {elapsed:.2f}s ({rate:,.0f} rows/sec).")

    # 1. Save consolidated full dataset
    consolidated_file = out_dir / f"crisis_consolidated_{task}_processed.tsv"
    processed_df.to_csv(
        consolidated_file,
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        encoding="utf-8",
    )
    print(f"[{task.upper()}] Saved consolidated dataset -> {consolidated_file}")

    # 2. Save individual split files matching standard benchmark filenames
    if save_splits_individually:
        for s in SPLITS:
            split_df = processed_df[processed_df["split"] == s].copy()
            split_file = (
                out_dir / f"crisis_consolidated_{task}_filtered_lang_en_{s}_processed.tsv"
            )
            split_df.to_csv(
                split_file,
                sep="\t",
                index=False,
                quoting=csv.QUOTE_MINIMAL,
                encoding="utf-8",
            )
            print(f"[{task.upper()}] Saved {s:>5} split ({len(split_df):>6,} rows) -> {split_file.name}")

    return processed_df


def main() -> None:
    """CLI entry point for dataset preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess CrisisBench dataset text for disaster detection."
    )
    parser.add_argument(
        "--task",
        choices=["all", "informativeness", "humanitarian"],
        default="all",
        help="Task dataset to preprocess (default: all).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to preprocessing configuration YAML file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to raw data directory override.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Path to output processed data directory.",
    )

    args = parser.parse_args()

    # Load configuration
    if args.config.is_file():
        print(f"Loading preprocessing configuration from: {args.config}")
        config = PreprocessingConfig.from_yaml(args.config)
    else:
        print(f"Config file not found at '{args.config}'. Using default PreprocessingConfig.")
        config = PreprocessingConfig()

    tasks_to_run = TASKS if args.task == "all" else (args.task,)

    total_start = time.perf_counter()
    total_processed = 0

    for task in tasks_to_run:
        df = process_and_save_task(
            task=task,
            config=config,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
        total_processed += len(df)

    total_elapsed = time.perf_counter() - total_start
    print(f"\n{'='*65}")
    print(f" Processing Complete: {total_processed:,} total rows in {total_elapsed:.2f}s")
    print(f" Processed files saved in: {args.output_dir.resolve()}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
