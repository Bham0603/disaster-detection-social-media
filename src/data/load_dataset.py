"""Load and validate the CrisisBench dataset.

Provides functions to load CrisisBench TSV files into Pandas DataFrames,
validate data integrity against expected schemas, and generate summaries.

Usage:
    from src.data.load_dataset import load_crisisbench, validate_dataset

    # Load informativeness train split
    train_df = load_crisisbench("informativeness", split="train")

    # Load all splits with a 'split' column
    full_df = load_crisisbench("humanitarian")

    # Validate dataframe
    report = validate_dataset(full_df, task="humanitarian")
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

# Resolve project root (two levels above src/data/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

TASKS = ("informativeness", "humanitarian")
SPLITS = ("train", "dev", "test")

# Standard column schema across all CrisisBench English files
EXPECTED_COLUMNS = ["id", "event", "source", "text", "lang", "lang_conf", "class_label"]

# Expected class labels per task
EXPECTED_LABELS = {
    "informativeness": ["informative", "not_informative"],
    "humanitarian": [
        "affected_individual",
        "caution_and_advice",
        "displaced_and_evacuations",
        "donation_and_volunteering",
        "infrastructure_and_utilities_damage",
        "injured_or_dead_people",
        "missing_and_found_people",
        "not_humanitarian",
        "requests_or_needs",
        "response_efforts",
        "sympathy_and_support",
    ],
}


@dataclass(frozen=True)
class CrisisBenchRecord:
    """Represents a single standardized crisis tweet record."""

    id: str
    event: str
    source: str
    text: str
    lang: str
    lang_conf: str
    class_label: str
    split: str | None = None


def get_default_data_dir() -> Path:
    """Return the default raw data directory containing the extracted data."""
    return PROJECT_ROOT / "data" / "raw"


def get_tsv_path(
    task: str,
    split: str,
    data_dir: Path | None = None,
) -> Path:
    """Return the path to a specific CrisisBench TSV file.

    Args:
        task: Classification task ("informativeness" or "humanitarian").
        split: Data split ("train", "dev", or "test").
        data_dir: Override for the raw data directory.

    Returns:
        Path to the TSV file.

    Raises:
        ValueError: If task or split is invalid.
        FileNotFoundError: If the TSV file does not exist.
    """
    if task not in TASKS:
        raise ValueError(f"Invalid task '{task}'. Expected one of {TASKS}.")
    if split not in SPLITS:
        raise ValueError(f"Invalid split '{split}'. Expected one of {SPLITS}.")

    base_dir = data_dir or get_default_data_dir()

    # The archive extracts into a nested data/ directory
    candidate_path = (
        base_dir
        / "data"
        / "all_data_en"
        / f"crisis_consolidated_{task}_filtered_lang_en_{split}.tsv"
    )

    if not candidate_path.is_file():
        # Also check without the extra data/ prefix if moved
        alt_path = (
            base_dir
            / "all_data_en"
            / f"crisis_consolidated_{task}_filtered_lang_en_{split}.tsv"
        )
        if alt_path.is_file():
            return alt_path
        raise FileNotFoundError(
            f"CrisisBench TSV file not found at: {candidate_path}\n"
            f"Run 'python src/data/download_dataset.py' to download and extract the dataset."
        )

    return candidate_path


def load_crisisbench(
    task: str,
    split: str | None = None,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Load CrisisBench data for a given task and split.

    Args:
        task: Classification task ("informativeness" or "humanitarian").
        split: Data split ("train", "dev", "test"). If None, loads all three
            splits and concatenates them with a 'split' column.
        data_dir: Override for the raw data directory.

    Returns:
        DataFrame containing the loaded records with string dtypes.
    """
    if split is not None:
        tsv_path = get_tsv_path(task, split, data_dir)
        df = pd.read_csv(
            tsv_path,
            sep="\t",
            quoting=csv.QUOTE_NONE,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
        )
        df["split"] = split
        return df

    # Load and combine all splits
    dfs: list[pd.DataFrame] = []
    for s in SPLITS:
        tsv_path = get_tsv_path(task, s, data_dir)
        df_split = pd.read_csv(
            tsv_path,
            sep="\t",
            quoting=csv.QUOTE_NONE,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
        )
        df_split["split"] = s
        dfs.append(df_split)

    return pd.concat(dfs, ignore_index=True)


def validate_dataset(df: pd.DataFrame, task: str = "") -> dict[str, Any]:
    """Validate a loaded CrisisBench DataFrame and return a structured summary.

    Checks:
    - Schema conformity (columns, missing/extra columns)
    - Row count and split counts
    - Missing or empty strings
    - Duplicate tweet IDs and duplicate text content
    - Unknown or inconsistent labels
    - Unique events and sources

    Args:
        df: DataFrame to validate.
        task: Task name for label validation context.

    Returns:
        Dictionary containing comprehensive validation results.
    """
    report: dict[str, Any] = {
        "task": task,
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "expected_columns_present": [c for c in EXPECTED_COLUMNS if c in df.columns],
        "missing_columns": [c for c in EXPECTED_COLUMNS if c not in df.columns],
        "extra_columns": [c for c in df.columns if c not in set(EXPECTED_COLUMNS + ["split"])],
        "missing_values": {},
        "empty_text_count": 0,
        "duplicate_id_count": 0,
        "duplicate_text_count": 0,
        "unique_id_count": int(df["id"].nunique()) if "id" in df.columns else 0,
        "unique_text_count": int(df["text"].nunique()) if "text" in df.columns else 0,
        "unique_events_count": int(df["event"].nunique()) if "event" in df.columns else 0,
        "unique_sources_count": int(df["source"].nunique()) if "source" in df.columns else 0,
        "unique_labels": sorted(df["class_label"].unique().tolist()) if "class_label" in df.columns else [],
        "unexpected_labels": [],
        "label_distribution": df["class_label"].value_counts().to_dict() if "class_label" in df.columns else {},
        "split_distribution": df["split"].value_counts().to_dict() if "split" in df.columns else {},
        "issues": [],
    }

    # Missing / empty string checks
    for col in df.columns:
        empty_count = int((df[col] == "").sum())
        if empty_count > 0:
            report["missing_values"][col] = empty_count

    # Empty text
    if "text" in df.columns:
        empty_text = int((df["text"].str.strip() == "").sum())
        report["empty_text_count"] = empty_text
        if empty_text > 0:
            report["issues"].append(f"{empty_text} rows contain empty text.")

    # Duplicate checks
    if "id" in df.columns:
        dup_ids = int(df["id"].duplicated().sum())
        report["duplicate_id_count"] = dup_ids
        if dup_ids > 0:
            report["issues"].append(f"{dup_ids} duplicate tweet IDs detected.")

    if "text" in df.columns:
        dup_texts = int(df["text"].duplicated().sum())
        report["duplicate_text_count"] = dup_texts

    # Label validation
    if task in EXPECTED_LABELS and "class_label" in df.columns:
        expected_set = set(EXPECTED_LABELS[task])
        actual_set = set(df["class_label"].unique())
        unexpected = sorted(list(actual_set - expected_set))
        report["unexpected_labels"] = unexpected
        if unexpected:
            report["issues"].append(f"Unexpected class labels detected: {unexpected}")

    return report


def print_validation_report(report: dict[str, Any]) -> None:
    """Print formatted validation summary to stdout."""
    print(f"\n{'='*65}")
    print(f" Dataset Validation Report: {report.get('task', 'All Tasks').upper()}")
    print(f"{'='*65}")

    print(f"Total Rows:     {report['total_rows']:,}")
    print(f"Unique IDs:     {report['unique_id_count']:,} (duplicates: {report['duplicate_id_count']:,})")
    print(f"Unique Texts:   {report['unique_text_count']:,} (duplicates: {report['duplicate_text_count']:,})")
    print(f"Unique Events:  {report['unique_events_count']}")
    print(f"Unique Sources: {report['unique_sources_count']}")

    if report["missing_values"]:
        print("\nMissing/Empty Fields:")
        for col, count in report["missing_values"].items():
            print(f"  {col}: {count:,}")
    else:
        print("\nMissing/Empty Fields: None (0.00%)")

    print(f"\nSplits ({len(report['split_distribution'])}):")
    for s, count in report["split_distribution"].items():
        pct = count / report["total_rows"] * 100
        print(f"  {s:<8}: {count:>7,} ({pct:5.2f}%)")

    print(f"\nClass Labels ({len(report['unique_labels'])}):")
    for label in report["unique_labels"]:
        count = report["label_distribution"].get(label, 0)
        pct = count / report["total_rows"] * 100
        print(f"  {label:<38}: {count:>7,} ({pct:5.2f}%)")

    if report["issues"]:
        print("\nObservations / Notes:")
        for issue in report["issues"]:
            print(f"  * {issue}")
    else:
        print("\nObservations / Notes: All integrity checks passed cleanly.")


def main() -> None:
    """Run validation across both CrisisBench tasks."""
    for task in TASKS:
        try:
            df = load_crisisbench(task)
            report = validate_dataset(df, task=task)
            print_validation_report(report)
        except Exception as e:
            print(f"\n[ERROR] Failed to load/validate task '{task}': {e}")


if __name__ == "__main__":
    main()
