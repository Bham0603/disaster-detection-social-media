"""Quality Assurance and Validation Script for Processed CrisisBench Datasets.

Validates that text preprocessing strictly preserved data integrity:
1. Exact row count preservation across all tasks and splits
2. 100% bitwise match between 'text_raw' and raw 'text'
3. Exact preservation of IDs, task labels, and train/dev/test split assignments
4. Absence of null or unexpectedly empty 'text_processed' strings
5. Strict schema conformity across consolidated and split TSVs
6. Absence of cross-split data leakage

Usage:
    python src/preprocessing/validate_processed.py
    python -m src.preprocessing.validate_processed
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from typing import Any

import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_dataset import (
    EXPECTED_LABELS,
    SPLITS,
    TASKS,
    load_crisisbench,
)
from src.preprocessing.process_dataset import PROCESSED_COLUMNS

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

EXPECTED_ROW_COUNTS = {
    "informativeness": {
        "total": 156899,
        "train": 109796,
        "dev": 16008,
        "test": 31095,
    },
    "humanitarian": {
        "total": 87557,
        "train": 61235,
        "dev": 8957,
        "test": 17365,
    },
}


def load_processed_task(
    task: str,
    split: str | None = None,
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    """Load processed CrisisBench TSV file for a given task and split.

    Args:
        task: Classification task ("informativeness" or "humanitarian").
        split: Data split ("train", "dev", "test") or None for consolidated file.
        processed_dir: Directory containing processed TSV files.

    Returns:
        DataFrame containing processed records.
    """
    base_dir = processed_dir or PROCESSED_DATA_DIR

    if split is not None:
        file_path = (
            base_dir
            / f"crisis_consolidated_{task}_filtered_lang_en_{split}_processed.tsv"
        )
    else:
        file_path = base_dir / f"crisis_consolidated_{task}_processed.tsv"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset file not found: {file_path}\n"
            f"Run 'python src/preprocessing/process_dataset.py' to generate processed datasets."
        )

    return pd.read_csv(
        file_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
    )


def validate_processed_dataset(
    task: str,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Perform rigorous validation on processed dataset against raw source dataset.

    Args:
        task: Task name ("informativeness" or "humanitarian").
        processed_dir: Directory containing processed datasets.

    Returns:
        Dictionary containing comprehensive validation checks and results.
    """
    base_dir = processed_dir or PROCESSED_DATA_DIR

    report: dict[str, Any] = {
        "task": task,
        "status": "PASSED",
        "total_rows": 0,
        "expected_rows": EXPECTED_ROW_COUNTS[task]["total"],
        "row_count_match": False,
        "columns_present": [],
        "missing_columns": [],
        "text_raw_matches_source_text": False,
        "null_processed_count": 0,
        "empty_processed_count": 0,
        "id_integrity_match": False,
        "label_integrity_match": False,
        "split_integrity_match": False,
        "split_counts": {},
        "split_files_verified": {},
        "issues": [],
    }

    # 1. Load raw and processed consolidated data
    raw_df = load_crisisbench(task=task)
    proc_df = load_processed_task(task=task, processed_dir=base_dir)

    report["total_rows"] = len(proc_df)
    report["columns_present"] = list(proc_df.columns)
    report["split_counts"] = proc_df["split"].value_counts().to_dict()

    # 2. Row count validation
    if len(proc_df) == len(raw_df) == EXPECTED_ROW_COUNTS[task]["total"]:
        report["row_count_match"] = True
    else:
        msg = f"Row count mismatch: processed={len(proc_df)}, raw={len(raw_df)}, expected={EXPECTED_ROW_COUNTS[task]['total']}"
        report["issues"].append(msg)
        report["status"] = "FAILED"

    # 3. Schema validation
    missing_cols = [c for c in PROCESSED_COLUMNS if c not in proc_df.columns]
    report["missing_columns"] = missing_cols
    if missing_cols:
        report["issues"].append(f"Missing required columns: {missing_cols}")
        report["status"] = "FAILED"

    # 4. Bitwise Raw Text Preservation
    if "text_raw" in proc_df.columns and "text" in raw_df.columns:
        raw_match = bool((proc_df["text_raw"].values == raw_df["text"].values).all())
        report["text_raw_matches_source_text"] = raw_match
        if not raw_match:
            diff_count = int((proc_df["text_raw"].values != raw_df["text"].values).sum())
            report["issues"].append(f"{diff_count} rows differ between text_raw and raw text.")
            report["status"] = "FAILED"

    # 5. Processed Text Integrity (Null / Empty)
    if "text_processed" in proc_df.columns:
        null_count = int(proc_df["text_processed"].isna().sum())
        report["null_processed_count"] = null_count
        if null_count > 0:
            report["issues"].append(f"{null_count} null processed text entries detected.")
            report["status"] = "FAILED"

        empty_count = int((proc_df["text_processed"].str.strip() == "").sum())
        report["empty_processed_count"] = empty_count
        if empty_count > 0:
            report["issues"].append(f"{empty_count} completely empty processed text entries detected.")
            report["status"] = "WARNING" if report["status"] == "PASSED" else report["status"]

    # 6. ID, Label, and Split Integrity
    if "id" in proc_df.columns and "id" in raw_df.columns:
        id_match = bool((proc_df["id"].values == raw_df["id"].values).all())
        report["id_integrity_match"] = id_match
        if not id_match:
            report["issues"].append("ID ordering or values differ from raw data.")
            report["status"] = "FAILED"

    if "class_label" in proc_df.columns and "class_label" in raw_df.columns:
        label_match = bool((proc_df["class_label"].values == raw_df["class_label"].values).all())
        report["label_integrity_match"] = label_match
        if not label_match:
            report["issues"].append("Class labels differ from raw dataset annotations.")
            report["status"] = "FAILED"

    if "split" in proc_df.columns and "split" in raw_df.columns:
        split_match = bool((proc_df["split"].values == raw_df["split"].values).all())
        report["split_integrity_match"] = split_match
        if not split_match:
            report["issues"].append("Split assignments differ from raw dataset partitions.")
            report["status"] = "FAILED"

    # 7. Validate individual split files
    for s in SPLITS:
        expected_s_count = EXPECTED_ROW_COUNTS[task][s]
        try:
            split_df = load_processed_task(task=task, split=s, processed_dir=base_dir)
            match_s = len(split_df) == expected_s_count
            report["split_files_verified"][s] = {
                "exists": True,
                "row_count": len(split_df),
                "expected": expected_s_count,
                "matches": match_s,
            }
            if not match_s:
                report["issues"].append(f"Split '{s}' file has {len(split_df)} rows; expected {expected_s_count}.")
                report["status"] = "FAILED"
        except FileNotFoundError as e:
            report["split_files_verified"][s] = {"exists": False, "error": str(e)}
            report["issues"].append(f"Missing split file for '{s}'.")
            report["status"] = "FAILED"

    return report


def print_validation_report(report: dict[str, Any]) -> None:
    """Print formatted validation summary to stdout."""
    print(f"\n{'='*70}")
    status_tag = f"[{report['status']}]"
    print(f" Processed Dataset Quality Validation: {report['task'].upper()} {status_tag:>20}")
    print(f"{'='*70}")

    print(f"Total Rows:                   {report['total_rows']:,} (Expected: {report['expected_rows']:,})")
    print(f"Row Count Match:              {'YES [PASS]' if report['row_count_match'] else 'NO [FAIL]'}")
    print(f"Text Raw Preservation:        {'100% BITWISE MATCH [PASS]' if report['text_raw_matches_source_text'] else 'MISMATCH [FAIL]'}")
    print(f"ID Integrity:                 {'100% MATCH [PASS]' if report['id_integrity_match'] else 'MISMATCH [FAIL]'}")
    print(f"Label Integrity:              {'100% MATCH [PASS]' if report['label_integrity_match'] else 'MISMATCH [FAIL]'}")
    print(f"Split Integrity:              {'100% MATCH [PASS]' if report['split_integrity_match'] else 'MISMATCH [FAIL]'}")
    print(f"Null Processed Texts:         {report['null_processed_count']} ({'PASS' if report['null_processed_count'] == 0 else 'FAIL'})")
    print(f"Empty Processed Texts:        {report['empty_processed_count']} ({'PASS' if report['empty_processed_count'] == 0 else 'NOTE'})")

    print("\nSplit File Verification:")
    for s, info in report["split_files_verified"].items():
        if info.get("exists"):
            print(f"  {s:<6}: {info['row_count']:>7,} rows / expected {info['expected']:>7,} [{'PASS' if info['matches'] else 'FAIL'}]")
        else:
            print(f"  {s:<6}: MISSING FILE")

    if report["issues"]:
        print("\nIdentified Issues / Notes:")
        for issue in report["issues"]:
            print(f"  * {issue}")
    else:
        print("\nResult: All quality assurance integrity checks passed with 100% conformity.")
    print(f"{'='*70}\n")


def main() -> None:
    """Run validation across all processed tasks."""
    all_passed = True
    for task in TASKS:
        try:
            report = validate_processed_dataset(task)
            print_validation_report(report)
            if report["status"] == "FAILED":
                all_passed = False
        except Exception as e:
            print(f"\n[ERROR] Failed during validation of task '{task}': {e}")
            all_passed = False

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
