"""Inspection script to extract exact dataset statistics for Phase 2 EDA."""

import csv
from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw/data/all_data_en")

for task in ["informativeness", "humanitarian"]:
    print(f"\n================ {task.upper()} ================")
    dfs = []
    for split in ["train", "dev", "test"]:
        f = raw_dir / f"crisis_consolidated_{task}_filtered_lang_en_{split}.tsv"
        df = pd.read_csv(f, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
        df["split"] = split
        dfs.append(df)
        print(f"Split {split}: {len(df):,} rows")

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows: {len(full_df):,}")
    print(f"Unique tweet IDs: {full_df['id'].nunique():,}")
    print(f"Unique texts: {full_df['text'].nunique():,}")
    print(f"Unique events: {full_df['event'].nunique():,}")
    print(f"Unique sources: {full_df['source'].nunique():,}")
    print("\nLabel counts:")
    for label, count in full_df["class_label"].value_counts().items():
        pct = count / len(full_df) * 100
        print(f"  {label:<40}: {count:>7,} ({pct:5.2f}%)")

    print("\nSplit counts:")
    for split, count in full_df["split"].value_counts().items():
        pct = count / len(full_df) * 100
        print(f"  {split:<10}: {count:>7,} ({pct:5.2f}%)")

    print("\nMissing/empty string values per column:")
    for col in full_df.columns:
        empty_count = (full_df[col] == "").sum()
        pct = empty_count / len(full_df) * 100
        print(f"  {col:<15}: {empty_count:>7,} ({pct:5.2f}%)")

    print("\nTop 10 Events:")
    for event, count in full_df["event"].value_counts().head(10).items():
        print(f"  {event:<40}: {count:>7,}")

    print("\nSource breakdown:")
    for src, count in full_df["source"].value_counts().items():
        print(f"  {src:<30}: {count:>7,}")
