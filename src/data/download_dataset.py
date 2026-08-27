"""Download and verify the CrisisBench dataset.

Downloads the CrisisBench v1.0 dataset from the official CrisisNLP repository
and extracts it into the data/raw/ directory.

Usage:
    python src/data/download_dataset.py
    python src/data/download_dataset.py --data-dir /custom/path --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

# Resolve project root (two levels up from src/data/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATASET_URL = (
    "https://crisisnlp.qcri.org/data/crisis_datasets_benchmarks/"
    "crisis_datasets_benchmarks_v1.0.tar.gz"
)
DATASET_FILENAME = "crisis_datasets_benchmarks_v1.0.tar.gz"

EXPECTED_FILES = [
    Path("data") / "all_data_en" / "crisis_consolidated_informativeness_filtered_lang_en_train.tsv",
    Path("data") / "all_data_en" / "crisis_consolidated_informativeness_filtered_lang_en_dev.tsv",
    Path("data") / "all_data_en" / "crisis_consolidated_informativeness_filtered_lang_en_test.tsv",
    Path("data") / "all_data_en" / "crisis_consolidated_humanitarian_filtered_lang_en_train.tsv",
    Path("data") / "all_data_en" / "crisis_consolidated_humanitarian_filtered_lang_en_dev.tsv",
    Path("data") / "all_data_en" / "crisis_consolidated_humanitarian_filtered_lang_en_test.tsv",
]


def get_default_data_dir() -> Path:
    """Return the default raw data directory."""
    return PROJECT_ROOT / "data" / "raw"


def download_file(url: str, dest_path: Path) -> None:
    """Download a file from a URL with progress reporting.

    Args:
        url: Remote URL to download.
        dest_path: Destination local file path.
    """
    print(f"Downloading: {url}")
    print(f"Saving to:   {dest_path}")

    try:
        from tqdm import tqdm

        class _TqdmUpTo(tqdm):
            def update_to(self, blocks=1, block_size=1, total_size=None):
                if total_size is not None:
                    self.total = total_size
                self.update(blocks * block_size - self.n)

        with _TqdmUpTo(unit="B", unit_scale=True, miniters=1, desc=dest_path.name) as t:
            urllib.request.urlretrieve(url, dest_path, reporthook=t.update_to)

    except ImportError:
        def _report(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 // total_size)
                mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                print(f"\r  {pct:3d}% ({mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)

        urllib.request.urlretrieve(url, dest_path, reporthook=_report)
        print()

    print("Download complete.")


def extract_tarball(archive_path: Path, extract_to: Path) -> Path:
    """Extract a tar.gz archive safely.

    Args:
        archive_path: Path to .tar.gz archive.
        extract_to: Directory to extract into.

    Returns:
        Path to extract directory.
    """
    print(f"Extracting: {archive_path}")
    print(f"Into:       {extract_to}")

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (extract_to / member.name).resolve()
            if not str(member_path).startswith(str(extract_to.resolve())):
                raise RuntimeError(f"Archive contains path traversal attempt: {member.name}")
        tar.extractall(path=extract_to)

    print("Extraction complete.")
    return extract_to


def verify_download(data_dir: Path) -> bool:
    """Verify that expected dataset files exist.

    Args:
        data_dir: Path to raw data directory.

    Returns:
        True if all required files exist, False otherwise.
    """
    all_ok = True
    for rel_path in EXPECTED_FILES:
        target_path = data_dir / rel_path
        if target_path.is_file() and target_path.stat().st_size > 0:
            print(f"  [OK] {rel_path} ({target_path.stat().st_size / (1024*1024):.1f} MB)")
        else:
            print(f"  [MISSING] {rel_path}")
            all_ok = False

    return all_ok


def main() -> None:
    """Download and extract the CrisisBench dataset."""
    parser = argparse.ArgumentParser(description="Download the CrisisBench v1.0 dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory to download into (default: data/raw/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if files exist.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir or get_default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    archive_path = data_dir / DATASET_FILENAME

    # Check if already extracted and verified
    if not args.force and verify_download(data_dir):
        print("\nDataset already present and verified. Use --force to re-download.")
        return

    # Download archive if needed
    if not archive_path.exists() or args.force:
        download_file(DATASET_URL, archive_path)
    else:
        print(f"Using existing archive: {archive_path}")

    # Extract
    extract_tarball(archive_path, data_dir)

    # Verify
    print("\nVerifying dataset files...")
    if verify_download(data_dir):
        print("\n[OK] CrisisBench dataset ready.")
    else:
        print("\n[FAIL] Some expected dataset files are missing.")
        sys.exit(1)


if __name__ == "__main__":
    main()
