"""Project path utilities.

Provides consistent, cross-platform path resolution for all project directories.
All paths are resolved relative to the project root (parent of this file's package).

Usage:
    from src.utils.paths import get_project_root, get_data_dir

    project_root = get_project_root()
    raw_data_dir = get_data_dir("raw")
"""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Return the absolute path to the project root directory.

    The project root is defined as the directory containing the top-level
    ``src/`` package — i.e., two levels above this file.

    Returns:
        Absolute path to the project root.
    """
    return Path(__file__).resolve().parent.parent.parent


def get_data_dir(subset: str = "") -> Path:
    """Return the path to a data subdirectory.

    Args:
        subset: Subdirectory name (e.g., "raw", "processed", "interim",
            "external"). If empty, returns the top-level data directory.

    Returns:
        Absolute path to the requested data directory.
    """
    data_dir = get_project_root() / "data"
    if subset:
        data_dir = data_dir / subset
    return data_dir


def get_output_dir(subset: str = "") -> Path:
    """Return the path to an outputs subdirectory.

    Args:
        subset: Subdirectory name (e.g., "models", "figures", "reports").
            If empty, returns the top-level outputs directory.

    Returns:
        Absolute path to the requested output directory.
    """
    output_dir = get_project_root() / "outputs"
    if subset:
        output_dir = output_dir / subset
    return output_dir


def get_config_dir() -> Path:
    """Return the path to the configs directory.

    Returns:
        Absolute path to the configs directory.
    """
    return get_project_root() / "configs"
