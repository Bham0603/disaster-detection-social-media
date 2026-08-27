"""Common configuration loading utilities.

Loads YAML configuration files and provides access to project settings.

Usage:
    from src.utils.config import load_config

    config = load_config()  # loads configs/default.yaml
    config = load_config("experiment_01.yaml")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import get_config_dir


def load_config(config_name: str = "default.yaml") -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_name: Name of the config file in the configs/ directory.

    Returns:
        Dictionary containing the configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = get_config_dir() / config_name
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config
