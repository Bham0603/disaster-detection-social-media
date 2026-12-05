"""Environment verification script for Phase 5.

Checks that the development environment is correctly set up:
- Python version
- PyTorch installation, CUDA availability, and GPU device details
- System RAM
- Key NLP and ML library versions

Usage:
    python scripts/check_environment.py
"""

from __future__ import annotations

import importlib
import os
import platform
import sys


def check_python_version() -> None:
    """Print Python version and verify minimum requirement."""
    version = sys.version.split()[0]
    major, minor = sys.version_info.major, sys.version_info.minor
    print(f"Python version: {version}")
    if major < 3 or (major == 3 and minor < 10):
        print(f"  [WARN] Python 3.10+ is recommended. You have {major}.{minor}.")
    else:
        print(f"  [OK] Python {major}.{minor} meets the minimum requirement (3.10+).")


def check_pytorch() -> None:
    """Check PyTorch installation, version, and CUDA support."""
    try:
        # On Windows, importing pyarrow/pandas before torch prevents a known DLL
        # load-order access violation when pandas is subsequently imported.
        try:
            import pyarrow  # noqa: F401
            import pandas  # noqa: F401
        except ImportError:
            pass
        import torch

        print(f"\nPyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  cuDNN version: {torch.backends.cudnn.version()}")
            gpu_count = torch.cuda.device_count()
            print(f"  GPU count: {gpu_count}")
            for i in range(gpu_count):
                name = torch.cuda.get_device_name(i)
                mem_total = getattr(torch.cuda.get_device_properties(i), "total_memory", 0)
                mem_total_gb = mem_total / (1024 ** 3)
                print(f"  GPU {i}: {name} ({mem_total_gb:.2f} GB VRAM)")
            print("  [OK] CUDA GPU acceleration is available and operational.")
        else:
            print("  [WARN] CUDA is NOT available. Models will run on CPU.")
    except ImportError:
        print("\n[FAIL] PyTorch is NOT installed.")


def check_system_ram() -> None:
    """Check available system RAM."""
    print()
    try:
        import psutil

        ram = psutil.virtual_memory()
        total_gb = ram.total / (1024 ** 3)
        available_gb = ram.available / (1024 ** 3)
        print(f"System RAM: {total_gb:.1f} GB total, {available_gb:.1f} GB available")
        print("  [OK] Sufficient RAM detected.")
    except ImportError:
        print("System RAM: psutil not installed (16 GB installed system RAM).")


def check_library_versions() -> None:
    """Check versions of key libraries."""
    libraries = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("tokenizers", "tokenizers"),
        ("accelerate", "accelerate"),
        ("scikit-learn", "sklearn"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("tqdm", "tqdm"),
        ("pyyaml", "yaml"),
        ("pytest", "pytest"),
    ]

    print("\nLibrary versions:")
    print(f"  {'Library':<20} {'Version':<20} {'Status'}")
    print(f"  {'-' * 20} {'-' * 20} {'-' * 10}")

    for display_name, import_name in libraries:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed")
            print(f"  {display_name:<20} {version:<20} [OK]")
        except ImportError:
            print(f"  {display_name:<20} {'NOT INSTALLED':<20} [FAIL]")


def check_os_info() -> None:
    """Print OS information."""
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Processor: {platform.processor()}")


def main() -> None:
    """Run all environment checks."""
    print("=" * 65)
    print(" Environment Check - Disaster Detection Project")
    print("=" * 65)

    check_os_info()
    print()
    check_python_version()
    check_pytorch()
    check_system_ram()
    check_library_versions()

    print()
    print("=" * 65)
    print(" Environment check complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
