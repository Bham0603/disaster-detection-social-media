"""Environment verification script.

Checks that the development environment is correctly set up by verifying:
- Python version
- PyTorch installation and CUDA availability
- GPU information
- System RAM
- Key library versions

Usage:
    python scripts/check_environment.py
"""

from __future__ import annotations

import importlib
import os
import platform
import sys

# Force UTF-8 output on Windows consoles
if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def check_python_version() -> None:
    """Print Python version and verify minimum requirement."""
    version = sys.version
    major, minor = sys.version_info.major, sys.version_info.minor
    print(f"Python version: {version}")
    if major < 3 or (major == 3 and minor < 10):
        print(f"  [WARN] Python 3.10+ is recommended. You have {major}.{minor}.")
    else:
        print(f"  [OK] Python {major}.{minor} meets the minimum requirement (3.10+).")


def check_pytorch() -> None:
    """Check PyTorch installation, version, and CUDA support."""
    try:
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
                mem_total = torch.cuda.get_device_properties(i).total_mem
                mem_total_gb = mem_total / (1024 ** 3)
                print(f"  GPU {i}: {name} ({mem_total_gb:.1f} GB)")
            print("  [OK] CUDA is available and working.")
        else:
            print("  [WARN] CUDA is NOT available. Training will use CPU (much slower).")
            print("    Check: NVIDIA driver installed? PyTorch CUDA build installed?")
    except ImportError:
        print("\n[FAIL] PyTorch is NOT installed.")
        print("  Install it from: https://pytorch.org/get-started/locally/")


def check_system_ram() -> None:
    """Check available system RAM."""
    print()
    try:
        import psutil

        ram = psutil.virtual_memory()
        total_gb = ram.total / (1024 ** 3)
        available_gb = ram.available / (1024 ** 3)
        print(f"System RAM: {total_gb:.1f} GB total, {available_gb:.1f} GB available")
        if total_gb < 12:
            print("  [WARN] Less than 12 GB total RAM. Large datasets may cause issues.")
        else:
            print("  [OK] Sufficient RAM for this project.")
    except ImportError:
        # psutil is optional; use platform-specific fallback
        print("System RAM: (install 'psutil' for detailed info)")
        if platform.system() == "Windows":
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                c_ulong = ctypes.c_ulong

                class MEMORYSTATUS(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", c_ulong),
                        ("dwMemoryLoad", c_ulong),
                        ("dwTotalPhys", c_ulong),
                        ("dwAvailPhys", c_ulong),
                        ("dwTotalPageFile", c_ulong),
                        ("dwAvailPageFile", c_ulong),
                        ("dwTotalVirtual", c_ulong),
                        ("dwAvailVirtual", c_ulong),
                    ]

                mem_status = MEMORYSTATUS()
                mem_status.dwLength = ctypes.sizeof(MEMORYSTATUS)
                kernel32.GlobalMemoryStatus(ctypes.byref(mem_status))
                total_gb = mem_status.dwTotalPhys / (1024 ** 3)
                print(f"  Total physical RAM: ~{total_gb:.1f} GB (approximate)")
            except Exception:
                print("  Could not determine RAM. Install 'psutil' for this check.")
        else:
            print("  Could not determine RAM. Install 'psutil' for this check.")


def check_library_versions() -> None:
    """Check versions of key libraries."""
    libraries = [
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("tokenizers", "tokenizers"),
        ("accelerate", "accelerate"),
        ("scikit-learn", "sklearn"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("tqdm", "tqdm"),
        ("pyyaml", "yaml"),
        ("pytest", "pytest"),
        ("ruff", "ruff"),
    ]

    print("\nLibrary versions:")
    print(f"  {'Library':<20} {'Version':<20} {'Status'}")
    print(f"  {'─' * 20} {'─' * 20} {'─' * 10}")

    for display_name, import_name in libraries:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed (version unknown)")
            print(f"  {display_name:<20} {version:<20} [OK]")
        except ImportError:
            print(f"  {display_name:<20} {'NOT INSTALLED':<20} [FAIL]")


def check_os_info() -> None:
    """Print OS information."""
    print(f"\nOS: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Processor: {platform.processor()}")


def main() -> None:
    """Run all environment checks."""
    print("=" * 65)
    print(" Environment Check — Disaster Detection Project")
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
