"""Minimal environment tests for the disaster detection project.

Verifies that critical dependencies are installed and importable.

Usage:
    pytest tests/test_environment.py -v
"""

from __future__ import annotations

import sys
import pytest


def _is_torch_cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class TestPythonVersion:
    """Tests for Python version requirements."""

    def test_python_major_version(self):
        """Python major version must be 3."""
        assert sys.version_info.major == 3

    def test_python_minor_version(self):
        """Python minor version must be at least 3.10."""
        assert sys.version_info.minor >= 10, (
            f"Python 3.10+ required, got 3.{sys.version_info.minor}"
        )


class TestCoreImports:
    """Tests that core libraries can be imported."""

    def test_import_numpy(self):
        import numpy  # noqa: F401

    def test_import_pandas(self):
        import pandas  # noqa: F401

    def test_import_sklearn(self):
        import sklearn  # noqa: F401

    def test_import_matplotlib(self):
        import matplotlib  # noqa: F401

    def test_import_seaborn(self):
        import seaborn  # noqa: F401

    def test_import_tqdm(self):
        import tqdm  # noqa: F401

    def test_import_yaml(self):
        import yaml  # noqa: F401


class TestDeepLearningImports:
    """Tests that deep learning libraries can be imported if installed."""

    def test_import_torch(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not yet installed in current environment.")

    def test_import_transformers(self):
        try:
            import transformers  # noqa: F401
        except ImportError:
            pytest.skip("Transformers not yet installed in current environment.")

    def test_import_datasets(self):
        try:
            import datasets  # noqa: F401
        except ImportError:
            pytest.skip("Datasets not yet installed in current environment.")


class TestPyTorchFunctionality:
    """Tests that PyTorch basic operations work when installed."""

    def test_tensor_creation(self):
        try:
            import torch
            t = torch.tensor([1.0, 2.0, 3.0])
            assert t.shape == (3,)
        except ImportError:
            pytest.skip("PyTorch not installed.")

    def test_tensor_device(self):
        try:
            import torch
            t = torch.tensor([1.0])
            assert t.device.type in ("cpu", "cuda")
        except ImportError:
            pytest.skip("PyTorch not installed.")

    def test_cuda_tensor(self):
        if not _is_torch_cuda_available():
            pytest.skip("CUDA not available or PyTorch not installed.")
        import torch
        t = torch.tensor([1.0]).cuda()
        assert t.device.type == "cuda"


class TestProjectStructure:
    """Tests that key project directories exist."""

    def test_src_directory_exists(self):
        from pathlib import Path
        project_root = Path(__file__).resolve().parent.parent
        assert (project_root / "src").is_dir()

    def test_configs_directory_exists(self):
        from pathlib import Path
        project_root = Path(__file__).resolve().parent.parent
        assert (project_root / "configs").is_dir()

    def test_data_directory_exists(self):
        from pathlib import Path
        project_root = Path(__file__).resolve().parent.parent
        assert (project_root / "data").is_dir()

    def test_scripts_directory_exists(self):
        from pathlib import Path
        project_root = Path(__file__).resolve().parent.parent
        assert (project_root / "scripts").is_dir()
