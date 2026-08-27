# Development Guide — AI-Based Disaster Detection from Social Media

## Prerequisites

- **Python**: 3.10 or later (tested with 3.12)
- **Git**: Any recent version
- **NVIDIA GPU driver**: Latest Game Ready or Studio Driver for RTX 3050
- **CUDA Toolkit**: 12.1 or later (installed via PyTorch; no separate install needed)

## Environment Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd disaster_detection_social_media
```

### 2. Create a Virtual Environment

We use Python's built-in `venv` module. Do **not** install packages globally.

```bash
# Create the virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate it (Windows Command Prompt)
.\venv\Scripts\activate.bat

# Activate it (Linux/macOS)
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt after activation.

### 3. Install PyTorch (with CUDA support)

Install PyTorch **before** the other dependencies. Visit
[pytorch.org/get-started](https://pytorch.org/get-started/locally/) and select
your CUDA version.

For CUDA 12.1 on Windows:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CUDA 12.4 on Windows:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install Project Dependencies

```bash
pip install -r requirements.txt
```

### 5. Copy the Environment File

```bash
copy .env.example .env
```

Edit `.env` to add any API keys needed in later phases.

### 6. Verify the Environment

```bash
python scripts/check_environment.py
```

This will print your Python version, PyTorch version, CUDA availability, GPU
name, RAM, and key library versions.

### 7. Run Tests

```bash
pytest tests/ -v
```

## How to Run the Project

### Notebooks

```bash
jupyter notebook notebooks/
```

or

```bash
jupyter lab notebooks/
```

### Scripts

All scripts are run from the project root:

```bash
python scripts/<script_name>.py
```

### Training (future phases)

```bash
python -m src.models.train --config configs/<config_name>.yaml
```

## Directory Conventions

| Directory | Purpose | Committed? |
|---|---|---|
| `configs/` | YAML/JSON configuration files | ✅ Yes |
| `data/raw/` | Original downloaded datasets | ❌ No |
| `data/processed/` | Cleaned and transformed data | ❌ No |
| `data/interim/` | Intermediate processing artifacts | ❌ No |
| `data/external/` | Third-party reference data | ❌ No |
| `notebooks/` | Jupyter notebooks for EDA and experiments | ✅ Yes |
| `src/` | All source code | ✅ Yes |
| `scripts/` | Standalone utility scripts | ✅ Yes |
| `tests/` | Unit and integration tests | ✅ Yes |
| `outputs/figures/` | Generated plots | ❌ No |
| `outputs/models/` | Saved model weights | ❌ No |
| `outputs/reports/` | Generated reports | ❌ No |
| `docs/` | Documentation | ✅ Yes |
| `app/` | Dashboard and API code | ✅ Yes |

## Coding Conventions

### Style
- Follow [PEP 8](https://peps.python.org/pep-0008/).
- Use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.
- Maximum line length: 88 characters (Black-compatible).

### Naming
- Files: `snake_case.py`
- Classes: `PascalCase`
- Functions/variables: `snake_case`
- Constants: `UPPER_SNAKE_CASE`
- Private: prefix with single underscore `_`

### Paths
- Always use `pathlib.Path` for file paths. Never hard-code Windows backslash
  paths.
- Use paths relative to the project root where possible.

### Docstrings
- Use Google-style docstrings for all public functions and classes.
- Example:
  ```python
  def preprocess_tweet(text: str, remove_urls: bool = True) -> str:
      """Clean and normalize a tweet text.

      Args:
          text: Raw tweet text.
          remove_urls: Whether to remove URLs from the text.

      Returns:
          Cleaned tweet text.
      """
  ```

### Type Hints
- Use type hints for function signatures.
- Use `from __future__ import annotations` for forward references.

### Imports
- Standard library → third-party → local. Separated by blank lines.
- Use absolute imports within `src/` (e.g., `from src.utils.paths import get_data_dir`).

### Configuration
- Use YAML files in `configs/` for experiment parameters.
- Use `.env` for secrets and environment-specific settings.
- Never hard-code hyperparameters in source files — load from config.

## Experiment Naming Conventions

Experiments should follow this pattern:

```
<phase>_<task>_<model>_<variant>
```

Examples:
- `p04_informative_logreg_tfidf`
- `p05_informative_distilbert_base`
- `p06_humanitarian_bert_multitask`

Outputs for each experiment go into:
- `outputs/models/<experiment_name>/`
- `outputs/reports/<experiment_name>/`
- `outputs/figures/<experiment_name>/`

## Git Conventions

### Commit Messages
Use conventional commit format:

```
<type>: <short description>

<optional body>
```

Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `data`

Examples:
- `feat: add TF-IDF feature extraction pipeline`
- `docs: update dataset plan with CrisisBench details`
- `fix: handle missing values in humanitarian labels`

### Branching (optional)
- `main` — stable, verified code
- `phase-N` — work-in-progress for phase N
- `experiment/<name>` — experimental branches

### What NOT to Commit
- Virtual environment (`venv/`)
- Data files (`data/`)
- Model weights (`outputs/models/`)
- `.env` files
- `__pycache__/`
- Jupyter checkpoints
