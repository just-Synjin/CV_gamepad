"""Loading config.yaml and resolving paths from it."""

import sys
from pathlib import Path

import yaml

# The folder that holds config.yaml, models/ and data/: the repository when
# run from source, the folder of the .exe when built with PyInstaller
# (scripts/build_exe.py puts config.yaml and models/ next to the exe).
if getattr(sys, "frozen", False):
    REPO_ROOT = Path(sys.executable).resolve().parent
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    """Relative paths in the config are relative to REPO_ROOT."""
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path
