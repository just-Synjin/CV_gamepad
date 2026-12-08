"""Loading config.yaml and resolving paths from it."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    """Relative paths in the config are relative to the repository root."""
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path
