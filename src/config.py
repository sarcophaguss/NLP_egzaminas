"""Configuration loader for the H01 project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load configuration dictionary from JSON file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_path(path_value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a project-relative path against PROJECT_ROOT."""
    p = Path(path_value)
    return p if p.is_absolute() else root / p
