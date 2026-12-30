"""Configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its dictionary contents."""
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def load_config(name: str) -> dict[str, Any]:
    """Load a configuration file from configs/ by name (with or without .yaml)."""
    filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
    return load_yaml(ROOT / "configs" / filename)
