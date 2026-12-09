"""Configuration loading and path resolution for AEGIS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the AEGIS repository root containing pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Could not locate repository root containing pyproject.toml")


def load_yaml_config(relative_path: str, repo_root: Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file relative to the repository root."""
    root = repo_root or find_repo_root()
    path = root / relative_path
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


def load_study_config(repo_root: Path | None = None) -> dict[str, Any]:
    """Load configs/study_config.yaml."""
    return load_yaml_config("configs/study_config.yaml", repo_root=repo_root)


def load_cost_model(repo_root: Path | None = None) -> dict[str, Any]:
    """Load configs/cost_model.yaml."""
    return load_yaml_config("configs/cost_model.yaml", repo_root=repo_root)
