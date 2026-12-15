"""Configuration loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATHS = [
    Path("config/config.yaml"),
    Path("config/config.example.yaml"),
]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config with environment variable overrides."""
    paths = [Path(config_path)] if config_path else DEFAULT_CONFIG_PATHS
    config: dict[str, Any] = {}

    for path in paths:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            break

    # Environment overrides
    llm = config.setdefault("llm", {})
    if api_key := os.getenv("CB_LLM_API_KEY"):
        llm["api_key"] = api_key
    if base_url := os.getenv("CB_LLM_BASE_URL"):
        llm["base_url"] = base_url
    if model := os.getenv("CB_LLM_MODEL"):
        llm["model"] = model

    return config


def project_root() -> Path:
    """Resolve project root (where config/ lives)."""
    cwd = Path.cwd()
    if (cwd / "config").exists():
        return cwd
    # Fallback: package parent
    return Path(__file__).resolve().parents[3]
