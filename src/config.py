"""Typed configuration for the arena, loaded from ``config/settings.yaml``.

One seed drives all randomness; the honest ceiling is planted here, not estimated.
Nothing in the library hard-codes a sample size, seed, or leak toggle — it reads this.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YAML = REPO_ROOT / "config" / "settings.yaml"


class DataConfig(BaseModel):
    """Knobs for the synthetic generator (main regime)."""

    n_samples: int = 5000
    n_informative: int = 6
    n_noise: int = 6
    honest_ceiling: float = 0.72
    n_categories: int = 2500
    duplicate_rate: float = 0.4
    missing_rate: float = 0.08
    future_noise: float = 0.2


class EvalConfig(BaseModel):
    cv_folds: int = 5
    test_size: float = 0.25


class LeakSwitches(BaseModel):
    """Which leaks are ON for the stacked showpiece."""

    preprocessing: bool = True
    target_encoding: bool = True
    temporal: bool = True
    duplicates: bool = True
    test_set_tuning: bool = True


class TuningConfig(BaseModel):
    trials: int = 200
    consult_size: int = 80


class WideConfig(BaseModel):
    """High-dimensional p > n regime for the selection-before-split leak."""

    n_samples: int = 250
    n_noise: int = 400
    select_k: int = 10


class ArenaConfig(BaseSettings):
    """Top-level config. Loadable from YAML or constructed with defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ARENA_", env_nested_delimiter="__", extra="ignore"
    )

    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    leaks: LeakSwitches = Field(default_factory=LeakSwitches)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    wide: WideConfig = Field(default_factory=WideConfig)


def load_config(path: str | Path | None = None) -> ArenaConfig:
    """Load the arena config from a YAML file (defaults to ``config/settings.yaml``)."""
    path = Path(path) if path is not None else DEFAULT_YAML
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    return ArenaConfig(**(raw or {}))
