"""Shared fixtures. The arena is seeded, so every assertion below is deterministic."""

from __future__ import annotations

import pytest

from src.config import ArenaConfig, load_config
from src.datasets import Dataset, make_dataset


@pytest.fixture(scope="session")
def config() -> ArenaConfig:
    return load_config()


@pytest.fixture(scope="session")
def dataset(config: ArenaConfig) -> Dataset:
    return make_dataset(config)
