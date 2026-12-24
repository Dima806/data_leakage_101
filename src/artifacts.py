"""Save notebook outputs as durable artifacts: figures as PNG, numbers/text as JSON.

Every figure a notebook draws is written under ``outputs/figures/`` and every number or
claim behind it under ``outputs/data/``, so the Medium article and the Streamlit app can be
rebuilt from artifacts without re-running the notebooks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import REPO_ROOT

FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
DATA_DIR = REPO_ROOT / "outputs" / "data"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _round(obj: Any, ndigits: int = 4) -> Any:
    """Recursively round floats so JSON diffs stay stable and readable."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, ndigits) for v in obj]
    if hasattr(obj, "item"):  # numpy scalars
        return _round(obj.item(), ndigits)
    return obj


def save_json(obj: dict[str, Any], name: str, ndigits: int = 4) -> Path:
    """Write ``obj`` to ``outputs/data/<name>.json`` (floats rounded)."""
    ensure_dir(DATA_DIR)
    path = DATA_DIR / (name if name.endswith(".json") else f"{name}.json")
    path.write_text(json.dumps(_round(obj, ndigits), indent=2, sort_keys=False) + "\n")
    return path


def save_fig(fig, name: str, dpi: int = 150) -> Path:
    """Write a matplotlib figure to ``outputs/figures/<name>.png`` (tight, readable)."""
    ensure_dir(FIGURES_DIR)
    path = FIGURES_DIR / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path
