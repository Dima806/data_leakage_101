"""Generate synthetic data whose Bayes-optimal accuracy is *set*, not estimated.

The trick: draw a latent score ``z`` from the informative features, standardise it, and draw
labels ``y ~ Bernoulli(sigmoid(beta * z))``. The Bayes classifier is ``1[z > 0]`` and its
accuracy is ``E[max(p, 1-p)]``. We solve ``beta`` once so that accuracy equals the planted
ceiling (e.g. 0.72). A correctly-fit logistic model recovers this ceiling and no more — so any
score above it is leakage, measured in points.

The frame also carries the ingredients every leak needs:
  * a high-cardinality ``cat`` column (independent of ``y``) for the target-encoding leak,
  * a ``future`` column (a noisy copy of ``y``) for the temporal leak,
  * duplicated rows sharing a ``group`` id for the duplicate leak,
  * missing values in a few numeric columns for the imputation story.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import ArenaConfig


@lru_cache(maxsize=32)
def solve_beta(target_ceiling: float, n: int = 400_000, seed: int = 0) -> float:
    """Find the logit scale whose Bayes accuracy equals ``target_ceiling``.

    Bayes accuracy is monotone increasing in ``beta``, so a bisection converges fast.
    Computed against a standard-normal latent, so it is independent of the problem's seed.
    """
    z = np.random.default_rng(seed).standard_normal(n)

    def bayes_accuracy(beta: float) -> float:
        p = 1.0 / (1.0 + np.exp(-beta * z))
        return float(np.mean(np.maximum(p, 1.0 - p)))

    lo, hi = 1e-3, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if bayes_accuracy(mid) < target_ceiling:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


@dataclass
class Dataset:
    """A generated problem plus the metadata the leaks and detectors need."""

    frame: pd.DataFrame
    numeric_cols: list[str]
    categorical_col: str
    future_col: str
    group_col: str
    target_col: str
    honest_ceiling: float
    beta: float

    @property
    def y(self) -> np.ndarray:
        return self.frame[self.target_col].to_numpy()

    @property
    def groups(self) -> np.ndarray:
        return self.frame[self.group_col].to_numpy()

    def features(self, *, include_future: bool = False, include_cat: bool = False) -> pd.DataFrame:
        """Return the feature frame, optionally with the leaky ``future``/``cat`` columns."""
        cols = list(self.numeric_cols)
        if include_cat:
            cols.append(self.categorical_col)
        if include_future:
            cols.append(self.future_col)
        return self.frame[cols].copy()

    def dedup(self) -> Dataset:
        """A duplicate-free view: keep one row per group (the honest, independent rows)."""
        deduped = self.frame.drop_duplicates(subset=self.group_col, keep="first").reset_index(
            drop=True
        )
        return Dataset(
            frame=deduped,
            numeric_cols=self.numeric_cols,
            categorical_col=self.categorical_col,
            future_col=self.future_col,
            group_col=self.group_col,
            target_col=self.target_col,
            honest_ceiling=self.honest_ceiling,
            beta=self.beta,
        )


def _base_frame(
    rng: np.random.Generator,
    n_samples: int,
    n_informative: int,
    n_noise: int,
    beta: float,
    n_categories: int,
    missing_rate: float,
    future_noise: float,
) -> tuple[pd.DataFrame, list[str]]:
    x_inf = rng.standard_normal((n_samples, n_informative))
    weights = rng.standard_normal(n_informative)
    z = x_inf @ weights
    z = (z - z.mean()) / z.std()  # standardise so the solved beta applies
    p = 1.0 / (1.0 + np.exp(-beta * z))
    y = (rng.random(n_samples) < p).astype(int)

    x_noise = rng.standard_normal((n_samples, n_noise))
    numeric_cols = [f"num_{i}" for i in range(n_informative + n_noise)]
    frame = pd.DataFrame(np.hstack([x_inf, x_noise]), columns=numeric_cols)

    # high-cardinality categorical, independent of y: naive target encoding memorises it,
    # out-of-fold encoding (correctly) finds no signal.
    frame["cat"] = rng.integers(0, n_categories, size=n_samples).astype(str)
    # a feature you could only know AFTER the outcome.
    frame["future"] = y + rng.normal(0.0, future_noise, size=n_samples)
    frame["group"] = np.arange(n_samples)
    frame["y"] = y

    for col in numeric_cols[: min(4, len(numeric_cols))]:
        frame.loc[rng.random(n_samples) < missing_rate, col] = np.nan
    return frame, numeric_cols


def make_dataset(config: ArenaConfig) -> Dataset:
    """Main-regime dataset: modest planted signal, plus every leak's raw ingredient."""
    d = config.data
    beta = solve_beta(d.honest_ceiling)
    rng = np.random.default_rng(config.seed)
    frame, numeric_cols = _base_frame(
        rng,
        d.n_samples,
        d.n_informative,
        d.n_noise,
        beta,
        d.n_categories,
        d.missing_rate,
        d.future_noise,
    )
    if d.duplicate_rate > 0:
        n_dup = int(round(d.duplicate_rate * d.n_samples))
        dups = frame.iloc[rng.integers(0, d.n_samples, size=n_dup)].copy()
        frame = pd.concat([frame, dups], ignore_index=True)
        frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    return Dataset(frame, numeric_cols, "cat", "future", "group", "y", d.honest_ceiling, beta)


def make_wide_dataset(config: ArenaConfig) -> Dataset:
    """High-dimensional p > n regime (no duplicates) for the selection-before-split leak."""
    d, w = config.data, config.wide
    beta = solve_beta(d.honest_ceiling)
    rng = np.random.default_rng(config.seed)
    frame, numeric_cols = _base_frame(
        rng,
        w.n_samples,
        d.n_informative,
        w.n_noise,
        beta,
        d.n_categories,
        0.0,
        d.future_noise,
    )
    return Dataset(frame, numeric_cols, "cat", "future", "group", "y", d.honest_ceiling, beta)
