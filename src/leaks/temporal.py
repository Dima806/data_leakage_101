"""Leak 4a — temporal / future information.

A feature you could only know *after* the outcome (here, a noisy copy of the label) drives
the score to near-perfect. There is no in-fold fix: the only fix is to drop it. Ask of every
feature, "could I know this at prediction time?" For genuinely temporal data, evaluate with a
forward-chaining split so training never sees the future.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..evaluation.gap import LeakMeasurement
from ..pipelines.common import logistic, numeric_transformer


def forward_chaining_splits(n: int, folds: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits over time-ordered rows: train on the past, test on the future."""
    bounds = np.linspace(0, n, folds + 2, dtype=int)
    for k in range(1, folds + 1):
        train = np.arange(0, bounds[k])
        test = np.arange(bounds[k], bounds[k + 1])
        if len(test):
            yield train, test


def measure(config: ArenaConfig, dataset: Dataset | None = None) -> LeakMeasurement:
    data = (dataset or make_dataset(config)).dedup()
    cols, y = data.numeric_cols, data.y
    cv = StratifiedKFold(config.evaluation.cv_folds, shuffle=True, random_state=config.seed)
    estimator = Pipeline([*numeric_transformer().steps, ("m", logistic())])

    # LEAKY: include the future feature. HONEST: use only features knowable at prediction time.
    leaky = cross_val_score(estimator, data.features(include_future=True), y, cv=cv).mean()
    honest = cross_val_score(estimator, data.frame[cols], y, cv=cv).mean()

    return LeakMeasurement(
        name="temporal (future info)",
        leaky=float(leaky),
        honest=float(honest),
        ceiling=data.honest_ceiling,
        model="LogisticRegression",
        note="a feature knowable only after the outcome; the fix is to drop it",
    )
