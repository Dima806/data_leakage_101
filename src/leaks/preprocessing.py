"""Leak 2 — a learning step fit before the split.

Two faces of the same mistake:

* **Unsupervised (scaler/imputer).** On a random i.i.d. split this barely leaks — the
  train-only statistics are almost identical to the whole-data statistics. That is the trap:
  it feels harmless, so people do it everywhere. ``scaler_myth`` measures it (~0 points).
* **Supervised (feature selection by the target).** The classic ESL "wrong way to do
  cross-validation": pick the features most correlated with ``y`` on the whole dataset, then
  cross-validate. Every validation fold's features were chosen using its own labels, so the
  score is badly inflated — especially when features outnumber samples. ``measure`` reports
  this one.

The fix for both: put every learning step inside the ``Pipeline`` so it is fit per fold.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset, make_wide_dataset
from ..evaluation.gap import LeakMeasurement
from ..pipelines.common import logistic, numeric_transformer


def scaler_myth(config: ArenaConfig, dataset: Dataset | None = None) -> tuple[float, float]:
    """Fit a scaler/imputer on all data vs inside the fold — the (tiny) gap on i.i.d. data."""
    data = (dataset or make_dataset(config)).dedup()
    cols, y = data.numeric_cols, data.y
    cv = StratifiedKFold(config.evaluation.cv_folds, shuffle=True, random_state=config.seed)

    pre = numeric_transformer()
    leaky_X = pre.fit_transform(data.frame[cols])  # fit on ALL rows, then CV
    leaky = cross_val_score(logistic(), leaky_X, y, cv=cv).mean()
    honest = cross_val_score(
        Pipeline([*pre.steps, ("m", logistic())]), data.frame[cols], y, cv=cv
    ).mean()
    return float(leaky), float(honest)


def measure(config: ArenaConfig, wide: Dataset | None = None) -> LeakMeasurement:
    data = wide or make_wide_dataset(config)
    X, y = data.frame[data.numeric_cols].to_numpy(), data.y
    k = config.wide.select_k
    cv = StratifiedKFold(config.evaluation.cv_folds, shuffle=True, random_state=config.seed)

    # LEAKY: select the k best features on ALL data, then cross-validate on them.
    selected = SelectKBest(f_classif, k=k).fit(np.nan_to_num(X), y).transform(np.nan_to_num(X))
    leaky = cross_val_score(
        Pipeline([*numeric_transformer().steps, ("m", logistic())]), selected, y, cv=cv
    ).mean()
    # HONEST: selection lives inside the pipeline, re-fit on each training fold.
    honest = cross_val_score(
        Pipeline(
            [*numeric_transformer().steps, ("sel", SelectKBest(f_classif, k=k)), ("m", logistic())]
        ),
        X,
        y,
        cv=cv,
    ).mean()

    return LeakMeasurement(
        name="preprocessing before split",
        leaky=float(leaky),
        honest=float(honest),
        ceiling=data.honest_ceiling,
        model="LogisticRegression",
        note=f"feature selection fit before the split (p={X.shape[1]} > n={X.shape[0]})",
    )
