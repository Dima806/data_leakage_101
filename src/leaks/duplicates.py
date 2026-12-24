"""Leak 4b — near-duplicate rows spanning train and test.

When a row appears in both train and test, a model that can memorise individual rows (an
unbounded tree, k-NN) is scored on rows it effectively already saw — including their label
noise. A plain K-fold lets twins straddle the fold boundary; the fix is to keep twins
together with a group-aware split (or to deduplicate before splitting).
"""

from __future__ import annotations

from sklearn.model_selection import GroupKFold, KFold, cross_val_score

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..evaluation.gap import LeakMeasurement
from ..pipelines.common import memoriser, numeric_pipeline


def measure(config: ArenaConfig, dataset: Dataset | None = None) -> LeakMeasurement:
    data = dataset or make_dataset(config)
    cols, y, groups = data.numeric_cols, data.y, data.groups
    folds = config.evaluation.cv_folds
    estimator = numeric_pipeline(memoriser(config.seed))

    # LEAKY: plain shuffled K-fold — duplicated rows land on both sides of the split.
    leaky = cross_val_score(
        estimator,
        data.frame[cols],
        y,
        cv=KFold(folds, shuffle=True, random_state=config.seed),
    ).mean()
    # HONEST: group-aware folds keep every row and its twin in the same fold.
    honest = cross_val_score(
        estimator,
        data.frame[cols],
        y,
        cv=GroupKFold(folds),
        groups=groups,
    ).mean()

    return LeakMeasurement(
        name="duplicates across split",
        leaky=float(leaky),
        honest=float(honest),
        ceiling=data.honest_ceiling,
        model="DecisionTree",
        note="plain K-fold vs group-aware folds; the model memorises its twin",
    )
