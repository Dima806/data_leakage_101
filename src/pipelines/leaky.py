"""The obvious-order pipeline — the way almost everyone writes it the first time.

Encode the category by its whole-dataset target mean, keep the convenient ``future`` column,
and cross-validate on the raw rows (duplicates and all) with a plain stratified split.
Nothing errors, nothing warns, and the score is a lie. ``leaky_score`` applies whichever leaks
``config.leaks`` switches on, so the showpiece can stack all five.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..leaks.target_encoding import NaiveTargetEncoder
from .common import logistic, numeric_pipeline


def leaky_score(config: ArenaConfig, dataset: Dataset | None = None) -> float:
    """The inflated cross-validation score the obvious pipeline reports."""
    data = dataset or make_dataset(config)  # keep duplicates in
    switches = config.leaks
    columns = [data.frame[data.numeric_cols].to_numpy()]

    if switches.target_encoding:  # whole-dataset target mean (no out-of-fold)
        encoded = (
            NaiveTargetEncoder()
            .fit(data.frame[[data.categorical_col]], data.y)
            .transform(data.frame[[data.categorical_col]])
        )
        columns.append(encoded)
    if switches.temporal:  # keep the future feature
        columns.append(data.frame[[data.future_col]].to_numpy())

    X = np.column_stack(columns)
    # duplicates leak only if the split lets twins straddle it: a plain shuffled split does.
    cv = StratifiedKFold(config.evaluation.cv_folds, shuffle=True, random_state=config.seed)
    return float(cross_val_score(numeric_pipeline(logistic()), X, data.y, cv=cv).mean())
