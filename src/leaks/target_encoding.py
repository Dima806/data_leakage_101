"""Leak 3 — target encoding without out-of-fold folds (the silent, high-value one).

Replace a categorical by its target mean computed on the *whole* dataset, then
cross-validate: every validation row's encoded value already contains its own label.
With high cardinality the encoded value is essentially a copy of the label. The fix is
out-of-fold (cross-fitted) encoding — scikit-learn's ``TargetEncoder`` does it for you.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..evaluation.gap import LeakMeasurement
from ..pipelines.common import logistic, numeric_transformer

# Fixed cross-fitting folds -> deterministic out-of-fold encoding (no deprecated random_state).
_OOF_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def _as_series(X) -> pd.Series:
    if isinstance(X, pd.DataFrame):
        return X.iloc[:, 0].reset_index(drop=True)
    return pd.Series(np.asarray(X).ravel())


class NaiveTargetEncoder(BaseEstimator, TransformerMixin):
    """Encode each category by its mean target. Fit on the whole dataset, it leaks."""

    def fit(self, X, y):
        s, target = _as_series(X), np.asarray(y)
        self.mapping_ = pd.DataFrame({"c": s, "y": target}).groupby("c")["y"].mean()
        self.global_ = float(target.mean())
        return self

    def transform(self, X):
        s = _as_series(X)
        return s.map(self.mapping_).fillna(self.global_).to_numpy().reshape(-1, 1)


def honest_encoder() -> TargetEncoder:
    """Out-of-fold target encoder (cross-fitted during fit) — the leak-proof version."""
    return TargetEncoder(target_type="binary", cv=_OOF_CV)


def measure(config: ArenaConfig, dataset: Dataset | None = None) -> LeakMeasurement:
    data = (dataset or make_dataset(config)).dedup()
    cols, y = data.numeric_cols, data.y
    cv = StratifiedKFold(config.evaluation.cv_folds, shuffle=True, random_state=config.seed)

    # LEAKY: encode the category on ALL rows, then cross-validate.
    encoded_all = (
        NaiveTargetEncoder()
        .fit(data.frame[[data.categorical_col]], y)
        .transform(data.frame[[data.categorical_col]])
    )
    leaky_X = np.column_stack([data.frame[cols].to_numpy(), encoded_all])
    leaky = cross_val_score(
        Pipeline([*numeric_transformer().steps, ("m", logistic())]), leaky_X, y, cv=cv
    ).mean()

    # HONEST: out-of-fold encoding fit inside each fold.
    pre = ColumnTransformer(
        [
            ("num", numeric_transformer(), cols),
            ("te", honest_encoder(), [data.categorical_col]),
        ]
    )
    honest = cross_val_score(
        Pipeline([("pre", pre), ("m", logistic())]),
        data.frame[[*cols, data.categorical_col]],
        y,
        cv=cv,
    ).mean()

    return LeakMeasurement(
        name="target encoding (no OOF)",
        leaky=float(leaky),
        honest=float(honest),
        ceiling=data.honest_ceiling,
        model="LogisticRegression",
        note="whole-dataset target mean vs out-of-fold encoding",
    )
