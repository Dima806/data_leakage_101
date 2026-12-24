"""The leak-proof pipeline: split first, fit every learning step inside the fold, touch test once.

The correct pattern is also the least code — one ``Pipeline`` whose every data-learning step
(impute, scale, out-of-fold encode) is re-fit on each training fold. Evaluated with
group-aware folds on deduplicated rows and with the future feature dropped, it recovers the
planted ceiling and no more.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..leaks.target_encoding import honest_encoder
from .common import logistic, numeric_transformer


def build_honest_pipeline(numeric_cols: list[str], categorical_col: str) -> Pipeline:
    """THE rule as one object: impute+scale numeric, out-of-fold encode the category, classify."""
    pre = ColumnTransformer(
        [
            ("numeric", numeric_transformer(), numeric_cols),
            ("categorical", honest_encoder(), [categorical_col]),
        ]
    )
    return Pipeline([("prepare", pre), ("model", logistic())])


def honest_score(config: ArenaConfig, dataset: Dataset | None = None) -> float:
    """Leak-free estimate: deduplicated, group-aware folds, no future feature."""
    data = (dataset or make_dataset(config)).dedup()
    pipeline = build_honest_pipeline(data.numeric_cols, data.categorical_col)
    features = data.frame[[*data.numeric_cols, data.categorical_col]]
    scores = cross_val_score(
        pipeline,
        features,
        data.y,
        cv=GroupKFold(config.evaluation.cv_folds),
        groups=data.groups,
    )
    return float(scores.mean())
