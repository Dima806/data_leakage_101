"""Shared building blocks for both pipelines and for every leak's measurement.

Kept dependency-free of the leak modules so nothing imports in a circle.
"""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# The arena's canonical estimator: it matches the planted linear Bayes boundary, so the
# honest pipeline reaches the ceiling and no more.
LOGISTIC_MAX_ITER = 2000


def logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=LOGISTIC_MAX_ITER)


def memoriser(seed: int = 0) -> DecisionTreeClassifier:
    """An unbounded tree — it can memorise individual rows, which is why duplicates leak."""
    return DecisionTreeClassifier(random_state=seed)


def numeric_transformer() -> Pipeline:
    """Impute then scale — the learning steps that MUST be fit inside the split."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])


def numeric_pipeline(estimator) -> Pipeline:
    """Impute + scale + estimator, as one object fit entirely inside each fold."""
    return Pipeline([*numeric_transformer().steps, ("model", estimator)])
