"""Leak 5 — tuning on the test set (the slow leak).

Fit many equivalent models and keep the one that scores best on a set you consult over and
over. The winner is chosen by luck, not skill, so its score on that set is optimistic — the
"winner's curse." Report it and you report a number that no longer estimates anything. The
fix: consult the held-out set exactly once, after selection is finished.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..evaluation.gap import LeakMeasurement
from ..pipelines.common import logistic, numeric_pipeline


def _fit_trials(config: ArenaConfig):
    """Fit K bootstrap models (all ~equally good) and score each on a small consulted set.

    Returns (consulted_scores, fit_models, fresh_X, fresh_y, best_sub_indices, ceiling).
    """
    data = make_dataset(config).dedup()
    X, y = data.frame[data.numeric_cols].to_numpy(), data.y
    x_train, x_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=config.seed, stratify=y
    )
    x_consult, x_fresh, y_consult, y_fresh = train_test_split(
        x_rest,
        y_rest,
        train_size=config.tuning.consult_size,
        random_state=config.seed,
        stratify=y_rest,
    )
    rng = np.random.default_rng(config.seed + 1000)
    scores, models = [], []
    for _ in range(config.tuning.trials):
        idx = rng.integers(0, len(x_train), size=len(x_train))  # bootstrap resample
        model = numeric_pipeline(logistic()).fit(x_train[idx], y_train[idx])
        scores.append(float((model.predict(x_consult) == y_consult).mean()))
        models.append(model)
    return np.array(scores), models, x_fresh, y_fresh, data.honest_ceiling


def tuning_creep(config: ArenaConfig) -> tuple[np.ndarray, np.ndarray]:
    """Running best consulted score as the number of peeks grows (for the creep figure)."""
    scores, *_ = _fit_trials(config)
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(scores))
    running_best = np.maximum.accumulate(scores[order])
    return np.arange(1, len(scores) + 1), running_best


def measure(config: ArenaConfig, dataset: Dataset | None = None) -> LeakMeasurement:
    scores, models, x_fresh, y_fresh, ceiling = _fit_trials(config)
    best = int(np.argmax(scores))
    leaky = float(scores[best])  # reported best-on-the-consulted-set score
    honest = float((models[best].predict(x_fresh) == y_fresh).mean())  # fresh set, touched once

    return LeakMeasurement(
        name="tuning on the test set",
        leaky=leaky,
        honest=honest,
        ceiling=ceiling,
        model="LogisticRegression",
        note=f"best of {config.tuning.trials} peeks vs a held-out set touched once",
    )
