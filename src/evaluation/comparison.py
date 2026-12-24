"""The arena harness: measure every leak, run the showpiece, and audit a leaky setup."""

from __future__ import annotations

from ..config import ArenaConfig
from ..datasets import Dataset, make_dataset
from ..leaks import duplicates, preprocessing, target_encoding, temporal, test_set_tuning
from ..leaks.target_encoding import NaiveTargetEncoder
from ..pipelines.honest import honest_score
from ..pipelines.leaky import leaky_score
from .detect import (
    DetectionResult,
    duplicate_overlap,
    preprocessing_fit_before_split,
    suspicious_features,
    test_set_consulted,
)
from .gap import LeakMeasurement


def run_all_leaks(config: ArenaConfig, dataset: Dataset | None = None) -> list[LeakMeasurement]:
    """Measure all five leaks (notebook order). Shares one main dataset where possible."""
    data = dataset or make_dataset(config)
    return [
        preprocessing.measure(config),
        target_encoding.measure(config, data),
        temporal.measure(config, data),
        duplicates.measure(config, data),
        test_set_tuning.measure(config),
    ]


def showpiece(config: ArenaConfig, dataset: Dataset | None = None) -> LeakMeasurement:
    """All leaks stacked: the obvious pipeline vs the leak-proof one (the 99% vs 72% story)."""
    data = dataset or make_dataset(config)
    return LeakMeasurement(
        name="all leaks (showpiece)",
        leaky=leaky_score(config, data),
        honest=honest_score(config, data),
        ceiling=config.data.honest_ceiling,
        model="LogisticRegression",
        note="obvious-order pipeline vs split-first, fit-in-fold, touch-test-once",
    )


def audit(config: ArenaConfig, dataset: Dataset | None = None) -> list[DetectionResult]:
    """Run the detector checklist against a fully leaky configuration; each one should fire."""
    data = dataset or make_dataset(config)
    y = data.y

    audited = data.frame[data.numeric_cols].copy()
    audited["cat_target_mean"] = (
        NaiveTargetEncoder()
        .fit(data.frame[[data.categorical_col]], y)
        .transform(data.frame[[data.categorical_col]])
        .ravel()
    )
    audited["future"] = data.frame[data.future_col]

    return [
        suspicious_features(audited, y),
        duplicate_overlap(data.frame[data.numeric_cols]),
        preprocessing_fit_before_split(fit_outside_split=True),
        test_set_consulted(config.tuning.trials),
    ]
