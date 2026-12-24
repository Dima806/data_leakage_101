"""Detectors: simple, practical heuristics that flag each leak — a checklist you can run.

The two data-driven detectors (a suspiciously perfect feature, duplicate rows across folds)
run on any dataset. The two procedural ones (a step fit outside the split, the test score
consulted during selection) are facts about *how the pipeline was built*, so they take that
as input. Together they are the audit view.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


@dataclass
class DetectionResult:
    leak: str
    fired: bool
    reason: str
    evidence: float | None = None

    def __str__(self) -> str:
        mark = "FIRED" if self.fired else "clear"
        extra = f" (evidence={self.evidence})" if self.evidence is not None else ""
        return f"[{mark:>5}] {self.leak}: {self.reason}{extra}"


def _single_feature_auc(values: np.ndarray, y: np.ndarray) -> float:
    col = np.nan_to_num(np.asarray(values, dtype=float), nan=float(np.nanmedian(values)))
    auc = roc_auc_score(y, col)
    return float(max(auc, 1.0 - auc))  # orientation-free


def suspicious_features(
    features: pd.DataFrame, y: np.ndarray, threshold: float = 0.9
) -> DetectionResult:
    """Flag any single feature that predicts the target almost perfectly on its own.

    Catches both a future-information feature and a naively target-encoded column.
    """
    aucs = {c: _single_feature_auc(features[c].to_numpy(), y) for c in features.columns}
    worst = max(aucs, key=lambda c: aucs[c])
    top = aucs[worst]
    return DetectionResult(
        leak="suspiciously perfect feature",
        fired=top >= threshold,
        reason=f"highest single-feature AUC is '{worst}'",
        evidence=round(top, 3),
    )


def duplicate_overlap(features: pd.DataFrame, threshold: float = 0.0) -> DetectionResult:
    """Flag rows that are exact duplicates (by feature hash) — they can straddle a split."""
    dup_fraction = float(features.duplicated(keep=False).mean())
    return DetectionResult(
        leak="duplicate rows across folds",
        fired=dup_fraction > threshold,
        reason="fraction of rows sharing an identical feature hash",
        evidence=round(dup_fraction, 3),
    )


def preprocessing_fit_before_split(fit_outside_split: bool) -> DetectionResult:
    """Flag any learning step fit on data outside the training fold."""
    return DetectionResult(
        leak="step fit before the split",
        fired=fit_outside_split,
        reason="a transform was fit on data outside the training fold"
        if fit_outside_split
        else "every learning step is inside the pipeline",
    )


def test_set_consulted(n_consultations: int) -> DetectionResult:
    """Flag selection decisions that read the held-out score more than once."""
    return DetectionResult(
        leak="test score consulted during selection",
        fired=n_consultations > 1,
        reason=f"held-out score was read {n_consultations} time(s) during selection",
        evidence=float(n_consultations),
    )
