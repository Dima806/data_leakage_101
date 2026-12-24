"""Fitting a learning step before the split inflates the score — badly when it is supervised."""

from __future__ import annotations

from src.leaks import preprocessing


def test_selection_before_split_inflates(config):
    m = preprocessing.measure(config)
    assert m.leaky > m.honest
    assert m.gap > 0.02, f"selection-before-split gap only {m.gap_points:.1f} pts"


def test_unsupervised_scaler_barely_leaks(config, dataset):
    # The myth-buster: on an i.i.d. random split, scaling before the split is nearly harmless.
    leaky, honest = preprocessing.scaler_myth(config, dataset)
    assert abs(leaky - honest) < 0.02, f"scaler 'leak' was {100 * (leaky - honest):.2f} pts"
