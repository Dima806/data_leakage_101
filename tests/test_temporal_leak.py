"""A future-information feature inflates the score to near-perfect."""

from __future__ import annotations

from src.leaks import temporal


def test_future_feature_is_near_perfect(config, dataset):
    m = temporal.measure(config, dataset)
    assert m.leaky > 0.95, f"future-feature score only {m.leaky:.3f}"
    assert m.gap > 0.15, f"temporal gap only {m.gap_points:.1f} pts"


def test_dropping_future_returns_to_ceiling(config, dataset):
    m = temporal.measure(config, dataset)
    assert abs(m.honest - config.data.honest_ceiling) < 0.035
