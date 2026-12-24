"""Naive mean-target encoding inflates the score; out-of-fold encoding fixes it."""

from __future__ import annotations

from src.leaks import target_encoding


def test_naive_target_encoding_inflates(config, dataset):
    m = target_encoding.measure(config, dataset)
    assert m.leaky > m.honest
    assert m.gap > 0.05, f"target-encoding gap only {m.gap_points:.1f} pts"


def test_out_of_fold_returns_to_ceiling(config, dataset):
    m = target_encoding.measure(config, dataset)
    # The honest (out-of-fold) score finds no real signal in a category independent of y.
    assert abs(m.honest - config.data.honest_ceiling) < 0.035
