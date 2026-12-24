"""Near-duplicate rows spanning train and test inflate the score for a memorising model."""

from __future__ import annotations

from src.leaks import duplicates


def test_duplicates_across_split_inflate(config, dataset):
    m = duplicates.measure(config, dataset)
    assert m.leaky > m.honest
    assert m.gap > 0.05, f"duplicate gap only {m.gap_points:.1f} pts"


def test_group_aware_split_closes_the_leak(config, dataset):
    # The honest, group-aware score is well below the plain-K-fold score.
    m = duplicates.measure(config, dataset)
    assert m.honest < m.leaky - 0.05
