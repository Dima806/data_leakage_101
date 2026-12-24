"""Selecting the best of many peeks inflates the reported number (the winner's curse).

Per seed the inflation is noisy (it is the *slow* leak), so we assert the mean across a few
seeds — exactly the honest way to state a small but real effect.
"""

from __future__ import annotations

import numpy as np

from src.leaks import test_set_tuning

SEEDS = [0, 1, 2, 3]


def test_tuning_inflates_on_average(config):
    gaps, leakies, honests = [], [], []
    for seed in SEEDS:
        m = test_set_tuning.measure(config.model_copy(update={"seed": seed}))
        gaps.append(m.gap)
        leakies.append(m.leaky)
        honests.append(m.honest)
    assert np.mean(leakies) > np.mean(honests)
    assert np.mean(gaps) > 0.01, f"mean tuning gap only {100 * np.mean(gaps):.2f} pts"


def test_best_peek_beats_the_ceiling(config):
    # The reported best score climbs above the planted ceiling — a number estimating nothing.
    m = test_set_tuning.measure(config.model_copy(update={"seed": 0}))
    assert m.leaky > config.data.honest_ceiling
