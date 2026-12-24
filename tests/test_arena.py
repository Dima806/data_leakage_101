"""Smoke tests for config, the generator, and the gap meter."""

from __future__ import annotations

from src.datasets import solve_beta
from src.evaluation.comparison import run_all_leaks, showpiece
from src.evaluation.gap import LeakMeasurement, summarize


def test_config_loads(config):
    assert config.seed == 42
    assert 0.5 < config.data.honest_ceiling < 1.0


def test_dataset_shapes(config, dataset):
    expected = config.data.n_samples + round(config.data.duplicate_rate * config.data.n_samples)
    assert len(dataset.frame) == expected
    assert len(dataset.dedup().frame) == config.data.n_samples
    assert dataset.target_col in dataset.frame
    assert set(dataset.numeric_cols).issubset(dataset.frame.columns)


def test_solve_beta_hits_target_bayes_accuracy():
    import numpy as np

    beta = solve_beta(0.72)
    z = np.random.default_rng(1).standard_normal(200_000)
    p = 1 / (1 + np.exp(-beta * z))
    assert abs(float(np.mean(np.maximum(p, 1 - p))) - 0.72) < 0.005


def test_gap_meter_math():
    m = LeakMeasurement("x", leaky=0.99, honest=0.72, ceiling=0.72, model="m")
    assert abs(m.gap - 0.27) < 1e-9
    assert abs(m.gap_points - 27.0) < 1e-9


def test_summary_is_sorted_by_gap(config, dataset):
    table = summarize([*run_all_leaks(config, dataset), showpiece(config, dataset)])
    assert list(table["gap_points"]) == sorted(table["gap_points"], reverse=True)
    assert len(table) == 6
