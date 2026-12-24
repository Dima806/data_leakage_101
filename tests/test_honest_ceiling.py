"""The leak-proof pipeline recovers the planted difficulty — and no more."""

from __future__ import annotations

from src.pipelines.honest import honest_score


def test_honest_pipeline_matches_planted_ceiling(config, dataset):
    honest = honest_score(config, dataset)
    ceiling = config.data.honest_ceiling
    # The honest estimate sits at the planted ceiling within finite-sample tolerance.
    assert abs(honest - ceiling) < 0.035, f"honest {honest:.3f} vs planted {ceiling:.3f}"


def test_honest_pipeline_does_not_exceed_ceiling_by_much(config, dataset):
    # An honest pipeline cannot meaningfully beat the Bayes ceiling; if it does, something leaks.
    assert honest_score(config, dataset) <= config.data.honest_ceiling + 0.02
