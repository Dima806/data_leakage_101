"""Each detector fires on the leak it is meant to catch — and stays quiet on clean data."""

from __future__ import annotations

from src.evaluation import comparison
from src.evaluation.detect import duplicate_overlap, suspicious_features


def test_audit_fires_every_detector(config, dataset):
    results = comparison.audit(config, dataset)
    assert all(r.fired for r in results), [str(r) for r in results if not r.fired]


def test_clean_features_do_not_trip_detectors(config, dataset):
    clean = dataset.dedup().frame[dataset.numeric_cols]
    # No single ordinary feature is suspiciously perfect...
    assert not suspicious_features(clean, dataset.dedup().y).fired
    # ...and the deduplicated rows carry no exact duplicates.
    assert not duplicate_overlap(clean).fired
