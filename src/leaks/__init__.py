"""The five leaks, each a reproducible switch with a ``measure(config)`` entry point.

Each ``measure`` returns a :class:`~src.evaluation.gap.LeakMeasurement`: leaky score, honest
score, the planted ceiling, and the gap in points.
"""

from . import duplicates, preprocessing, target_encoding, temporal, test_set_tuning
from .target_encoding import NaiveTargetEncoder, honest_encoder

# Ordered as the notebooks introduce them.
LEAK_MODULES = {
    "preprocessing before split": preprocessing,
    "target encoding (no OOF)": target_encoding,
    "temporal (future info)": temporal,
    "duplicates across split": duplicates,
    "tuning on the test set": test_set_tuning,
}

__all__ = [
    "preprocessing",
    "target_encoding",
    "temporal",
    "duplicates",
    "test_set_tuning",
    "NaiveTargetEncoder",
    "honest_encoder",
    "LEAK_MODULES",
]
