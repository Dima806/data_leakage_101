"""The arena's instruments: the gap meter, the detectors, and the comparison harness."""

from .comparison import audit, run_all_leaks, showpiece
from .detect import DetectionResult, duplicate_overlap, suspicious_features
from .gap import LeakMeasurement, summarize

__all__ = [
    "LeakMeasurement",
    "summarize",
    "DetectionResult",
    "suspicious_features",
    "duplicate_overlap",
    "run_all_leaks",
    "showpiece",
    "audit",
]
