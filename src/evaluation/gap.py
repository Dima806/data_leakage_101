"""The gap meter: the leaky score minus the honest score, in the metric's own units.

This is the arena's headline instrument. A leak is not described with an adjective
("inflated") but with a number ("+27 points"). ``LeakMeasurement`` carries both scores, the
planted ceiling, and the model used, so every claim is reproducible and comparable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class LeakMeasurement:
    """One leak, measured: the leaky score, the honest score, and the gap between them."""

    name: str
    leaky: float
    honest: float
    ceiling: float
    model: str
    note: str = ""

    @property
    def gap(self) -> float:
        """Leaky minus honest, in the metric's units (here, accuracy)."""
        return self.leaky - self.honest

    @property
    def gap_points(self) -> float:
        """The size of the lie, in points of accuracy."""
        return 100.0 * self.gap

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gap"] = self.gap
        d["gap_points"] = round(self.gap_points, 2)
        return d

    def __str__(self) -> str:
        return (
            f"{self.name:>22}: leaky {self.leaky:5.1%} | honest {self.honest:5.1%} "
            f"| gap {self.gap_points:+5.1f} pts  ({self.model})"
        )


def summarize(measurements: list[LeakMeasurement]) -> pd.DataFrame:
    """Tabulate measurements into a tidy frame (one row per leak), sorted by gap."""
    frame = pd.DataFrame([m.to_dict() for m in measurements])
    return frame.sort_values("gap_points", ascending=False).reset_index(drop=True)
