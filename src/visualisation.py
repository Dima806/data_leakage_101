"""Readable, colourblind-safe figures for the arena (matplotlib, saved as PNG).

Palette is Okabe–Ito. The leaky score is always vermillion (the lie), the honest score
bluish-green (the truth), and the planted ceiling a dashed grey line. Every bar is labelled
with its value so a figure is legible without a data table.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluation.detect import DetectionResult
from .evaluation.gap import LeakMeasurement

LEAKY = "#D55E00"  # vermillion — the inflated score
HONEST = "#009E73"  # bluish-green — the leak-free score
CEILING = "#444444"  # the planted truth
REAL = "#0072B2"  # blue — real signal
LEAKED = "#E69F00"  # orange — leaked signal


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "legend.frameon": False,
        }
    )


set_style()


def _wrap(labels: list[str], width: int = 16) -> list[str]:
    return ["\n".join(textwrap.wrap(x, width)) for x in labels]


def _ceiling_line(ax, ceiling: float) -> None:
    ax.axhline(ceiling, ls="--", lw=1.6, color=CEILING, zorder=1)
    # Label just above the line at the right edge (blended transform: x in axes, y in data).
    ax.text(
        0.995,
        ceiling + 0.012,
        f"planted ceiling {ceiling:.0%}",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="right",
        color=CEILING,
        fontsize=9.5,
    )


def leaky_vs_honest(measurement: LeakMeasurement, title: str | None = None):
    """Two bars (leaky vs honest) with the planted ceiling and the gap called out."""
    m = measurement
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    bars = ax.bar([0, 1], [m.leaky, m.honest], width=0.6, color=[LEAKY, HONEST], zorder=2)
    ax.set_xticks([0, 1], ["leaky\n(reported)", "honest\n(leak-free)"])
    # Value labels sit inside the bars (white) so the space above stays free for the ceiling line.
    for b, v in zip(bars, [m.leaky, m.honest], strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v - 0.045,
            f"{v:.1%}",
            ha="center",
            va="top",
            color="white",
            fontweight="bold",
            fontsize=12.5,
        )
    _ceiling_line(ax, m.ceiling)
    # Double-headed arrow between the bar tops, sitting in the empty gap between the bars.
    lo, hi = sorted((m.leaky, m.honest))
    ax.annotate(
        "",
        xy=(0.5, hi),
        xytext=(0.5, lo),
        arrowprops={"arrowstyle": "<->", "color": LEAKY, "lw": 1.8},
    )
    ax.text(
        0.57,
        (lo + hi) / 2,
        f"+{m.gap_points:.1f} pts",
        color=LEAKY,
        fontweight="bold",
        va="center",
        ha="left",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": LEAKY, "alpha": 0.9},
    )
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("accuracy")
    ax.set_title(title or m.name, pad=12)
    ax.margins(x=0.25)
    fig.tight_layout()
    return fig


def gap_bars(measurements: list[LeakMeasurement], title: str = "The size of each lie"):
    """Horizontal bars: points of accuracy that are leakage, per leak, largest first."""
    ordered = sorted(measurements, key=lambda m: m.gap_points)
    names = _wrap([m.name for m in ordered], 22)
    gaps = [m.gap_points for m in ordered]
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(ordered) + 1.6))
    bars = ax.barh(names, gaps, color=LEAKED, zorder=2)
    for b, g in zip(bars, gaps, strict=True):
        ax.text(
            g + 0.4, b.get_y() + b.get_height() / 2, f"+{g:.1f}", va="center", fontweight="bold"
        )
    ax.set_xlabel("inflation (points of accuracy)")
    ax.set_title(title)
    ax.set_xlim(0, max(gaps) * 1.18)
    fig.tight_layout()
    return fig


def grouped_leaky_honest(
    measurements: list[LeakMeasurement], ceiling: float, title: str = "Leaky vs honest, every leak"
):
    """Grouped bars comparing leaky and honest scores across leaks, with the ceiling line."""
    names = _wrap([m.name for m in measurements], 14)
    x = np.arange(len(measurements))
    fig, ax = plt.subplots(figsize=(1.7 * len(measurements) + 2, 5))
    ax.bar(x - 0.21, [m.leaky for m in measurements], 0.4, label="leaky", color=LEAKY, zorder=2)
    ax.bar(x + 0.21, [m.honest for m in measurements], 0.4, label="honest", color=HONEST, zorder=2)
    _ceiling_line(ax, ceiling)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("accuracy")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def signal_dial(frame: pd.DataFrame, title: str = "Real signal vs leaked signal"):
    """As the planted ceiling rises, show how much of the leaky score is real vs leaked.

    ``frame`` columns: ceiling, leaky, honest.
    """
    f = frame.sort_values("ceiling")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.fill_between(f["ceiling"], 0, f["honest"], color=REAL, alpha=0.75, label="real (honest)")
    ax.fill_between(
        f["ceiling"], f["honest"], f["leaky"], color=LEAKED, alpha=0.85, label="leaked"
    )
    ax.plot(f["ceiling"], f["leaky"], color=LEAKY, lw=2, marker="o", label="leaky score")
    ax.plot(
        [f["ceiling"].min(), f["ceiling"].max()],
        [f["ceiling"].min(), f["ceiling"].max()],
        ls=":",
        color=CEILING,
        label="planted ceiling",
    )
    ax.set_xlabel("planted honest ceiling")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def tuning_creep(
    peeks: np.ndarray,
    running_best: np.ndarray,
    honest: float,
    ceiling: float,
    title: str = "The score creeps up with every peek",
):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(peeks, running_best, color=LEAKY, lw=2, label="best score so far (leaky)")
    ax.axhline(honest, ls="--", color=HONEST, lw=1.6, label=f"honest (held out once) {honest:.0%}")
    ax.axhline(ceiling, ls=":", color=CEILING, lw=1.6, label=f"planted ceiling {ceiling:.0%}")
    ax.set_xlabel("number of peeks at the consulted set")
    ax.set_ylabel("reported accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def encoded_distributions(
    naive: np.ndarray,
    oof: np.ndarray,
    y: np.ndarray,
    title: str = "Why naive target encoding leaks",
):
    """Naive encoding separates the classes (memorised labels); out-of-fold encoding does not."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, values, name in (
        (axes[0], naive, "naive (whole-dataset mean)"),
        (axes[1], oof, "out-of-fold (honest)"),
    ):
        ax.hist(values[y == 0], bins=30, alpha=0.7, color=REAL, label="class 0")
        ax.hist(values[y == 1], bins=30, alpha=0.7, color=LEAKY, label="class 1")
        ax.set_title(name, fontsize=13)
        ax.set_xlabel("encoded value")
    axes[0].set_ylabel("rows")
    axes[0].legend(loc="upper center")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig


def feature_by_class(
    values: np.ndarray,
    y: np.ndarray,
    name: str,
    title: str = "A feature you could only know afterwards",
):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.hist(values[y == 0], bins=40, alpha=0.7, color=REAL, label="class 0")
    ax.hist(values[y == 1], bins=40, alpha=0.7, color=LEAKY, label="class 1")
    ax.set_xlabel(f"'{name}' value")
    ax.set_ylabel("rows")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def detector_audit(results: list[DetectionResult], title: str = "The audit: which detectors fire"):
    names = _wrap([r.leak for r in results], 22)
    colors = [LEAKY if r.fired else HONEST for r in results]
    fig, ax = plt.subplots(figsize=(8, 0.8 * len(results) + 1.5))
    ax.barh(names, [1] * len(results), color=colors, alpha=0.9, zorder=2)
    for i, r in enumerate(results):
        label = "FIRED" if r.fired else "clear"
        ev = f"  ({r.evidence})" if r.evidence is not None else ""
        ax.text(0.02, i, f"{label}{ev}", va="center", ha="left", color="white", fontweight="bold")
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.set_title(title)
    fig.tight_layout()
    return fig
