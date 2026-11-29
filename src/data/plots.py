"""Shared matplotlib style and plots for the data overview notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import LogLocator, NullFormatter, PercentFormatter, StrMethodFormatter
from pandas.io.formats.style import Styler

SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES_COLOR = "#2a78d6"
OUTLIER = 0.15


def apply_style() -> None:
    """Quiet axes and grid on a light surface, for every plot that follows."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_MUTED,
            "axes.titlecolor": INK,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "font.size": 10,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def plot_level_and_return(
    level: pd.Series,
    ret: pd.Series | None,
    label: str,
    ylabel: str,
    log: bool = True,
    outlier: float = OUTLIER,
) -> Styler | None:
    """Level on top (log scale if `log`), daily return below if `ret` is given; both indexed by date.

    Returns beyond +-`outlier` are marked with a dot, without text labels (they would overlap for single stocks).
    The title is `label` plus the level's date range and number of observations. Returns the five largest
    absolute daily returns as a table (None without `ret`).
    """
    level = level.sort_index().dropna()
    _, axes = plt.subplots(
        1 if ret is None else 2,
        1,
        sharex=True,
        figsize=(11, 3.8 if ret is None else 6.5),
        height_ratios=None if ret is None else [2, 1],
        squeeze=False,
        layout="constrained",
    )
    ax = axes[0, 0]
    ax.plot(level.index, level.values, color=SERIES_COLOR, linewidth=1.3)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{label}  ·  {level.index[0]:%Y-%m-%d} to {level.index[-1]:%Y-%m-%d}  ·  {len(level):,} obs"
    )
    if ret is None:
        plt.show()
        return None

    ret = ret.sort_index().dropna()
    ax2 = axes[1, 0]
    ax2.plot(ret.index, ret.values, color=SERIES_COLOR, linewidth=0.6)
    ax2.axhline(0, color=INK_MUTED, linewidth=0.8)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylabel("daily return")
    outliers = ret[ret.abs() > outlier]
    ax2.scatter(
        outliers.index,
        outliers.values,
        s=40,
        color=SERIES_COLOR,
        edgecolors=SURFACE,
        linewidths=1.5,
        zorder=3,
    )
    plt.show()

    largest = ret.reindex(ret.abs().sort_values(ascending=False).index[:5])
    return largest.to_frame("daily_return").style.format("{:+.2%}")
