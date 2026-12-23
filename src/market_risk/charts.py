"""Charts of the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from market_risk.backtest import PNL, exceptions_of
from market_risk.config import HISTORICAL, MONTE_CARLO_EWMA

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {HISTORICAL: BLUE, MONTE_CARLO_EWMA: ORANGE}
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    }
)


def backtest_chart(backtest: pd.DataFrame, level: float, path: Path) -> None:
    """Daily P&L and the loss limit given by two models, one panel each."""
    pnl = backtest[PNL] / 1000
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (model, color) in zip(axes, COLORS.items(), strict=True):
        hits = exceptions_of(backtest, model, level)
        ax.scatter(pnl.index, pnl, s=2, color="#b5b5b5", linewidths=0, label="Daily P&L")
        ax.plot(
            pnl.index,
            -backtest["var", model, level] / 1000,
            color=color,
            linewidth=1.5,
            label=f"- VaR {level:.0%}, {model}",
        )
        ax.scatter(
            pnl.index[hits],
            pnl[hits],
            s=16,
            color=INK,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
            label="Loss larger than the VaR",
        )
        expected = (1 - level) * len(hits)
        ax.set_title(f"{model}: {hits.sum()} exceptions, {expected:.0f} expected")
        ax.set_ylabel("Thousand euros")
        ax.legend(loc="lower right", ncols=3, fontsize=9)
    fig.suptitle(f"Daily P&L of the portfolio and one-day {level:.0%} VaR limit", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def exceptions_chart(backtest: pd.DataFrame, level: float, path: Path) -> None:
    """Number of exceptions in each year for two models."""
    years = backtest.index.year
    counts = pd.DataFrame(
        {model: exceptions_of(backtest, model, level).groupby(years).sum() for model in COLORS}
    )
    expected = (1 - level) * len(backtest) / backtest.index.year.nunique()
    fig, ax = plt.subplots(figsize=(10, 4))
    for offset, (model, color) in zip((-0.2, 0.2), COLORS.items(), strict=True):
        ax.bar(counts.index + offset, counts[model], width=0.36, color=color, label=model)
    ax.axhline(
        expected,
        color=INK,
        linewidth=1,
        linestyle="--",
        label=f"Expected: {expected:.1f} days per year",
    )
    ax.set_title(f"Losses larger than the {level:.0%} VaR, number of days per year")
    ax.set_ylabel("Days")
    ax.set_xticks(counts.index[::2])
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
