"""
runover/analytics/visualizer.py
================================
Publication-quality chart generation for backtest results.

Chart layout
------------
Row 1 (large)  : Price chart with buy ▲ and sell ▼ trade markers
Row 2 (medium) : Equity curve (indexed to 100) vs buy-and-hold benchmark
Row 3 (small)  : Drawdown (%) filled area chart

Usage
-----
    from runover.analytics.visualizer import plot_results
    fig = plot_results(equity, fills, price_data, strategy_name="MA Crossover")
    fig.savefig("results.png", dpi=150)
"""
from __future__ import annotations

from typing import List, Optional

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from ..execution.order import Fill, OrderSide
from . import metrics


# ---------------------------------------------------------------------------
# Color palette (matplotlib-compatible hex codes)
# ---------------------------------------------------------------------------
_BUY_COLOR    = "#2ecc71"     # green
_SELL_COLOR   = "#e74c3c"     # red
_EQUITY_COLOR = "#2980b9"     # blue
_BM_COLOR     = "#95a5a6"     # light grey
_DD_COLOR     = "#e74c3c"     # red fill for drawdown
_PRICE_COLOR  = "#2c3e50"     # dark slate for price line


def plot_results(
    equity: pd.Series,
    fills: List[Fill],
    price_data: pd.DataFrame,
    strategy_name: str = "Strategy",
    benchmark: Optional[pd.Series] = None,
    figsize: tuple = (14, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate a three-panel backtest results chart.

    Parameters
    ----------
    equity : pd.Series
        Strategy equity curve (DatetimeIndex).
    fills : list of Fill
        All executed fills (used for trade markers).
    price_data : pd.DataFrame
        OHLCV data used in the backtest.
    strategy_name : str
        Display label for the strategy.
    benchmark : pd.Series, optional
        Buy-and-hold equity curve for comparison.
    figsize : tuple
        Figure size in inches.
    save_path : str, optional
        If provided, saves to this file path.

    Returns
    -------
    matplotlib.Figure
    """
    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.suptitle(
        f"Backtest Results — {strategy_name}",
        fontsize=15, fontweight="bold", y=0.99, color="#2c3e50"
    )

    gs = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[2.5, 2, 1],
        hspace=0.50,
    )
    ax_price  = fig.add_subplot(gs[0])
    ax_equity = fig.add_subplot(gs[1])
    ax_dd     = fig.add_subplot(gs[2])

    _plot_price_panel(ax_price, price_data, fills)
    _plot_equity_panel(ax_equity, equity, benchmark, strategy_name)
    _plot_drawdown_panel(ax_dd, equity)

    # Shared x-axis formatting
    for ax in [ax_price, ax_equity, ax_dd]:
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="white")
        print(f"Chart saved → {save_path}")

    return fig


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------

def _plot_price_panel(
    ax: plt.Axes,
    price_data: pd.DataFrame,
    fills: List[Fill],
) -> None:
    ax.plot(
        price_data.index, price_data["Close"],
        color=_PRICE_COLOR, linewidth=0.9, label="Close Price",
    )

    buy_times  = [f.timestamp for f in fills if f.side == OrderSide.BUY]
    buy_prices = [f.fill_price for f in fills if f.side == OrderSide.BUY]
    sell_times  = [f.timestamp for f in fills if f.side == OrderSide.SELL]
    sell_prices = [f.fill_price for f in fills if f.side == OrderSide.SELL]

    ax.scatter(
        buy_times, buy_prices,
        marker="^", color=_BUY_COLOR, s=60, zorder=6,
        label=f"Buy ({len(buy_times)})",
    )
    ax.scatter(
        sell_times, sell_prices,
        marker="v", color=_SELL_COLOR, s=60, zorder=6,
        label=f"Sell ({len(sell_times)})",
    )

    ax.set_title("Price with Trade Markers", fontsize=11,
                 color="#2c3e50", pad=6)
    ax.set_ylabel("Price", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.7)
    ax.grid(alpha=0.25, linestyle="--")


def _plot_equity_panel(
    ax: plt.Axes,
    equity: pd.Series,
    benchmark: Optional[pd.Series],
    strategy_name: str,
) -> None:
    # Normalise both series to 100 at the start
    norm = equity / equity.iloc[0] * 100

    ax.plot(
        norm.index, norm.values,
        color=_EQUITY_COLOR, linewidth=1.4, label=strategy_name,
    )

    if benchmark is not None and len(benchmark) > 0:
        norm_bm = benchmark / benchmark.iloc[0] * 100
        # Align benchmark to strategy index
        norm_bm = norm_bm.reindex(norm.index, method="ffill")
        ax.plot(
            norm_bm.index, norm_bm.values,
            color=_BM_COLOR, linewidth=1.0,
            linestyle="--", label="Buy & Hold",
        )

    ax.axhline(100, color="#aaaaaa", linewidth=0.6, linestyle=":")
    ax.set_title("Equity Curve (indexed to 100)", fontsize=11,
                 color="#2c3e50", pad=6)
    ax.set_ylabel("Portfolio Value", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.7)
    ax.grid(alpha=0.25, linestyle="--")


def _plot_drawdown_panel(ax: plt.Axes, equity: pd.Series) -> None:
    dd_pct = metrics.drawdown_series(equity) * 100

    ax.fill_between(
        dd_pct.index, dd_pct.values, 0,
        color=_DD_COLOR, alpha=0.35, label="Drawdown",
    )
    ax.plot(dd_pct.index, dd_pct.values, color=_DD_COLOR, linewidth=0.7)
    ax.axhline(0, color="#aaaaaa", linewidth=0.5)

    mdd = dd_pct.min()
    ax.annotate(
        f"Max DD: {mdd:.1f}%",
        xy=(dd_pct.idxmin(), mdd),
        xytext=(10, 10), textcoords="offset points",
        fontsize=8, color=_DD_COLOR,
        arrowprops=dict(arrowstyle="->", color=_DD_COLOR, lw=0.8),
    )

    ax.set_title("Drawdown", fontsize=11, color="#2c3e50", pad=6)
    ax.set_ylabel("Drawdown %", fontsize=9)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax.grid(alpha=0.25, linestyle="--")


# ---------------------------------------------------------------------------
# Multi-strategy comparison chart
# ---------------------------------------------------------------------------

def plot_comparison(
    results: dict,
    figsize: tuple = (14, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare equity curves from multiple strategy backtests.

    Parameters
    ----------
    results : dict
        Mapping of {strategy_name: equity_series}.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, facecolor="white")
    fig.suptitle("Strategy Comparison", fontsize=14,
                 fontweight="bold", color="#2c3e50")

    colors = plt.cm.tab10.colors

    for i, (name, equity) in enumerate(results.items()):
        norm = equity / equity.iloc[0] * 100
        ax1.plot(norm.index, norm.values, label=name,
                 color=colors[i % 10], linewidth=1.2)

        dd = metrics.drawdown_series(equity) * 100
        ax2.plot(dd.index, dd.values, label=name,
                 color=colors[i % 10], linewidth=1.0)

    ax1.axhline(100, color="#aaaaaa", linewidth=0.5, linestyle=":")
    ax1.set_title("Equity Curves (indexed to 100)", fontsize=11)
    ax1.set_ylabel("Portfolio Value")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.axhline(0, color="#aaaaaa", linewidth=0.5)
    ax2.set_title("Drawdowns", fontsize=11)
    ax2.set_ylabel("Drawdown %")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"Comparison chart saved → {save_path}")

    return fig
