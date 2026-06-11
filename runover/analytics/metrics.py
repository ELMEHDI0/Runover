"""
runover/analytics/metrics.py
=============================
Industry-standard performance metrics for backtesting evaluation.

All functions follow these conventions:
  - Input: an equity curve (pd.Series with DatetimeIndex)
            and / or a list of Fill objects.
  - Returns are *decimal* unless the docstring says "%" in the name.
  - Annualisation assumes the periods_per_year argument (default 252 for daily).

Metrics implemented
-------------------
  sharpe_ratio()       — annualised Sharpe ratio
  max_drawdown()       — peak-to-trough maximum drawdown (negative fraction)
  drawdown_series()    — full drawdown time series
  calmar_ratio()       — ann. return / |max drawdown|
  sortino_ratio()      — Sharpe using only downside deviation
  total_return()       — fractional total return over the period
  annualized_return()  — geometric annual return
  win_rate()           — fraction of round-trip trades that were profitable
  profit_factor()      — gross profit / gross loss
  avg_trade_pnl()      — mean P&L per closed round-trip
  summarize()          — all of the above in one pd.Series
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from ..execution.order import Fill, OrderSide


# ---------------------------------------------------------------------------
# Return helpers
# ---------------------------------------------------------------------------

def compute_returns(equity: pd.Series) -> pd.Series:
    """Period-over-period fractional returns, NaN dropped."""
    return equity.pct_change().dropna()


# ---------------------------------------------------------------------------
# Risk-adjusted return metrics
# ---------------------------------------------------------------------------

def sharpe_ratio(
    equity: pd.Series,
    risk_free_rate: float = 0.02,
    periods_per_year: int = 252,
) -> float:
    """
    Annualised Sharpe Ratio.

    Sharpe = (E[r] - rf_bar) / σ(r) × √T

    where rf_bar = risk_free_rate / periods_per_year (daily risk-free rate).

    A Sharpe > 1 is generally considered acceptable; > 2 is strong.
    """
    returns = compute_returns(equity)
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    daily_rf = risk_free_rate / periods_per_year
    excess   = returns - daily_rf
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def sortino_ratio(
    equity: pd.Series,
    risk_free_rate: float = 0.02,
    periods_per_year: int = 252,
) -> float:
    """
    Annualised Sortino Ratio.

    Like Sharpe, but penalises only downside volatility (negative returns).
    Generally preferred over Sharpe when return distributions are skewed.
    """
    returns  = compute_returns(equity)
    daily_rf = risk_free_rate / periods_per_year
    excess   = returns - daily_rf
    downside = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return float("inf")
    return float(excess.mean() / downside.std() * np.sqrt(periods_per_year))


def calmar_ratio(
    equity: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Calmar Ratio = Annualised Return / |Max Drawdown|.

    Useful when drawdown is the primary risk concern (e.g. CTA funds).
    """
    ann_ret = annualized_return(equity, periods_per_year)
    mdd     = abs(max_drawdown(equity))
    return float(ann_ret / mdd) if mdd > 0 else float("inf")


# ---------------------------------------------------------------------------
# Drawdown metrics
# ---------------------------------------------------------------------------

def max_drawdown(equity: pd.Series) -> float:
    """
    Maximum Drawdown (MDD).

    The largest peak-to-trough decline in the equity curve,
    expressed as a *negative* fraction (e.g. -0.20 = -20%).
    """
    rolling_peak = equity.cummax()
    dd = (equity - rolling_peak) / rolling_peak
    return float(dd.min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    """
    Full drawdown time series.

    Each value represents the current percentage decline from the
    most recent peak. Always <= 0.
    """
    rolling_peak = equity.cummax()
    return (equity - rolling_peak) / rolling_peak


# ---------------------------------------------------------------------------
# Return metrics
# ---------------------------------------------------------------------------

def total_return(equity: pd.Series) -> float:
    """
    Total fractional return over the entire backtest period.
    e.g. 0.25 means +25%.
    """
    if equity.iloc[0] == 0:
        return 0.0
    return float((equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0])


def annualized_return(
    equity: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Geometric annualised return.

    Uses compounding: (terminal / initial) ^ (T/n) - 1.
    """
    n = len(equity)
    if n < 2 or equity.iloc[0] == 0:
        return 0.0
    total = equity.iloc[-1] / equity.iloc[0]
    return float(total ** (periods_per_year / n) - 1)


# ---------------------------------------------------------------------------
# Trade-level metrics
# ---------------------------------------------------------------------------

def win_rate(fills: List[Fill]) -> float:
    """
    Win Rate = profitable round trips / total round trips.

    Uses FIFO matching to pair buy fills with subsequent sell fills.
    A trade is "winning" if gross P&L > 0 (before costs).
    """
    pnls = _round_trip_pnls(fills)
    if not pnls:
        return 0.0
    return float(sum(1 for p in pnls if p > 0) / len(pnls))


def profit_factor(fills: List[Fill]) -> float:
    """
    Profit Factor = Gross Profit / |Gross Loss|.

    Interpretation:
      > 1.0  — strategy is net profitable
      > 1.5  — strong
      > 2.0  — very strong (may indicate over-fitting; check OOS)
    """
    pnls = _round_trip_pnls(fills)
    if not pnls:
        return 0.0
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss   = abs(sum(p for p in pnls if p < 0))
    return float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")


def avg_trade_pnl(fills: List[Fill]) -> float:
    """Average P&L per closed round-trip trade (in currency units)."""
    pnls = _round_trip_pnls(fills)
    return float(np.mean(pnls)) if pnls else 0.0


def _round_trip_pnls(fills: List[Fill]) -> List[float]:
    """
    Compute P&L for each closed round-trip trade using FIFO matching.

    For a long strategy: each BUY creates an entry; each SELL closes it.
    P&L = (sell_price - buy_price) × qty − costs.
    """
    buy_queue: List[List[float]] = []   # [[price, qty], ...]
    pnls: List[float] = []

    for fill in fills:
        if fill.side == OrderSide.BUY:
            buy_queue.append([fill.fill_price, fill.qty,
                               fill.commission + fill.slippage])
        elif fill.side == OrderSide.SELL:
            remaining = fill.qty
            sell_cost = fill.commission + fill.slippage

            while remaining > 0 and buy_queue:
                buy_price, buy_qty, buy_cost = buy_queue[0]
                matched = min(remaining, buy_qty)

                pnl = (fill.fill_price - buy_price) * matched
                # Allocate a proportionate share of entry + exit costs
                entry_cost = buy_cost * (matched / buy_qty)
                exit_cost  = sell_cost * (matched / fill.qty)
                pnls.append(pnl - entry_cost - exit_cost)

                buy_queue[0][1] -= matched
                if buy_queue[0][1] <= 1e-9:
                    buy_queue.pop(0)
                remaining -= matched

    return pnls


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def summarize(
    equity: pd.Series,
    fills: List[Fill],
    initial_capital: float,
    periods_per_year: int = 252,
) -> pd.Series:
    """
    Compute all key metrics and return as a labelled pd.Series.

    Designed for easy display in Jupyter notebooks or printed reports.
    """
    pnls = _round_trip_pnls(fills)

    return pd.Series(
        {
            "Initial Capital ($)":     round(initial_capital, 2),
            "Final Equity ($)":        round(float(equity.iloc[-1]), 2),
            "Total Return (%)":        round(total_return(equity) * 100, 2),
            "Annualised Return (%)":   round(annualized_return(equity, periods_per_year) * 100, 2),
            "Sharpe Ratio":            round(sharpe_ratio(equity, periods_per_year=periods_per_year), 3),
            "Sortino Ratio":           round(sortino_ratio(equity, periods_per_year=periods_per_year), 3),
            "Calmar Ratio":            round(calmar_ratio(equity, periods_per_year), 3),
            "Max Drawdown (%)":        round(max_drawdown(equity) * 100, 2),
            "Win Rate (%)":            round(win_rate(fills) * 100, 2),
            "Profit Factor":           round(profit_factor(fills), 3),
            "Avg Trade P&L ($)":       round(avg_trade_pnl(fills), 2),
            "Total Closed Trades":     len(pnls),
            "Total Fills":             len(fills),
        }
    )
