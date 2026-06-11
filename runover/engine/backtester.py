"""
runover/engine/backtester.py
=============================
Core event-driven backtesting engine.

Design decisions
----------------
1. **No look-ahead bias**: signals are generated from bar[i-1] and
   executed at bar[i]'s Open price. This mirrors how a live system
   would act: decide at the close, execute at the next open.

2. **Vectorised signal generation**: strategies produce the full
   signal array in one call (fast). The bar loop only handles
   order routing — the "hot path" is kept minimal.

3. **Position sizing**: a fixed-fraction model (% of current equity)
   is used by default. This produces correct compounding behaviour
   and ensures trades stay within the available capital.

4. **Long-only default**: shorting is disabled unless the broker is
   created with allow_short=True. This reflects the reality that
   most retail accounts don't support shorting.

5. **Benchmark comparison**: a buy-and-hold equity curve is computed
   automatically for every run.

Usage
-----
    from runover.data.loader import generate_synthetic_data
    from runover.strategies.ma_crossover import MACrossoverStrategy
    from runover.engine.backtester import Backtester, BacktestConfig

    data   = generate_synthetic_data(n=500)
    strat  = MACrossoverStrategy({"fast_window": 20, "slow_window": 50})
    engine = Backtester(data, strat)
    result = engine.run()

    print(result["summary"])
    engine.plot()
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from ..analytics import metrics as perf
from ..analytics.visualizer import plot_results
from ..execution.broker import CostModel, SimulatedBroker
from ..execution.order import Order, OrderSide, OrderStatus, OrderType
from ..strategies.base import BaseStrategy


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    """
    Configuration for a single Backtester run.

    Parameters
    ----------
    initial_capital : float
        Starting cash in the simulated account.
    position_size_pct : float
        Fraction of current equity to allocate per trade (default 0.95).
        Using less than 100% provides a buffer for transaction costs.
    cost_model : CostModel, optional
        Commission and slippage model. Defaults to realistic equity costs.
    allow_short : bool
        Enable net-short positions. Defaults to False.
    periods_per_year : int
        Bars per year for annualisation. 252 (daily), 52 (weekly), 12 (monthly).
    """
    initial_capital:    float      = 100_000.0
    position_size_pct:  float      = 0.95
    cost_model:         CostModel  = field(default_factory=CostModel.realistic_equity)
    allow_short:        bool       = False
    periods_per_year:   int        = 252


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class Backtester:
    """
    Event-driven backtester.

    Parameters
    ----------
    data : pd.DataFrame
        OHLCV DataFrame with DatetimeIndex (sorted ascending).
    strategy : BaseStrategy
        Any Runover strategy instance.
    config : BacktestConfig, optional
        Run configuration. Defaults to BacktestConfig().
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy: BaseStrategy,
        config: Optional[BacktestConfig] = None,
    ) -> None:
        self.data     = data.copy()
        self.strategy = strategy
        self.config   = config or BacktestConfig()

        self._broker  = SimulatedBroker(
            initial_capital = self.config.initial_capital,
            cost_model      = self.config.cost_model,
            allow_short     = self.config.allow_short,
        )
        self._results: Optional[dict] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Execute the full backtest.

        Returns
        -------
        dict with keys:
          "equity"    — pd.Series: portfolio equity at each bar
          "benchmark" — pd.Series: buy-and-hold equity curve
          "fills"     — list[Fill]: all executed fills
          "signals"   — pd.Series: raw strategy signal series
          "summary"   — pd.Series: performance metric report
          "trade_log" — pd.DataFrame: fill-level trade log
        """
        # ---- 1. Vectorised signal generation ----
        signals = self.strategy.generate_signals(self.data)

        symbol           = "ASSET"
        current_position = 0.0

        # ---- 2. Bar-by-bar execution loop ----
        # We start at bar 1 (bar 0 is needed as the signal warm-up bar)
        for i in range(1, len(self.data)):
            bar       = self.data.iloc[i]
            timestamp = self.data.index[i]
            signal    = signals.iloc[i - 1]   # signal was generated yesterday

            current_equity = self._broker.cash + (
                current_position * bar["Open"]  # use open for mid-bar estimate
            )

            # ---- 3. Position sizing (fixed-fraction of equity) ----
            target_value = current_equity * self.config.position_size_pct
            target_qty   = max(1.0, int(target_value / bar["Open"]))

            # ---- 4. Order routing ----
            if signal == 1 and current_position == 0:
                # Enter long
                order = Order(
                    timestamp  = timestamp,
                    symbol     = symbol,
                    side       = OrderSide.BUY,
                    qty        = target_qty,
                    order_type = OrderType.MARKET,
                )
                fill = self._broker.execute(order, bar)
                if fill:
                    current_position = fill.qty

            elif signal == -1 and current_position > 0:
                # Exit long (close position)
                order = Order(
                    timestamp  = timestamp,
                    symbol     = symbol,
                    side       = OrderSide.SELL,
                    qty        = current_position,
                    order_type = OrderType.MARKET,
                )
                fill = self._broker.execute(order, bar)
                if fill:
                    current_position = max(
                        0.0,
                        self._broker.get_position(symbol)
                    )

            # ---- 5. Mark-to-market ----
            self._broker.mark_to_market(timestamp, {symbol: bar["Close"]})

        # ---- 6. Force-close any remaining position at last bar's close ----
        if current_position > 0:
            last_bar = self.data.iloc[-1]
            order = Order(
                timestamp  = self.data.index[-1],
                symbol     = symbol,
                side       = OrderSide.SELL,
                qty        = current_position,
                order_type = OrderType.MARKET,
            )
            self._broker.execute(order, last_bar)
            self._broker.mark_to_market(
                self.data.index[-1],
                {symbol: float(last_bar["Close"])}
            )

        # ---- 7. Build result bundle ----
        equity    = self._broker.get_equity_series()
        benchmark = self._buy_and_hold_equity()

        self._results = {
            "equity":    equity,
            "benchmark": benchmark,
            "fills":     self._broker.fills,
            "signals":   signals,
            "trade_log": self._broker.get_trade_log(),
            "summary":   perf.summarize(
                equity,
                self._broker.fills,
                self.config.initial_capital,
                self.config.periods_per_year,
            ),
        }

        return self._results

    def plot(self, save_path: Optional[str] = None):
        """Render the three-panel results chart."""
        if self._results is None:
            raise RuntimeError("Call .run() before .plot().")

        return plot_results(
            equity        = self._results["equity"],
            fills         = self._results["fills"],
            price_data    = self.data,
            strategy_name = str(self.strategy),
            benchmark     = self._results["benchmark"],
            save_path     = save_path,
        )

    def print_summary(self) -> None:
        """Pretty-print the performance summary to stdout."""
        if self._results is None:
            raise RuntimeError("Call .run() before .print_summary().")
        print("\n" + "=" * 45)
        print(f"  {self.strategy}")
        print("=" * 45)
        print(self._results["summary"].to_string())
        print("=" * 45 + "\n")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _buy_and_hold_equity(self) -> pd.Series:
        """Simulate buying at the first bar's open and holding to the end."""
        opens  = self.data["Open"]
        closes = self.data["Close"]

        entry_price = float(opens.iloc[0])
        shares      = self.config.initial_capital / entry_price
        equity      = shares * closes

        # Align index with broker equity curve
        broker_eq = self._broker.get_equity_series()
        equity = equity.reindex(broker_eq.index, method="ffill")
        return equity
