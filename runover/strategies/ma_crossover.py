"""
runover/strategies/ma_crossover.py
===================================
Moving Average Crossover — Trend Following Strategy.

Theory
------
A "golden cross" (fast MA > slow MA) indicates upward momentum; a
"death cross" (fast MA < slow MA) indicates downward momentum.
The strategy stays long during a golden cross regime and flat (or short
if shorting is enabled) during a death cross.

Practical notes
---------------
- Only generates a new signal on the bar where the crossover *occurs*,
  not every bar. This avoids submitting redundant orders.
- The warm-up period (first `slow_window` bars) is masked as 0 to
  prevent trading on incomplete moving averages.
- Supports both SMA (simple) and EMA (exponential) via `ma_type` param.

Parameters
----------
fast_window : int    — lookback for the fast MA  (default: 20)
slow_window : int    — lookback for the slow MA  (default: 50)
ma_type     : str    — "SMA" or "EMA"            (default: "SMA")
price_col   : str    — OHLCV column to use        (default: "Close")
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .base import BaseStrategy


class MACrossoverStrategy(BaseStrategy):
    """
    Dual Moving Average Crossover.

    Generates:
      +1 on the bar where fast_MA crosses *above* slow_MA  (buy signal)
      -1 on the bar where fast_MA crosses *below* slow_MA  (sell signal)
       0 on all other bars  (hold — broker keeps existing position)
    """

    _DEFAULTS: Dict[str, Any] = {
        "fast_window": 20,
        "slow_window": 50,
        "ma_type":     "SMA",
        "price_col":   "Close",
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        merged = {**self._DEFAULTS, **(params or {})}
        super().__init__(merged)

        if merged["fast_window"] >= merged["slow_window"]:
            raise ValueError(
                "fast_window must be strictly less than slow_window. "
                f"Got fast={merged['fast_window']}, slow={merged['slow_window']}."
            )

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Vectorised crossover signal generation.

        Steps
        -----
        1. Compute fast and slow moving averages.
        2. Determine the "regime" (+1 when fast > slow, -1 otherwise).
        3. Find crossover bars where the regime changes.
        4. Mask the warm-up period.
        """
        fast_ma, slow_ma = self._compute_mas(data)
        price_col = self.params["price_col"]

        if price_col not in data.columns:
            raise KeyError(f"Column '{price_col}' not found in data.")

        # Regime: +1 when fast > slow, 0 when equal, -1 when fast < slow
        regime = pd.Series(
            np.sign(fast_ma - slow_ma),
            index=data.index, dtype=float
        )

        # Crossover signal: only non-zero when regime *changes*
        signal = regime.diff().clip(-1, 1).fillna(0)

        # Mask warm-up period — no valid MAs yet
        signal.iloc[: self.params["slow_window"]] = 0.0

        return signal

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_mas(
        self, data: pd.DataFrame
    ) -> tuple[pd.Series, pd.Series]:
        price = data[self.params["price_col"]]
        fast  = self.params["fast_window"]
        slow  = self.params["slow_window"]

        if self.params["ma_type"].upper() == "EMA":
            fast_ma = price.ewm(span=fast, adjust=False).mean()
            slow_ma = price.ewm(span=slow, adjust=False).mean()
        else:  # SMA (default)
            fast_ma = price.rolling(fast).mean()
            slow_ma = price.rolling(slow).mean()

        return fast_ma, slow_ma

    def get_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame of indicator series for plotting/analysis.

        Useful for visualising the strategy logic without running a backtest.
        """
        fast_ma, slow_ma = self._compute_mas(data)
        fast_label = f"MA_{self.params['fast_window']}"
        slow_label = f"MA_{self.params['slow_window']}"
        return pd.DataFrame(
            {fast_label: fast_ma, slow_label: slow_ma},
            index=data.index,
        )
