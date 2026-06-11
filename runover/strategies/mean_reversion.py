"""
runover/strategies/mean_reversion.py
=====================================
Bollinger Band Mean Reversion Strategy.

Theory
------
Bollinger Bands define a dynamic price channel:

    Upper Band = SMA(n) + k × σ(n)
    Lower Band = SMA(n) - k × σ(n)

A price touching or breaching the lower band suggests the asset is
statistically "oversold" relative to its recent range — a mean-reversion
opportunity. The reverse holds for the upper band.

Entry / Exit rules
------------------
  ENTRY LONG  : Close < Lower Band   (price is below the lower band)
  ENTRY SHORT : Close > Upper Band   (price is above the upper band)
  EXIT LONG   : Close ≥ Middle Band  (price returns to the mean)
  EXIT SHORT  : Close ≤ Middle Band  (price returns to the mean)

This avoids closing too early (at the band) or too late (waiting for
an opposite signal), which are common mistakes in simple implementations.

Parameters
----------
window    : int    — rolling window for SMA and std   (default: 20)
num_std   : float  — band width multiplier             (default: 2.0)
price_col : str    — OHLCV column to use               (default: "Close")
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .base import BaseStrategy


class BollingerMeanReversionStrategy(BaseStrategy):
    """
    Bollinger Band Mean Reversion.

    Generates:
      +1 when price falls below the lower band  (oversold → buy)
      -1 when price rises above the upper band  (overbought → sell)
       0 when an open position reaches the mid band (exit signal)
       0 on all other bars                      (no action)
    """

    _DEFAULTS: Dict[str, Any] = {
        "window":    20,
        "num_std":   2.0,
        "price_col": "Close",
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        merged = {**self._DEFAULTS, **(params or {})}
        super().__init__(merged)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        State-machine signal generation.

        A simple bar loop tracks position state to avoid:
          - Re-entering while already in a position.
          - Generating exit signals when flat.
        """
        price, mid, upper, lower = self._compute_bands(data)
        window = self.params["window"]

        signal   = pd.Series(0.0, index=data.index)
        position = 0   # +1 long, -1 short, 0 flat

        for i in range(window, len(data)):
            p = price.iloc[i]
            u = upper.iloc[i]
            lo = lower.iloc[i]
            m = mid.iloc[i]

            if pd.isna(u) or pd.isna(lo):
                continue

            if position == 0:
                # Look for entries
                if p < lo:
                    signal.iloc[i] = 1.0    # oversold → enter long
                    position = 1
                elif p > u:
                    signal.iloc[i] = -1.0   # overbought → enter short
                    position = -1

            elif position == 1:
                # Exit long when price reverts to the mean.
                # Emit -1 so the backtester closes the long position.
                if p >= m:
                    signal.iloc[i] = -1.0
                    position = 0

            elif position == -1:
                # Exit short when price reverts to the mean.
                # Emit +1 so the backtester closes the short position.
                if p <= m:
                    signal.iloc[i] = 1.0
                    position = 0

        return signal

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_bands(
        self, data: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        price  = data[self.params["price_col"]]
        window = self.params["window"]
        k      = self.params["num_std"]

        mid    = price.rolling(window).mean()
        std    = price.rolling(window).std(ddof=1)
        upper  = mid + k * std
        lower  = mid - k * std

        return price, mid, upper, lower

    def get_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame with mid, upper, and lower band series.

        Useful for strategy-level visualisation and debugging.
        """
        price, mid, upper, lower = self._compute_bands(data)
        return pd.DataFrame(
            {"mid": mid, "upper": upper, "lower": lower},
            index=data.index,
        )
