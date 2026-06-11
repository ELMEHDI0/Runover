"""
runover/engine/walk_forward.py
===============================
Walk-Forward Testing Engine.

What is walk-forward testing?
------------------------------
A walk-forward test splits the data into sequential windows:
  - In-sample  (IS)  : used to fit / select strategy parameters.
  - Out-of-sample (OOS): used to evaluate performance on unseen data.

The windows "walk" forward in time, each time training on the
preceding data and testing on the next period. This gives a more
honest estimate of live performance than a single in-sample backtest,
and helps detect over-fitting (IS looks great, OOS looks poor).

Window structure (anchor mode)
-------------------------------
  [--------- IS ----------][--- OOS ---]
                      [--------- IS ----------][--- OOS ---]
                                        [--------- IS ----------][--- OOS ---]

  IS  bars: is_window
  OOS bars: oos_window
  Step:     oos_window (non-overlapping OOS windows)

Usage
-----
    from runover.engine.walk_forward import WalkForwardEngine
    from runover.engine.optimizer import GridSearchOptimizer
    from runover.strategies.ma_crossover import MACrossoverStrategy

    param_grid = {"fast_window": [10, 20], "slow_window": [40, 60]}
    wf = WalkForwardEngine(
        data       = data,
        strategy_cls = MACrossoverStrategy,
        param_grid = param_grid,
        is_window  = 252,
        oos_window = 63,
    )
    wf_result = wf.run()
    print(wf_result["oos_summary"])
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

import pandas as pd

from ..strategies.base import BaseStrategy
from ..analytics import metrics as perf
from .backtester import Backtester, BacktestConfig
from .optimizer import GridSearchOptimizer


class WalkForwardEngine:
    """
    Walk-Forward Testing Engine.

    For each window, the best parameters are selected via in-sample
    grid search (maximising Sharpe ratio), then applied to the OOS fold.

    Parameters
    ----------
    data : pd.DataFrame
        Full OHLCV dataset.
    strategy_cls : type
        Strategy class (not an instance) to instantiate per fold.
    param_grid : dict
        Grid of parameters to search, e.g.
        {"fast_window": [10, 20, 30], "slow_window": [40, 60, 80]}.
    is_window : int
        Number of bars in the in-sample training window.
    oos_window : int
        Number of bars in the out-of-sample test window.
    config : BacktestConfig, optional
        Broker configuration applied in every fold.
    optimise_metric : str
        Metric name from perf.summarize() to maximise in IS search.
        Default: "Sharpe Ratio".
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy_cls: Type[BaseStrategy],
        param_grid: Dict[str, List[Any]],
        is_window: int = 252,
        oos_window: int = 63,
        config: Optional[BacktestConfig] = None,
        optimise_metric: str = "Sharpe Ratio",
    ) -> None:
        self.data            = data.copy()
        self.strategy_cls    = strategy_cls
        self.param_grid      = param_grid
        self.is_window       = is_window
        self.oos_window      = oos_window
        self.config          = config or BacktestConfig()
        self.optimise_metric = optimise_metric

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Execute the full walk-forward analysis.

        Returns
        -------
        dict with keys:
          "folds"       — list of per-fold result dicts
          "oos_equity"  — pd.Series: concatenated OOS equity curve
          "oos_summary" — pd.Series: performance metrics on OOS equity
          "best_params" — list of best params chosen per fold
        """
        n         = len(self.data)
        folds     = []
        oos_parts = []
        best_params_list = []

        start = 0
        fold_num = 1

        while start + self.is_window + self.oos_window <= n:
            is_end  = start + self.is_window
            oos_end = is_end + self.oos_window

            is_data  = self.data.iloc[start:is_end]
            oos_data = self.data.iloc[is_end:oos_end]

            # ---- In-sample optimisation ----
            opt = GridSearchOptimizer(
                data         = is_data,
                strategy_cls = self.strategy_cls,
                param_grid   = self.param_grid,
                config       = self.config,
                metric       = self.optimise_metric,
            )
            is_results = opt.run(verbose=False)
            best_params = is_results["best_params"]
            best_params_list.append(best_params)

            # ---- Out-of-sample evaluation ----
            oos_strategy = self.strategy_cls(best_params)
            oos_engine   = Backtester(oos_data, oos_strategy, self.config)
            oos_result   = oos_engine.run()

            fold_info = {
                "fold":        fold_num,
                "is_start":    self.data.index[start],
                "is_end":      self.data.index[is_end - 1],
                "oos_start":   self.data.index[is_end],
                "oos_end":     self.data.index[oos_end - 1],
                "best_params": best_params,
                "is_sharpe":   is_results["best_metric"],
                "oos_summary": oos_result["summary"],
                "oos_equity":  oos_result["equity"],
                "oos_fills":   oos_result["fills"],
            }
            folds.append(fold_info)
            oos_parts.append(oos_result["equity"])

            print(
                f"  Fold {fold_num:2d} | IS {fold_info['is_start'].date()} → "
                f"{fold_info['is_end'].date()} | "
                f"OOS {fold_info['oos_start'].date()} → "
                f"{fold_info['oos_end'].date()} | "
                f"Best params: {best_params} | "
                f"OOS Sharpe: {oos_result['summary']['Sharpe Ratio']:.3f}"
            )

            # Advance by OOS window (non-overlapping OOS)
            start += self.oos_window
            fold_num += 1

        # ---- Stitch together OOS equity ----
        if oos_parts:
            # Rebase each fold's equity to end of previous fold
            combined = self._stitch_equity(oos_parts)
        else:
            combined = pd.Series(dtype=float)

        # Aggregate fills from all OOS folds for trade-level metrics
        all_oos_fills = [
            fill
            for fold in folds
            for fill in fold.get("oos_fills", [])
        ]

        oos_summary = perf.summarize(
            combined,
            all_oos_fills,
            float(self.config.initial_capital),
            self.config.periods_per_year,
        ) if len(combined) > 1 else pd.Series(dtype=float)

        return {
            "folds":       folds,
            "oos_equity":  combined,
            "oos_summary": oos_summary,
            "best_params": best_params_list,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _stitch_equity(parts: List[pd.Series]) -> pd.Series:
        """
        Concatenate fold equity curves by rebasing each to the
        terminal value of the previous fold.
        """
        if not parts:
            return pd.Series(dtype=float)

        stitched = [parts[0]]
        for i in range(1, len(parts)):
            prev_end  = stitched[-1].iloc[-1]
            this_part = parts[i]
            scale     = prev_end / this_part.iloc[0]
            stitched.append(this_part * scale)

        return pd.concat(stitched).sort_index()
