"""
runover/engine/optimizer.py
============================
Grid Search Parameter Optimizer.

Exhaustively evaluates all combinations of strategy parameters on a
given dataset and ranks them by a chosen performance metric.

Usage
-----
    from runover.engine.optimizer import GridSearchOptimizer
    from runover.strategies.ma_crossover import MACrossoverStrategy

    param_grid = {
        "fast_window": [10, 20, 30],
        "slow_window": [40, 60, 80, 100],
    }
    opt = GridSearchOptimizer(
        data         = data,
        strategy_cls = MACrossoverStrategy,
        param_grid   = param_grid,
        metric       = "Sharpe Ratio",
    )
    results = opt.run()
    print(results["best_params"])
    print(results["leaderboard"].head(10))

Warning on over-fitting
-----------------------
Always validate grid-search results on held-out data (OOS).
Optimising on the same data used for testing is a classic pitfall.
Use WalkForwardEngine for honest OOS evaluation.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Type

import pandas as pd

from ..strategies.base import BaseStrategy
from .backtester import Backtester, BacktestConfig


class GridSearchOptimizer:
    """
    Brute-force grid search over strategy parameters.

    Parameters
    ----------
    data : pd.DataFrame
        OHLCV DataFrame used for all backtests.
    strategy_cls : type
        Strategy class to instantiate for each parameter combination.
    param_grid : dict
        Dict mapping param names → list of values to try.
        e.g. {"fast_window": [10, 20], "slow_window": [50, 100]}
    config : BacktestConfig, optional
        Shared broker configuration.
    metric : str
        Column from perf.summarize() to maximise.
        Default: "Sharpe Ratio".
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy_cls: Type[BaseStrategy],
        param_grid: Dict[str, List[Any]],
        config: Optional[BacktestConfig] = None,
        metric: str = "Sharpe Ratio",
    ) -> None:
        self.data         = data.copy()
        self.strategy_cls = strategy_cls
        self.param_grid   = param_grid
        self.config       = config or BacktestConfig()
        self.metric       = metric

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, verbose: bool = True) -> dict:
        """
        Execute all grid search combinations.

        Returns
        -------
        dict with keys:
          "leaderboard" — pd.DataFrame of all combinations ranked by metric
          "best_params" — dict of the best parameter combination
          "best_metric" — float value of the best metric
          "best_result" — full backtest result dict for the best run
        """
        combinations = self._expand_grid()
        rows         = []
        best_metric  = float("-inf")
        best_result  = None
        best_params  = None

        if verbose:
            print(f"\nGrid search: {len(combinations)} combinations "
                  f"× metric={self.metric}")
            print("-" * 60)

        for params in combinations:
            try:
                strategy = self.strategy_cls(params)
                engine   = Backtester(self.data, strategy, self.config)
                result   = engine.run()
                metric_val = float(result["summary"].get(self.metric, float("-inf")))
            except Exception as exc:
                # Invalid param combination (e.g. fast >= slow)
                metric_val = float("-inf")
                result = None

            row = {**params, self.metric: metric_val}
            rows.append(row)

            if metric_val > best_metric:
                best_metric = metric_val
                best_params = params.copy()
                best_result = result

        leaderboard = (
            pd.DataFrame(rows)
            .sort_values(self.metric, ascending=False)
            .reset_index(drop=True)
        )

        if verbose:
            print(leaderboard.to_string(index=False))
            print(f"\nBest params : {best_params}")
            print(f"Best {self.metric}: {best_metric:.4f}")

        return {
            "leaderboard": leaderboard,
            "best_params": best_params,
            "best_metric": best_metric,
            "best_result": best_result,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _expand_grid(self) -> List[Dict[str, Any]]:
        """Return the cartesian product of all parameter lists."""
        keys   = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        return [
            dict(zip(keys, combo))
            for combo in itertools.product(*values)
        ]
