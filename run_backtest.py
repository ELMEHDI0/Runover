"""
run_backtest.py
===============
Runover Framework — Full Feature Demonstration

Covers:
  1.  Synthetic data generation (reproducible, no API key needed)
  2.  Strategy 1 — MA Crossover         (trend following)
  3.  Strategy 2 — Bollinger Mean Rev.  (mean reversion)
  4.  Realistic trading costs (commission + slippage)
  5.  Performance metrics (Sharpe, drawdown, win rate, profit factor…)
  6.  Equity curve + drawdown visualisation
  7.  Buy-and-hold benchmark comparison
  8.  Multi-asset support
  9.  Parameter grid search (in-sample optimisation)
  10. Walk-forward testing (out-of-sample validation)

Run:
    python run_backtest.py
"""

import matplotlib
matplotlib.use("Agg")          # headless rendering — remove for interactive use
import matplotlib.pyplot as plt
import pandas as pd

from runover.data.loader       import generate_synthetic_data, load_csv
from runover.strategies.ma_crossover   import MACrossoverStrategy
from runover.strategies.mean_reversion import BollingerMeanReversionStrategy
from runover.execution.broker  import CostModel
from runover.engine.backtester import Backtester, BacktestConfig
from runover.engine.optimizer  import GridSearchOptimizer
from runover.engine.walk_forward import WalkForwardEngine
from runover.analytics         import metrics as perf
from runover.analytics.visualizer import plot_comparison

# =============================================================================
# 0. Configuration
# =============================================================================
INITIAL_CAPITAL = 100_000.0
OUTPUT_DIR      = "output/"

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Realistic equity cost model (0.1% commission + 0.05% slippage)
COST_MODEL = CostModel.realistic_equity()

config = BacktestConfig(
    initial_capital   = INITIAL_CAPITAL,
    position_size_pct = 0.95,
    cost_model        = COST_MODEL,
    allow_short       = False,
    periods_per_year  = 252,
)

# =============================================================================
# 1. Load data
# =============================================================================
print("=" * 60)
print("  RUNOVER — Production-Grade Backtesting Framework")
print("=" * 60)

# Synthetic data — two different market regimes
print("\n[1] Generating synthetic data...")
data_trending   = generate_synthetic_data(n=500, drift=0.0004,  volatility=0.012, seed=1)
data_ranging    = generate_synthetic_data(n=500, drift=0.0,     volatility=0.015, seed=2)
data_main       = generate_synthetic_data(n=800, drift=0.0002,  volatility=0.015, seed=42)

print(f"    Main dataset: {len(data_main)} bars "
      f"({data_main.index[0].date()} → {data_main.index[-1].date()})")

# =============================================================================
# 2. Strategy 1 — MA Crossover (Trend Following)
# =============================================================================
print("\n[2] Running MA Crossover strategy (trend following)...")

ma_strategy = MACrossoverStrategy({
    "fast_window": 20,
    "slow_window": 50,
    "ma_type":     "SMA",
})
ma_engine  = Backtester(data_main, ma_strategy, config)
ma_result  = ma_engine.run()

print("    --- MA Crossover Results ---")
print(ma_result["summary"].to_string())
ma_engine.plot(save_path=f"{OUTPUT_DIR}ma_crossover_results.png")
print(f"    Chart saved → {OUTPUT_DIR}ma_crossover_results.png")

# =============================================================================
# 3. Strategy 2 — Bollinger Band Mean Reversion
# =============================================================================
print("\n[3] Running Bollinger Mean Reversion strategy...")

bb_strategy = BollingerMeanReversionStrategy({
    "window":  20,
    "num_std": 2.0,
})
bb_engine  = Backtester(data_main, bb_strategy, config)
bb_result  = bb_engine.run()

print("    --- Bollinger Mean Reversion Results ---")
print(bb_result["summary"].to_string())
bb_engine.plot(save_path=f"{OUTPUT_DIR}bollinger_mr_results.png")
print(f"    Chart saved → {OUTPUT_DIR}bollinger_mr_results.png")

# =============================================================================
# 4. Cost model impact demo
# =============================================================================
print("\n[4] Cost model impact (zero cost vs realistic)...")

zero_config = BacktestConfig(
    initial_capital   = INITIAL_CAPITAL,
    position_size_pct = 0.95,
    cost_model        = CostModel.zero_cost(),
)
ma_no_cost = Backtester(data_main, MACrossoverStrategy({"fast_window": 20, "slow_window": 50}), zero_config).run()

print(f"    No-cost  total return: {ma_no_cost['summary']['Total Return (%)']:>8.2f}%")
print(f"    Realistic total return: {ma_result['summary']['Total Return (%)']:>7.2f}%")
cost_drag = ma_no_cost['summary']['Total Return (%)'] - ma_result['summary']['Total Return (%)']
print(f"    Cost drag:             {cost_drag:>8.2f}%")

# =============================================================================
# 5. Multi-asset support
# =============================================================================
print("\n[5] Multi-asset backtest (SPY, QQQ, IWM proxies)...")

assets = {
    "SPY_proxy": generate_synthetic_data(n=800, drift=0.0003, volatility=0.013, seed=10),
    "QQQ_proxy": generate_synthetic_data(n=800, drift=0.0005, volatility=0.018, seed=20),
    "IWM_proxy": generate_synthetic_data(n=800, drift=0.0002, volatility=0.016, seed=30),
}

asset_results = {}
asset_equities = {}
for name, asset_data in assets.items():
    strat = MACrossoverStrategy({"fast_window": 20, "slow_window": 50})
    eng   = Backtester(asset_data, strat, config)
    res   = eng.run()
    asset_results[name] = res["summary"]
    asset_equities[name] = res["equity"]
    print(f"    {name}: Sharpe={res['summary']['Sharpe Ratio']:.3f}  "
          f"Return={res['summary']['Total Return (%)']:.2f}%  "
          f"MaxDD={res['summary']['Max Drawdown (%)']:.2f}%")

# Multi-asset comparison chart
fig_multi = plot_comparison(asset_equities, save_path=f"{OUTPUT_DIR}multi_asset_comparison.png")
print(f"    Comparison chart saved → {OUTPUT_DIR}multi_asset_comparison.png")
plt.close("all")

# =============================================================================
# 6. Parameter grid search
# =============================================================================
print("\n[6] Grid search — MA Crossover parameter optimisation...")
print("    (in-sample only — see walk-forward for OOS validation)\n")

param_grid = {
    "fast_window": [10, 20, 30],
    "slow_window": [40, 60, 80, 100],
}

opt = GridSearchOptimizer(
    data         = data_main,
    strategy_cls = MACrossoverStrategy,
    param_grid   = param_grid,
    config       = config,
    metric       = "Sharpe Ratio",
)
opt_result = opt.run(verbose=True)

best_params = opt_result["best_params"]
print(f"\n    Best in-sample params: {best_params}")

# =============================================================================
# 7. Walk-forward testing
# =============================================================================
print("\n[7] Walk-forward testing (IS=252, OOS=63 bars per fold)...\n")

wf = WalkForwardEngine(
    data         = data_main,
    strategy_cls = MACrossoverStrategy,
    param_grid   = {"fast_window": [10, 20], "slow_window": [40, 60, 80]},
    is_window    = 252,
    oos_window   = 63,
    config       = config,
)
wf_result = wf.run()

print("\n    === Walk-Forward OOS Summary ===")
if len(wf_result["oos_equity"]) > 1:
    print(wf_result["oos_summary"].to_string())
else:
    print("    Insufficient data for walk-forward summary.")

# =============================================================================
# 8. Final comparison table
# =============================================================================
print("\n" + "=" * 60)
print("  FINAL STRATEGY COMPARISON")
print("=" * 60)

comparison = pd.DataFrame({
    "MA Crossover":          ma_result["summary"],
    "Bollinger MR":          bb_result["summary"],
}).T

key_metrics = [
    "Total Return (%)", "Sharpe Ratio", "Max Drawdown (%)",
    "Win Rate (%)", "Profit Factor", "Total Closed Trades"
]
print(comparison[key_metrics].to_string())
print("\n✓ All results written to:", OUTPUT_DIR)
print("=" * 60)
