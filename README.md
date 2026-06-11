# Runover — Quantitative Backtesting Framework

> A modular, production-grade trading strategy research tool with realistic
> transaction cost simulation, risk-adjusted performance analytics, and
> walk-forward validation.

---

## Features

| Category | Details |
|---|---|
| **Strategies** | MA Crossover (trend), Bollinger Mean Reversion |
| **Cost model** | Percentage + flat commission, proportional + fixed slippage |
| **Metrics** | Sharpe, Sortino, Calmar, Max Drawdown, Win Rate, Profit Factor |
| **Visualisation** | Equity curve, drawdown chart, trade markers |
| **Validation** | Walk-forward testing (in-sample / out-of-sample splits) |
| **Optimisation** | Grid search over strategy parameters |
| **Data** | CSV, Yahoo Finance, synthetic GBM generator |
| **Multi-asset** | Run the same strategy across multiple instruments |

---

## Architecture

```
runover/
├── data/
│   └── loader.py          # CSV, yfinance, synthetic GBM data
├── strategies/
│   ├── base.py            # Abstract BaseStrategy contract
│   ├── ma_crossover.py    # Dual MA Crossover (trend following)
│   └── mean_reversion.py  # Bollinger Band Mean Reversion
├── execution/
│   ├── order.py           # Order / Fill data models
│   └── broker.py          # SimulatedBroker + CostModel
├── analytics/
│   ├── metrics.py         # Performance metrics
│   └── visualizer.py      # Equity curve + drawdown charts
└── engine/
    ├── backtester.py      # Core event-driven backtesting loop
    ├── optimizer.py       # Grid search parameter optimisation
    └── walk_forward.py    # Walk-forward in-sample / OOS testing
```

**Separation of concerns:** data ingestion, strategy logic, order execution,
and performance analysis are fully decoupled. Adding a new strategy requires
only a single new file inheriting from `BaseStrategy`.

---

## Quick Start

```bash
pip install -r requirements.txt
python run_backtest.py
```

### Minimal example

```python
from runover.data.loader             import generate_synthetic_data
from runover.strategies.ma_crossover import MACrossoverStrategy
from runover.execution.broker        import CostModel
from runover.engine.backtester       import Backtester, BacktestConfig

# 1. Load data
data = generate_synthetic_data(n=500, seed=42)

# 2. Define strategy
strategy = MACrossoverStrategy({"fast_window": 20, "slow_window": 50})

# 3. Configure realistic trading costs
config = BacktestConfig(
    initial_capital   = 100_000,
    position_size_pct = 0.95,
    cost_model        = CostModel.realistic_equity(),  # 0.1% comm + 0.05% slippage
)

# 4. Run backtest
engine = Backtester(data, strategy, config)
result = engine.run()

# 5. Review results
print(result["summary"])
engine.plot()
```

---

## Strategies

### 1. MA Crossover (Trend Following)

Generates a **buy** signal when the fast moving average crosses above the slow
moving average (golden cross), and an **exit** signal on the death cross.

```python
from runover.strategies.ma_crossover import MACrossoverStrategy

strat = MACrossoverStrategy({
    "fast_window": 20,    # short-term MA period
    "slow_window": 50,    # long-term MA period
    "ma_type":     "SMA", # or "EMA"
})
```

**Why it works:** Exploits price momentum / trend persistence, which is
documented across asset classes (Jegadeesh & Titman 1993; Moskowitz et al. 2012).

### 2. Bollinger Band Mean Reversion

Enters **long** when the price falls below the lower Bollinger Band (oversold
condition), exits when the price reverts to the middle band.

```python
from runover.strategies.mean_reversion import BollingerMeanReversionStrategy

strat = BollingerMeanReversionStrategy({
    "window":  20,  # rolling window for SMA and std
    "num_std": 2.0, # band width (number of standard deviations)
})
```

**Why it works:** Mean reversion is statistically motivated — prices that
deviate significantly from their recent mean tend to revert. Works best in
range-bound, low-trending markets.

---

## Trading Cost Model

```python
from runover.execution.broker import CostModel

# Realistic retail equity (default)
cost = CostModel.realistic_equity()   # 0.1% commission + 0.05% slippage

# Futures (flat commission + 1 tick slippage)
cost = CostModel.realistic_futures()  # $2.50/contract + 1 tick

# Zero-cost baseline (for performance attribution)
cost = CostModel.zero_cost()

# Custom
cost = CostModel(
    commission_pct  = 0.0005,  # 0.05% (low-cost broker)
    slippage_pct    = 0.0003,  # 0.03% market impact
)
```

---

## Parameter Optimisation

```python
from runover.engine.optimizer import GridSearchOptimizer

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
print(results["leaderboard"])
print(results["best_params"])
```

**Note:** Always validate optimised parameters on out-of-sample data.
In-sample optimisation without OOS validation leads to over-fitting.

---

## Walk-Forward Testing

```python
from runover.engine.walk_forward import WalkForwardEngine

wf = WalkForwardEngine(
    data         = data,
    strategy_cls = MACrossoverStrategy,
    param_grid   = {"fast_window": [10, 20], "slow_window": [40, 60]},
    is_window    = 252,   # 1 year in-sample
    oos_window   = 63,    # 1 quarter OOS
)
result = wf.run()
print(result["oos_summary"])  # honest out-of-sample performance
```

---

## Performance Metrics

| Metric | Description |
|---|---|
| **Sharpe Ratio** | Risk-adjusted return: `(E[r] − rf) / σ(r) × √T` |
| **Sortino Ratio** | Sharpe using only downside deviation |
| **Calmar Ratio** | Annual return / Max Drawdown |
| **Max Drawdown** | Largest peak-to-trough equity decline |
| **Win Rate** | % of round-trip trades with positive P&L |
| **Profit Factor** | Gross profit / Gross loss (> 1.5 is strong) |
| **Annualised Return** | Geometric compounded annual growth |

---

## Anti-Look-Ahead Guarantee

Signals generated from bar `i` are only acted on at bar `i+1` (next Open).
This mirrors a real system's execution flow: observe the close, decide,
execute at tomorrow's open — eliminating a common source of backtest inflation.

---

## Dependencies

```
numpy >= 1.24
pandas >= 2.0
matplotlib >= 3.7
yfinance >= 0.2  (optional, for live data)
```

---

## License

BSD-3-Clause — original license retained.

---

## Roadmap

- [ ] Intraday (minute-bar) support
- [ ] Portfolio-level risk management (Kelly sizing, VaR)
- [ ] Monte Carlo simulation for confidence intervals
- [ ] Live paper-trading adapter (Alpaca API)
