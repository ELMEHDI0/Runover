"""
tests/test_framework.py
========================
Unit tests for the Runover backtesting framework.

Covers:
  - Data loading and synthetic generation
  - Order/Fill models and broker execution
  - MA Crossover and Bollinger signal generation
  - Performance metric calculations
  - Full backtester integration (smoke test)
  - Cost model impact verification

Run with:
    python -m pytest tests/ -v
    # or
    python tests/test_framework.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from runover.data.loader import generate_synthetic_data
from runover.execution.order import (
    Fill, Order, OrderSide, OrderStatus, OrderType,
)
from runover.execution.broker import CostModel, SimulatedBroker
from runover.strategies.ma_crossover import MACrossoverStrategy
from runover.strategies.mean_reversion import BollingerMeanReversionStrategy
from runover.analytics import metrics as perf
from runover.engine.backtester import Backtester, BacktestConfig


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def make_data(n: int = 300, seed: int = 0) -> pd.DataFrame:
    return generate_synthetic_data(n=n, seed=seed)


def make_bar(open_=100.0, high=102.0, low=98.0, close=101.0, volume=1_000_000):
    return pd.Series(
        {"Open": open_, "High": high, "Low": low,
         "Close": close, "Volume": volume}
    )


# ===========================================================================
# Data layer
# ===========================================================================

class TestDataLoader(unittest.TestCase):

    def test_synthetic_shape(self):
        df = generate_synthetic_data(n=200)
        self.assertEqual(df.shape[0], 200)
        self.assertIn("Close", df.columns)
        self.assertIn("Volume", df.columns)

    def test_synthetic_reproducible(self):
        a = generate_synthetic_data(n=50, seed=99)
        b = generate_synthetic_data(n=50, seed=99)
        pd.testing.assert_frame_equal(a, b)

    def test_synthetic_ohlc_constraints(self):
        df = generate_synthetic_data(n=500)
        self.assertTrue((df["High"] >= df["Close"]).all())
        self.assertTrue((df["Low"]  <= df["Close"]).all())
        self.assertTrue((df["High"] >= df["Open"]).all())
        self.assertTrue((df["Low"]  <= df["Open"]).all())

    def test_synthetic_positive_prices(self):
        df = generate_synthetic_data(n=200)
        self.assertTrue((df["Close"] > 0).all())


# ===========================================================================
# Execution layer
# ===========================================================================

class TestOrder(unittest.TestCase):

    def test_market_order_creation(self):
        o = Order(
            timestamp  = datetime.now(),
            symbol     = "TEST",
            side       = OrderSide.BUY,
            qty        = 100,
        )
        self.assertEqual(o.status, OrderStatus.PENDING)
        self.assertEqual(o.order_type, OrderType.MARKET)

    def test_zero_qty_rejected(self):
        with self.assertRaises(ValueError):
            Order(timestamp=datetime.now(), symbol="X",
                  side=OrderSide.BUY, qty=0)

    def test_limit_order_requires_price(self):
        with self.assertRaises(ValueError):
            Order(timestamp=datetime.now(), symbol="X",
                  side=OrderSide.BUY, qty=10,
                  order_type=OrderType.LIMIT)

    def test_fill_net_proceeds_buy(self):
        f = Fill(
            timestamp  = datetime.now(),
            symbol     = "X",
            side       = OrderSide.BUY,
            qty        = 100,
            fill_price = 50.0,
            commission = 5.0,
            slippage   = 2.0,
        )
        # Buy: pays price*qty + costs → negative proceeds
        self.assertLess(f.net_proceeds, 0)
        self.assertAlmostEqual(f.net_proceeds, -(100 * 50.0 + 5.0 + 2.0))

    def test_fill_net_proceeds_sell(self):
        f = Fill(
            timestamp  = datetime.now(),
            symbol     = "X",
            side       = OrderSide.SELL,
            qty        = 100,
            fill_price = 55.0,
            commission = 5.0,
            slippage   = 2.0,
        )
        self.assertGreater(f.net_proceeds, 0)
        self.assertAlmostEqual(f.net_proceeds, 100 * 55.0 - 5.0 - 2.0)


class TestCostModel(unittest.TestCase):

    def test_zero_cost_model(self):
        cm = CostModel.zero_cost()
        self.assertEqual(cm.commission(1000), 0.0)
        self.assertEqual(cm.slippage_per_unit(100.0), 0.0)

    def test_realistic_equity_costs(self):
        cm = CostModel.realistic_equity()
        comm = cm.commission(10_000)
        self.assertAlmostEqual(comm, 10.0)  # 0.1% of 10,000

    def test_slippage_adverse(self):
        cm = CostModel(slippage_pct=0.01)
        slip = cm.slippage_per_unit(100.0)
        self.assertGreater(slip, 0)  # buy pays more


class TestSimulatedBroker(unittest.TestCase):

    def _broker(self, capital=50_000):
        return SimulatedBroker(capital, CostModel.zero_cost())

    def test_buy_reduces_cash(self):
        broker = self._broker(50_000)
        order  = Order(datetime.now(), "SPY", OrderSide.BUY, 100)
        bar    = make_bar(open_=100.0)
        fill   = broker.execute(order, bar)
        self.assertIsNotNone(fill)
        self.assertLess(broker.cash, 50_000)

    def test_position_tracked_after_buy(self):
        broker = self._broker()
        order  = Order(datetime.now(), "SPY", OrderSide.BUY, 200)
        broker.execute(order, make_bar(open_=50.0))
        self.assertEqual(broker.get_position("SPY"), 200)

    def test_sell_increases_cash(self):
        broker = self._broker()
        buy = Order(datetime.now(), "SPY", OrderSide.BUY, 100)
        broker.execute(buy, make_bar(open_=100.0))
        cash_after_buy = broker.cash
        sell = Order(datetime.now(), "SPY", OrderSide.SELL, 100)
        broker.execute(sell, make_bar(open_=110.0))
        self.assertGreater(broker.cash, cash_after_buy)

    def test_flat_sell_rejected_no_short(self):
        broker = self._broker()
        order  = Order(datetime.now(), "SPY", OrderSide.SELL, 50)
        fill   = broker.execute(order, make_bar())
        self.assertIsNone(fill)

    def test_market_order_fills_at_open(self):
        broker = self._broker()
        order  = Order(datetime.now(), "SPY", OrderSide.BUY, 1)
        fill   = broker.execute(order, make_bar(open_=123.45))
        self.assertAlmostEqual(fill.fill_price, 123.45)

    def test_equity_mark_to_market(self):
        broker = self._broker(10_000)
        order  = Order(datetime.now(), "SPY", OrderSide.BUY, 50)
        broker.execute(order, make_bar(open_=100.0))
        # Mark at 110 → position worth 5500, plus remaining cash
        eq = broker.mark_to_market(datetime.now(), {"SPY": 110.0})
        self.assertGreater(eq, 10_000)


# ===========================================================================
# Strategy layer
# ===========================================================================

class TestMACrossover(unittest.TestCase):

    def test_invalid_params_raises(self):
        with self.assertRaises(ValueError):
            MACrossoverStrategy({"fast_window": 50, "slow_window": 20})

    def test_signals_correct_length(self):
        data  = make_data(200)
        strat = MACrossoverStrategy({"fast_window": 10, "slow_window": 30})
        sigs  = strat.generate_signals(data)
        self.assertEqual(len(sigs), len(data))

    def test_warmup_is_zero(self):
        data  = make_data(200)
        strat = MACrossoverStrategy({"fast_window": 10, "slow_window": 50})
        sigs  = strat.generate_signals(data)
        self.assertTrue((sigs.iloc[:50] == 0).all(),
                        "Warm-up period must be zero")

    def test_signal_values_constrained(self):
        data  = make_data(300)
        strat = MACrossoverStrategy({"fast_window": 20, "slow_window": 60})
        sigs  = strat.generate_signals(data)
        allowed = {-1.0, 0.0, 1.0}
        self.assertTrue(set(sigs.unique()).issubset(allowed))

    def test_get_indicators_returns_two_series(self):
        data  = make_data(100)
        strat = MACrossoverStrategy({"fast_window": 5, "slow_window": 20})
        inds  = strat.get_indicators(data)
        self.assertEqual(len(inds.columns), 2)

    def test_ema_mode(self):
        data  = make_data(200)
        strat = MACrossoverStrategy({"fast_window": 10, "slow_window": 30,
                                     "ma_type": "EMA"})
        sigs  = strat.generate_signals(data)
        self.assertEqual(len(sigs), len(data))


class TestBollingerMR(unittest.TestCase):

    def test_signals_correct_length(self):
        data  = make_data(200)
        strat = BollingerMeanReversionStrategy({"window": 20})
        sigs  = strat.generate_signals(data)
        self.assertEqual(len(sigs), len(data))

    def test_signal_values_constrained(self):
        data  = make_data(300)
        strat = BollingerMeanReversionStrategy({"window": 20, "num_std": 2.0})
        sigs  = strat.generate_signals(data)
        allowed = {-1.0, 0.0, 1.0}
        self.assertTrue(set(sigs.unique()).issubset(allowed))

    def test_get_bands_returns_dataframe(self):
        data  = make_data(100)
        strat = BollingerMeanReversionStrategy()
        bands = strat.get_indicators(data)
        self.assertIn("mid",   bands.columns)
        self.assertIn("upper", bands.columns)
        self.assertIn("lower", bands.columns)

    def test_upper_above_lower(self):
        data  = make_data(200)
        strat = BollingerMeanReversionStrategy({"window": 20})
        bands = strat.get_indicators(data).dropna()
        self.assertTrue((bands["upper"] > bands["lower"]).all())


# ===========================================================================
# Analytics layer
# ===========================================================================

class TestMetrics(unittest.TestCase):

    def _equity(self):
        """Monotonically increasing equity for sanity checks."""
        dates  = pd.date_range("2020-01-01", periods=252, freq="B")
        values = 100_000 * (1 + np.linspace(0, 0.20, 252))
        return pd.Series(values, index=dates)

    def test_total_return_positive(self):
        eq = self._equity()
        self.assertGreater(perf.total_return(eq), 0)

    def test_max_drawdown_negative(self):
        eq = self._equity()
        self.assertLessEqual(perf.max_drawdown(eq), 0)

    def test_drawdown_zero_for_monotone(self):
        eq = self._equity()
        dd = perf.max_drawdown(eq)
        self.assertAlmostEqual(dd, 0.0, places=6)

    def test_sharpe_positive_for_rising(self):
        eq = self._equity()
        sr = perf.sharpe_ratio(eq)
        self.assertGreater(sr, 0)

    def test_win_rate_empty_fills(self):
        self.assertEqual(perf.win_rate([]), 0.0)

    def test_profit_factor_empty_fills(self):
        self.assertEqual(perf.profit_factor([]), 0.0)

    def test_win_rate_all_winners(self):
        ts = datetime.now()
        fills = [
            Fill(ts, "X", OrderSide.BUY,  100, 100.0, 0.0, 0.0),
            Fill(ts, "X", OrderSide.SELL, 100, 110.0, 0.0, 0.0),
        ]
        self.assertAlmostEqual(perf.win_rate(fills), 1.0)

    def test_win_rate_all_losers(self):
        ts = datetime.now()
        fills = [
            Fill(ts, "X", OrderSide.BUY,  100, 110.0, 0.0, 0.0),
            Fill(ts, "X", OrderSide.SELL, 100, 100.0, 0.0, 0.0),
        ]
        self.assertAlmostEqual(perf.win_rate(fills), 0.0)

    def test_profit_factor_profitable(self):
        ts = datetime.now()
        fills = [
            Fill(ts, "X", OrderSide.BUY,  100, 100.0, 0.0, 0.0),
            Fill(ts, "X", OrderSide.SELL, 100, 120.0, 0.0, 0.0),
        ]
        self.assertGreater(perf.profit_factor(fills), 1.0)

    def test_summarize_returns_series(self):
        eq = self._equity()
        summary = perf.summarize(eq, [], 100_000)
        self.assertIsInstance(summary, pd.Series)
        self.assertIn("Sharpe Ratio", summary.index)
        self.assertIn("Max Drawdown (%)", summary.index)


# ===========================================================================
# Integration (backtester)
# ===========================================================================

class TestBacktesterIntegration(unittest.TestCase):

    def _run(self, strategy, n=300, seed=7):
        data   = make_data(n=n, seed=seed)
        config = BacktestConfig(
            initial_capital   = 50_000,
            position_size_pct = 0.95,
            cost_model        = CostModel.realistic_equity(),
        )
        engine = Backtester(data, strategy, config)
        return engine.run(), config

    def test_ma_crossover_result_keys(self):
        result, _ = self._run(MACrossoverStrategy(
            {"fast_window": 10, "slow_window": 30}
        ))
        for key in ("equity", "benchmark", "fills", "signals", "summary"):
            self.assertIn(key, result)

    def test_bollinger_result_keys(self):
        result, _ = self._run(BollingerMeanReversionStrategy(
            {"window": 15, "num_std": 2.0}
        ))
        for key in ("equity", "benchmark", "fills", "signals", "summary"):
            self.assertIn(key, result)

    def test_equity_starts_near_initial_capital(self):
        result, config = self._run(MACrossoverStrategy(
            {"fast_window": 10, "slow_window": 30}
        ))
        first_equity = result["equity"].iloc[0]
        self.assertAlmostEqual(
            first_equity, config.initial_capital, delta=config.initial_capital * 0.05
        )

    def test_equity_all_positive(self):
        result, _ = self._run(MACrossoverStrategy(
            {"fast_window": 10, "slow_window": 30}
        ))
        self.assertTrue((result["equity"] > 0).all())

    def test_cost_drag_is_non_negative(self):
        data   = make_data(300, seed=5)
        strat_cls = MACrossoverStrategy
        params    = {"fast_window": 10, "slow_window": 30}

        zero_cfg = BacktestConfig(cost_model=CostModel.zero_cost())
        real_cfg = BacktestConfig(cost_model=CostModel.realistic_equity())

        r_zero = Backtester(data, strat_cls(params), zero_cfg).run()
        r_real = Backtester(data, strat_cls(params), real_cfg).run()

        self.assertGreaterEqual(
            r_zero["summary"]["Total Return (%)"],
            r_real["summary"]["Total Return (%)"],
            "Realistic costs should reduce (or match) zero-cost returns",
        )

    def test_no_trades_on_flat_data(self):
        """Strategy should not trade on constant-price data."""
        dates = pd.bdate_range("2020-01-01", periods=100)
        flat  = pd.DataFrame(
            {"Open": 100.0, "High": 100.0, "Low": 100.0,
             "Close": 100.0, "Volume": 1_000_000.0},
            index=dates,
        )
        strat  = MACrossoverStrategy({"fast_window": 5, "slow_window": 20})
        result = Backtester(flat, strat, BacktestConfig()).run()
        self.assertEqual(len(result["fills"]), 0)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
