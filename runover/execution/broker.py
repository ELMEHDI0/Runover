"""
runover/execution/broker.py
===========================
Simulated broker with configurable trading cost models.

Cost models implemented
-----------------------
- Percentage commission on trade value        (e.g. 0.1% per side)
- Flat commission per fill                    (e.g. $1.00/trade)
- Proportional slippage (% of price)          (e.g. 0.05% market impact)
- Fixed tick slippage                         (e.g. 0.01 per share)

Execution rules (anti look-ahead)
----------------------------------
- MARKET orders fill at the OPEN of the bar *after* the signal bar.
  This prevents the common backtesting mistake of using the signal
  bar's own close to execute — you never know the close in advance.
- LIMIT orders fill only when the bar's Low (buy) or High (sell)
  reaches the limit price during that bar.

Position accounting
-------------------
- Long-only by default (shorts disabled unless allow_short=True).
- Cash and positions tracked separately; equity = cash + open P&L.
- Average-cost FIFO for position tracking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .order import Fill, Order, OrderSide, OrderStatus, OrderType


# ---------------------------------------------------------------------------
# Cost Model
# ---------------------------------------------------------------------------

@dataclass
class CostModel:
    """
    Transaction cost parameters for the simulated broker.

    Parameters
    ----------
    commission_pct : float
        Commission as a fraction of gross trade value.
        0.001 = 0.1% per side (typical discount broker).
    commission_flat : float
        Fixed commission per fill in currency units.
    slippage_pct : float
        Slippage as a fraction of the execution price.
        0.0005 = 0.05% (reasonable for liquid equities).
    slippage_fixed : float
        Fixed slippage per unit in price terms (e.g. one tick = 0.01).
    """
    commission_pct:  float = 0.001   # 10 bps per side
    commission_flat: float = 0.0
    slippage_pct:    float = 0.0005  # 5 bps adverse fill
    slippage_fixed:  float = 0.0

    def commission(self, trade_value: float) -> float:
        return self.commission_flat + self.commission_pct * trade_value

    def slippage_per_unit(self, price: float) -> float:
        """Slippage in price units per share (always adverse)."""
        return self.slippage_fixed + self.slippage_pct * price

    @classmethod
    def zero_cost(cls) -> "CostModel":
        """Frictionless model — useful for baseline comparisons."""
        return cls(commission_pct=0.0, commission_flat=0.0,
                   slippage_pct=0.0, slippage_fixed=0.0)

    @classmethod
    def realistic_equity(cls) -> "CostModel":
        """Reasonable defaults for liquid US equities (retail broker)."""
        return cls(commission_pct=0.001, slippage_pct=0.0005)

    @classmethod
    def realistic_futures(cls) -> "CostModel":
        """Flat commission + 1-tick slippage model for futures."""
        return cls(commission_flat=2.50, commission_pct=0.0,
                   slippage_fixed=0.0078125, slippage_pct=0.0)


# ---------------------------------------------------------------------------
# Simulated Broker
# ---------------------------------------------------------------------------

class SimulatedBroker:
    """
    Bar-by-bar simulated broker.

    Tracks cash, positions, fills, and equity over the backtest period.

    Parameters
    ----------
    initial_capital : float
        Starting cash balance.
    cost_model : CostModel, optional
        Transaction cost configuration. Defaults to realistic equity costs.
    allow_short : bool
        Whether to permit net-short positions. Defaults to False.
    """

    def __init__(
        self,
        initial_capital: float,
        cost_model: Optional[CostModel] = None,
        allow_short: bool = False,
    ) -> None:
        self.initial_capital = initial_capital
        self.cash = float(initial_capital)
        self.cost_model = cost_model or CostModel.realistic_equity()
        self.allow_short = allow_short

        self.positions:   Dict[str, float] = {}   # symbol -> net qty
        self.avg_prices:  Dict[str, float] = {}   # symbol -> VWAP entry price
        self.fills:       List[Fill] = []
        self._equity_log: List[dict] = []

    # ------------------------------------------------------------------
    # Position queries
    # ------------------------------------------------------------------

    def get_position(self, symbol: str) -> float:
        return self.positions.get(symbol, 0.0)

    def get_avg_price(self, symbol: str) -> float:
        return self.avg_prices.get(symbol, 0.0)

    def portfolio_value(self, prices: Dict[str, float]) -> float:
        pos_value = sum(
            self.positions.get(sym, 0.0) * px
            for sym, px in prices.items()
        )
        return self.cash + pos_value

    # ------------------------------------------------------------------
    # Order execution
    # ------------------------------------------------------------------

    def execute(self, order: Order, bar: pd.Series) -> Optional[Fill]:
        """
        Attempt to execute an order against a single OHLCV bar.

        Returns a Fill on success, or None if the order was rejected /
        the limit price was not reached.
        """
        raw_price = self._get_execution_price(order, bar)
        if raw_price is None:
            return None  # limit not touched

        # Apply directional slippage (buy pays more, sell receives less)
        slip_unit = self.cost_model.slippage_per_unit(raw_price)
        if order.side == OrderSide.BUY:
            fill_price = raw_price + slip_unit
        else:
            fill_price = raw_price - slip_unit

        trade_value = fill_price * order.qty
        commission  = self.cost_model.commission(trade_value)
        slip_total  = slip_unit * order.qty

        # --- Risk check: sufficient cash for buys ---
        if order.side == OrderSide.BUY:
            required = trade_value + commission
            if required > self.cash:
                # Scale down qty to what we can afford
                affordable_value = self.cash - commission
                if affordable_value <= 0:
                    order.status = OrderStatus.REJECTED
                    return None
                order.qty = max(1.0, int(affordable_value / fill_price))
                trade_value = fill_price * order.qty
                commission  = self.cost_model.commission(trade_value)
                slip_total  = slip_unit * order.qty

        # --- Short-selling guard ---
        if order.side == OrderSide.SELL and not self.allow_short:
            held = self.get_position(order.symbol)
            if held <= 0:
                order.status = OrderStatus.REJECTED
                return None
            order.qty = min(order.qty, held)

        # --- Update cash ---
        if order.side == OrderSide.BUY:
            self.cash -= trade_value + commission
        else:
            self.cash += trade_value - commission

        # --- Update position (VWAP average price tracking) ---
        self._update_position(order.symbol, order.side, order.qty, fill_price)

        order.status = OrderStatus.FILLED

        fill = Fill(
            timestamp  = order.timestamp,
            symbol     = order.symbol,
            side       = order.side,
            qty        = order.qty,
            fill_price = fill_price,
            commission = commission,
            slippage   = slip_total,
        )
        self.fills.append(fill)
        return fill

    def _get_execution_price(
        self, order: Order, bar: pd.Series
    ) -> Optional[float]:
        """Return the raw (pre-slippage) execution price, or None if not filled."""
        if order.order_type == OrderType.MARKET:
            return float(bar["Open"])

        if order.order_type == OrderType.LIMIT:
            lp = order.limit_price
            if order.side == OrderSide.BUY and bar["Low"] <= lp:
                return min(lp, float(bar["Open"]))   # best possible fill
            if order.side == OrderSide.SELL and bar["High"] >= lp:
                return max(lp, float(bar["Open"]))
            return None

        raise ValueError(f"Unknown OrderType: {order.order_type}")

    def _update_position(
        self, symbol: str, side: OrderSide, qty: float, price: float
    ) -> None:
        prev_qty  = self.positions.get(symbol, 0.0)
        prev_avg  = self.avg_prices.get(symbol, 0.0)

        if side == OrderSide.BUY:
            new_qty = prev_qty + qty
            if new_qty > 0:
                self.avg_prices[symbol] = (
                    (prev_avg * prev_qty + price * qty) / new_qty
                )
            self.positions[symbol] = new_qty
        else:
            new_qty = prev_qty - qty
            self.positions[symbol] = new_qty
            if new_qty == 0:
                self.avg_prices.pop(symbol, None)

    # ------------------------------------------------------------------
    # Equity tracking
    # ------------------------------------------------------------------

    def mark_to_market(
        self, timestamp, prices: Dict[str, float]
    ) -> float:
        """Record portfolio equity at the current bar's prices."""
        pos_value = sum(
            self.positions.get(sym, 0.0) * px
            for sym, px in prices.items()
        )
        equity = self.cash + pos_value
        self._equity_log.append(
            {"timestamp": timestamp,
             "cash": self.cash,
             "position_value": pos_value,
             "equity": equity}
        )
        return equity

    def get_equity_series(self) -> pd.Series:
        """Return the full equity time series as a pd.Series."""
        if not self._equity_log:
            return pd.Series(dtype=float)
        df = pd.DataFrame(self._equity_log).set_index("timestamp")
        return df["equity"]

    def get_trade_log(self) -> pd.DataFrame:
        """Return all fills as a tidy DataFrame."""
        if not self.fills:
            return pd.DataFrame()
        rows = [
            {
                "timestamp":  f.timestamp,
                "symbol":     f.symbol,
                "side":       f.side.value,
                "qty":        f.qty,
                "fill_price": f.fill_price,
                "commission": f.commission,
                "slippage":   f.slippage,
                "net_proceeds": f.net_proceeds,
            }
            for f in self.fills
        ]
        return pd.DataFrame(rows).set_index("timestamp")
