"""
runover/execution/order.py
==========================
Immutable data models for orders and fills.

Design notes
------------
- Uses Python dataclasses for clarity and lightweight serialization.
- OrderSide / OrderType / OrderStatus use Enum for type safety.
- Fill.net_cost encodes the economic reality: buys incur costs,
  sells receive proceeds minus friction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class OrderSide(Enum):
    BUY  = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT  = "LIMIT"


class OrderStatus(Enum):
    PENDING  = "PENDING"
    FILLED   = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------

_order_counter: int = 0


@dataclass
class Order:
    """
    A trading order submitted to the simulated broker.

    Attributes
    ----------
    timestamp : datetime
        Bar timestamp when the order is created.
    symbol : str
        Instrument identifier.
    side : OrderSide
        BUY or SELL.
    qty : float
        Number of units to trade.
    order_type : OrderType
        MARKET (fill at next open) or LIMIT (fill if price reached).
    limit_price : float, optional
        Required for LIMIT orders.
    status : OrderStatus
        Lifecycle state; mutable by the broker.
    order_id : int
        Auto-incremented unique identifier.
    """
    timestamp:   datetime
    symbol:      str
    side:        OrderSide
    qty:         float
    order_type:  OrderType        = OrderType.MARKET
    limit_price: Optional[float]  = None
    status:      OrderStatus      = OrderStatus.PENDING
    order_id:    int              = field(default_factory=lambda: _next_id())

    def __post_init__(self) -> None:
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("LIMIT orders require a limit_price.")
        if self.qty <= 0:
            raise ValueError(f"Order qty must be positive, got {self.qty}.")

    def __repr__(self) -> str:
        px = f"{self.limit_price:.4f}" if self.limit_price else "MKT"
        return (
            f"Order(id={self.order_id}, {self.side.value} {self.qty:.0f} "
            f"{self.symbol} @ {px} [{self.status.value}])"
        )


def _next_id() -> int:
    global _order_counter
    _order_counter += 1
    return _order_counter


# ---------------------------------------------------------------------------
# Fill
# ---------------------------------------------------------------------------

@dataclass
class Fill:
    """
    A confirmed trade execution returned by the broker.

    Attributes
    ----------
    timestamp : datetime
        Bar timestamp when the fill occurred.
    symbol : str
        Instrument identifier.
    side : OrderSide
        BUY or SELL.
    qty : float
        Units filled.
    fill_price : float
        Price after slippage is applied.
    commission : float
        Commission cost in currency units.
    slippage : float
        Total slippage cost in currency units (|delta_price| * qty).
    """
    timestamp:   datetime
    symbol:      str
    side:        OrderSide
    qty:         float
    fill_price:  float
    commission:  float
    slippage:    float

    @property
    def gross_value(self) -> float:
        """Notional trade value before costs."""
        return self.fill_price * self.qty

    @property
    def total_cost(self) -> float:
        """Commission + slippage friction."""
        return self.commission + self.slippage

    @property
    def net_proceeds(self) -> float:
        """
        Net cash flow from this fill.
        Positive = cash received (sell), Negative = cash spent (buy).
        """
        if self.side == OrderSide.BUY:
            return -(self.gross_value + self.total_cost)
        else:
            return self.gross_value - self.total_cost

    def __repr__(self) -> str:
        return (
            f"Fill({self.side.value} {self.qty:.0f} {self.symbol} "
            f"@ {self.fill_price:.4f} | "
            f"comm={self.commission:.2f}, slip={self.slippage:.2f})"
        )
