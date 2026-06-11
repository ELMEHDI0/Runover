"""
runover/data/loader.py
======================
Data ingestion layer for the Runover backtesting framework.

Supports three data sources:
  1. CSV files     — load_csv()
  2. Yahoo Finance — load_yfinance()  (requires: pip install yfinance)
  3. Synthetic GBM — generate_synthetic_data()  (for testing/demos)

All loaders return a standardised DataFrame with:
  - DatetimeIndex (UTC-naive, sorted ascending)
  - Columns: Open, High, Low, Close, Volume (where available)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_csv(
    filepath: str,
    date_col: str = "Date",
    price_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    date_col : str
        Column to use as the DatetimeIndex. Defaults to "Date".
    price_cols : list of str, optional
        Columns to retain. Defaults to standard OHLCV names.

    Returns
    -------
    pd.DataFrame
        Clean OHLCV DataFrame with DatetimeIndex.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the date column is missing.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    if price_cols is None:
        price_cols = ["Open", "High", "Low", "Close", "Volume"]

    df = pd.read_csv(filepath, index_col=date_col, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=False)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="first")]

    # Retain only existing standard columns
    available = [c for c in price_cols if c in df.columns]
    if not available:
        raise ValueError(
            f"None of the expected price columns {price_cols} found in file."
        )

    df = df[available].copy()
    df.dropna(how="all", inplace=True)
    return df


def load_yfinance(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Ticker symbol, e.g. "SPY" or "AAPL".
    start : str
        Start date in "YYYY-MM-DD" format.
    end : str
        End date in "YYYY-MM-DD" format.
    interval : str
        Bar frequency. Common values: "1d", "1h", "1wk".

    Returns
    -------
    pd.DataFrame
        Clean OHLCV DataFrame.

    Raises
    ------
    ImportError
        If yfinance is not installed.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for live data. Install it with:\n"
            "  pip install yfinance"
        ) from exc

    df = yf.download(
        ticker, start=start, end=end,
        interval=interval, progress=False, auto_adjust=True,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.sort_index(inplace=True)
    df.dropna(how="all", inplace=True)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def generate_synthetic_data(
    n: int = 500,
    start_price: float = 100.0,
    drift: float = 0.0002,
    volatility: float = 0.015,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic OHLCV data using Geometric Brownian Motion.

    Useful for unit tests, demos, and strategy stress-testing when
    real market data is unavailable.

    Parameters
    ----------
    n : int
        Number of trading bars to generate.
    start_price : float
        Starting price level.
    drift : float
        Per-bar expected return (mu).
    volatility : float
        Per-bar return standard deviation (sigma).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic OHLCV DataFrame with a business-day DatetimeIndex.
    """
    rng = np.random.default_rng(seed)

    # GBM log-returns
    log_returns = rng.normal(drift - 0.5 * volatility**2, volatility, n)
    closes = start_price * np.exp(np.cumsum(log_returns))

    # Construct realistic OHLC from closes
    intraday_vol = volatility * 0.6
    range_mult = np.abs(rng.normal(0, intraday_vol, n))
    highs = closes * np.exp(range_mult)
    lows = closes * np.exp(-range_mult)
    opens = np.roll(closes, 1)
    opens[0] = start_price

    # Ensure OHLC constraints: Low <= Open, Close <= High
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    volumes = rng.integers(500_000, 5_000_000, n).astype(float)

    dates = pd.bdate_range(start="2020-01-01", periods=n)

    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows,
         "Close": closes, "Volume": volumes},
        index=dates,
    )
