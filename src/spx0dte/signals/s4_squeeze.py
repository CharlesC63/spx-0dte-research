"""S4: Squeeze Ultra L2+L3 concurrent (Bollinger Band inside Keltner Channel).

Hypothesis (Carter TTM Squeeze + your Squeeze Ultra spec):
  - L2 = BB(20,2) inside KC(20, 1.5 ATR) → mid squeeze
  - L3 = BB(20,2) inside KC(20, 2.0 ATR) → tight squeeze
  - L2+L3 concurrent + EMA8>EMA13>EMA21 + rising EMA13/21 = "ideal squeeze"
  - Reported 78.7% win rate (Carter 630-trade backtest, NOT independently verified)

This is the 9-indicator stack's strongest candidate. Test it standalone first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _atr(df: pd.DataFrame, n: int = 20) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(n).mean()


def build_s4_features(bars: pd.DataFrame, bb_n: int = 20, bb_k: float = 2.0) -> pd.DataFrame:
    """Compute Squeeze Ultra L1/L2/L3 + EMA ribbon + entry signal.

    Args:
        bars: OHLCV DataFrame with UTC tz index
        bb_n: Bollinger lookback (default 20)
        bb_k: Bollinger std multiplier (default 2.0)

    Returns:
        Original df + columns:
          bb_upper, bb_lower, kc_upper_L1/L2/L3, kc_lower_L1/L2/L3,
          squeeze_L1, squeeze_L2, squeeze_L3 (bool),
          ema8, ema13, ema21, is_bullish, is_sloping_up,
          ideal_squeeze_fire (bool)
    """
    df = bars.copy()
    close = df["close"].astype(float)
    typical = (df["high"] + df["low"] + df["close"]) / 3

    # Bollinger Bands on close
    bb_mid = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    df["bb_upper"] = bb_mid + bb_k * bb_std
    df["bb_lower"] = bb_mid - bb_k * bb_std

    # Keltner Channels (3 tightness levels)
    kc_mid = typical.rolling(bb_n).mean()
    atr = _atr(df, bb_n)
    for level, mult in [("L1", 1.0), ("L2", 1.5), ("L3", 2.0)]:
        df[f"kc_upper_{level}"] = kc_mid + mult * atr
        df[f"kc_lower_{level}"] = kc_mid - mult * atr
        df[f"squeeze_{level}"] = (df["bb_upper"] <= df[f"kc_upper_{level}"]) & (
            df["bb_lower"] >= df[f"kc_lower_{level}"]
        )

    # EMA ribbon
    df["ema8"] = _ema(close, 8)
    df["ema13"] = _ema(close, 13)
    df["ema21"] = _ema(close, 21)
    df["is_bullish"] = (df["ema8"] > df["ema13"]) & (df["ema13"] > df["ema21"])
    df["is_sloping_up"] = (df["ema13"] > df["ema13"].shift(1)) & (df["ema21"] > df["ema21"].shift(1))

    # Ideal squeeze: L2 active AND bullish AND sloping up (per master memory note)
    df["ideal_squeeze_long"] = df["squeeze_L2"] & df["is_bullish"] & df["is_sloping_up"]
    df["ideal_squeeze_short"] = (
        df["squeeze_L2"]
        & (df["ema8"] < df["ema13"])
        & (df["ema13"] < df["ema21"])
        & (df["ema13"] < df["ema13"].shift(1))
    )

    # L2+L3 concurrent = strongest setup
    df["L2_L3_concurrent"] = df["squeeze_L2"] & df["squeeze_L3"]

    return df
