"""S2: Zarattini Opening Range Breakout (5-min ORB + relative-volume filter).

Hypothesis (Zarattini et al. SSRN 4729284):
  - 5-min opening range (9:30-9:35 ET) defines high/low
  - Long if break above OR-high with relative volume > 1.0 vs 14-day avg
  - Short if break below OR-low with same filter
  - Exit at close or stop at OR-mid
  - Reported Sharpe 2.81, alpha 36% (2016-2023)
"""
from __future__ import annotations

from datetime import time as dtime

import numpy as np
import pandas as pd

from ..data.bars import regular_hours_only, to_et


def build_s2_features(bars_5m: pd.DataFrame, rvol_lookback: int = 14) -> pd.DataFrame:
    """Build per-day ORB features and entry/exit signals.

    Returns DataFrame indexed by date with columns:
      or_high, or_low, or_mid, or_volume, avg_or_volume_14d, rvol,
      first_break_dir, first_break_price, first_break_time,
      close_price, strategy_return
    """
    et = to_et(bars_5m)
    et = regular_hours_only(et)

    or_start = dtime(9, 30)
    or_end = dtime(9, 35)  # 5-min OR: single bar 09:30-09:35

    daily = []
    for trade_date, day_df in et.groupby(et.index.date):
        try:
            or_bar = day_df[day_df.index.time == or_start].iloc[0]
        except IndexError:
            continue
        or_high = or_bar["high"]
        or_low = or_bar["low"]
        or_vol = or_bar["volume"]

        # Bars after the OR
        post = day_df[day_df.index.time > or_end]
        if post.empty:
            continue

        # First breakout direction
        first_break_dir = 0
        first_break_price = np.nan
        first_break_time = pd.NaT
        for ts, row in post.iterrows():
            if row["high"] > or_high:
                first_break_dir = 1
                first_break_price = or_high  # assume fill at break level
                first_break_time = ts
                break
            if row["low"] < or_low:
                first_break_dir = -1
                first_break_price = or_low
                first_break_time = ts
                break

        close_price = post["close"].iloc[-1]
        daily.append(
            {
                "date": pd.Timestamp(trade_date),
                "or_high": or_high,
                "or_low": or_low,
                "or_mid": (or_high + or_low) / 2,
                "or_volume": or_vol,
                "first_break_dir": first_break_dir,
                "first_break_price": first_break_price,
                "first_break_time": first_break_time,
                "close_price": close_price,
            }
        )
    feat = pd.DataFrame(daily).set_index("date").sort_index()

    # Relative volume vs 14-day average OR volume
    feat["avg_or_volume_14d"] = feat["or_volume"].rolling(rvol_lookback).mean().shift(1)
    feat["rvol"] = feat["or_volume"] / feat["avg_or_volume_14d"]

    # Strategy return: hold to close from breakout price, filter rvol > 1
    def calc_ret(row):
        if row["first_break_dir"] == 0 or pd.isna(row["rvol"]) or row["rvol"] < 1.0:
            return 0.0
        entry = row["first_break_price"]
        return (row["close_price"] - entry) / entry * row["first_break_dir"]

    feat["strategy_return"] = feat.apply(calc_ret, axis=1)
    return feat
