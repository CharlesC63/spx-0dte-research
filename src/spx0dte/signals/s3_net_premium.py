"""S3: UW net premium / market tide as intraday directional signal.

Hypothesis (analogue of Lee, Ryu, Yang 2021 vega-neutral OI):
  - Cumulative net call premium minus net put premium predicts forward
    5-30 min SPX returns with t-stat 3-5.
  - Use UW /api/market/market-tide (5-min interval) or
    /api/stock/SPY/net-prem-ticks for SPY-specific.

Feature:
  - npd = (net_call_premium - net_put_premium) per 5-min bar
  - npd_zscore = (npd - rolling_mean_20) / rolling_std_20  (intraday)
  - Signal: npd_zscore > +1 → bullish; < -1 → bearish
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_s3_features(market_tide_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw market-tide rows into z-scored net-premium signal.

    Expects columns: timestamp, net_call_premium, net_put_premium
    """
    if market_tide_df.empty:
        return pd.DataFrame()
    df = market_tide_df.copy()
    if "timestamp" not in df.columns:
        # /api/stock/{t}/net-prem-ticks uses different schema
        ts_col = "time" if "time" in df.columns else df.columns[0]
        df = df.rename(columns={ts_col: "timestamp"})
    df = df.set_index("timestamp").sort_index()

    if "net_call_premium" in df.columns and "net_put_premium" in df.columns:
        df["npd"] = df["net_call_premium"].astype(float) - df["net_put_premium"].astype(float)
    elif "net_premium" in df.columns:
        df["npd"] = df["net_premium"].astype(float)
    else:
        raise ValueError(f"Cannot find net-premium columns. Got: {list(df.columns)}")

    # Rolling z-score (20 bars = 100 min intraday window)
    df["npd_mean"] = df["npd"].rolling(20, min_periods=5).mean()
    df["npd_std"] = df["npd"].rolling(20, min_periods=5).std()
    df["npd_zscore"] = (df["npd"] - df["npd_mean"]) / df["npd_std"].replace(0, np.nan)

    df["signal_dir"] = 0
    df.loc[df["npd_zscore"] > 1.0, "signal_dir"] = 1
    df.loc[df["npd_zscore"] < -1.0, "signal_dir"] = -1

    return df
