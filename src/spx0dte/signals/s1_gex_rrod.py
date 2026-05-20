"""S1: GEX sign regime + rROD→rLH last-30-min momentum.

Hypothesis (from MASTER_REPORT §1, Baltussen et al. JFE 2021):
  - On negative dealer-gamma sessions, the rest-of-day return predicts
    the final 30-min return with t=7.29, OOS R²=2.88%, Sharpe 0.87–1.73.
  - On positive dealer-gamma sessions, the signal is absent (mean-reversion regime).

Feature construction:
  - At 15:30 ET each day, compute rROD = (price_15:30 - price_open) / price_open
  - Determine GEX_sign at 15:30 from UW spot-exposures (gamma_per_one_percent_move_oi)
  - Target: rLH = (price_16:00 - price_15:30) / price_15:30
  - Signal fires only when GEX_sign < 0 (negative dealer gamma)
"""
from __future__ import annotations

from datetime import time as dtime

import numpy as np
import pandas as pd

from ..data.bars import regular_hours_only, to_et


def build_s1_features(
    bars_5m: pd.DataFrame,
    gex_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Build daily S1 feature set.

    Args:
        bars_5m: SPY 5m bars (UTC index)
        gex_daily: DataFrame with columns [date, gex_sign, gex_value]
                   where gex_sign in {-1, +1} taken at ~15:30 ET

    Returns:
        DataFrame indexed by trade-date with columns:
        [open_price, p_15_30, p_16_00, rROD, rLH, gex_sign, signal_fires]
    """
    et = to_et(bars_5m)
    et = regular_hours_only(et)

    open_t = dtime(9, 30)
    snap_t = dtime(15, 30)
    close_t = dtime(15, 55)  # last 5m bar opens 15:55, closes 16:00

    rows = []
    for trade_date, day_df in et.groupby(et.index.date):
        try:
            p_open = day_df[day_df.index.time == open_t]["open"].iloc[0]
            p_snap = day_df[day_df.index.time == snap_t]["open"].iloc[0]
            # Use the last available bar for close (could be 15:55)
            close_bars = day_df[day_df.index.time >= close_t]
            if close_bars.empty:
                continue
            p_close = close_bars["close"].iloc[-1]
        except (IndexError, KeyError):
            continue

        rROD = (p_snap - p_open) / p_open
        rLH = (p_close - p_snap) / p_snap
        rows.append(
            {
                "date": pd.Timestamp(trade_date),
                "open_price": p_open,
                "p_15_30": p_snap,
                "p_16_00": p_close,
                "rROD": rROD,
                "rLH": rLH,
            }
        )
    feat = pd.DataFrame(rows).set_index("date")

    if not gex_daily.empty:
        gex_daily = gex_daily.copy()
        gex_daily["date"] = pd.to_datetime(gex_daily["date"]).dt.normalize()
        gex_daily = gex_daily.set_index("date")
        feat = feat.join(gex_daily[["gex_sign", "gex_value"]], how="left")
    else:
        feat["gex_sign"] = np.nan
        feat["gex_value"] = np.nan

    # S1 entry condition: negative GEX AND rROD non-trivial
    feat["signal_fires"] = (feat["gex_sign"] < 0) & (feat["rROD"].abs() > 0.001)
    return feat


def s1_strategy_returns(feat: pd.DataFrame) -> pd.Series:
    """Strategy: go long if rROD > 0 and neg GEX, short if rROD < 0 and neg GEX.

    Returns daily PnL series (in rLH units).
    """
    direction = np.sign(feat["rROD"]) * feat["signal_fires"].astype(int)
    return direction * feat["rLH"]
