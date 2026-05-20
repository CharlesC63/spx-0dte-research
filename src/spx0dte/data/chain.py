"""
Load SPXW 0DTE chain parquets (from scripts/pull_thetadata_chain.py)
and reconstruct synthetic SPX intraday bars via put-call parity.

Put-call parity (European, no divs, no early ex):
    C - P = S - K * exp(-r*T)
=>  S = (C - P) + K * exp(-r*T)

For 0DTE, T → 0 and r ≈ 0.05/year, so the discount factor is ~1.0.
Practical version we use:
    S_t  ≈  C_mid(K_atm, t) - P_mid(K_atm, t) + K_atm

The cleanest reconstruction uses the call-put pair whose put-call parity
residual is smallest (most ATM, tightest spreads).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


def load_chain_parquet(path: str | Path) -> pd.DataFrame:
    """One day of 30s NBBO bars for the ATM band."""
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def reconstruct_spx_from_chain(
    chain: pd.DataFrame,
    rate: float = 0.05,
    exp_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Reconstruct SPX intraday bars from a single-day option chain.

    Returns: DataFrame with index=timestamp, columns=['spx', 'k_atm', 'parity_resid']

    Method:
      For each timestamp:
        1. Pivot to wide: rows = strike, cols = right (C/P)
        2. Compute synthetic_spx_k = C_mid(k) - P_mid(k) + k * exp(-r*T)
           for every strike where both C and P are present
        3. Pick the k whose |synthetic_spx_k - k| is smallest (most-ATM, cleanest)
        4. That's our SPX estimate; record k_atm and parity residual
    """
    if chain.empty:
        return pd.DataFrame()

    # Discount factor — small effect at 0DTE but include for correctness
    if exp_date is None:
        exp_date = chain["timestamp"].max().normalize()
    chain = chain.copy()
    chain["mid"] = (chain["bid"] + chain["ask"]) / 2.0
    # T in years from each bar to expiry close (16:00 ET = 20:00 UTC)
    # Our timestamps appear to be wall-clock ET (per ThetaData v3 default)
    expiry_close = exp_date + pd.Timedelta(hours=16)
    chain["T"] = (expiry_close - chain["timestamp"]).dt.total_seconds() / (365.0 * 24 * 3600)
    chain["T"] = chain["T"].clip(lower=0)

    # Pivot to (timestamp, strike) → C_mid, P_mid
    wide = chain.pivot_table(
        index=["timestamp", "strike", "T"],
        columns="right",
        values="mid",
        aggfunc="last",
    ).reset_index()
    if "C" not in wide.columns or "P" not in wide.columns:
        return pd.DataFrame()
    wide = wide.dropna(subset=["C", "P"])
    if wide.empty:
        return pd.DataFrame()

    # synthetic SPX from each strike's call-put pair
    wide["disc"] = np.exp(-rate * wide["T"])
    wide["synth_spx"] = wide["C"] - wide["P"] + wide["strike"] * wide["disc"]
    wide["dist_from_atm"] = (wide["synth_spx"] - wide["strike"]).abs()

    # For each timestamp, pick the strike with smallest |synth_spx - k|
    idx = wide.groupby("timestamp")["dist_from_atm"].idxmin()
    best = wide.loc[idx].set_index("timestamp")

    out = pd.DataFrame({
        "spx": best["synth_spx"],
        "k_atm": best["strike"],
        "parity_resid": best["dist_from_atm"],
    })
    return out.sort_index()


def load_spx_bars_from_chain_dir(
    chain_dir: str | Path,
    resample_freq: str | None = "5min",
    rate: float = 0.05,
) -> pd.DataFrame:
    """
    Load every per-day chain parquet in `chain_dir`, reconstruct SPX,
    concatenate, and (optionally) resample.

    Returns: DataFrame indexed by timestamp with OHLCV-ish columns.
    """
    chain_dir = Path(chain_dir)
    files = sorted(chain_dir.glob("SPXW_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No SPXW_*.parquet in {chain_dir}")

    parts = []
    for f in files:
        ds = f.stem.split("_")[1]  # YYYYMMDD
        exp_date = pd.Timestamp(ds[:4] + "-" + ds[4:6] + "-" + ds[6:])
        ch = load_chain_parquet(f)
        spx = reconstruct_spx_from_chain(ch, rate=rate, exp_date=exp_date)
        if not spx.empty:
            parts.append(spx)

    if not parts:
        raise RuntimeError("No SPX could be reconstructed from any day")

    spx = pd.concat(parts).sort_index()
    spx = spx[~spx.index.duplicated(keep="last")]

    if resample_freq is None:
        return spx

    # Resample synthetic SPX to OHLC bars at desired freq
    bars = pd.DataFrame({
        "open":   spx["spx"].resample(resample_freq).first(),
        "high":   spx["spx"].resample(resample_freq).max(),
        "low":    spx["spx"].resample(resample_freq).min(),
        "close":  spx["spx"].resample(resample_freq).last(),
        "k_atm":  spx["k_atm"].resample(resample_freq).last(),
        "parity_resid": spx["parity_resid"].resample(resample_freq).mean(),
    }).dropna(subset=["close"])
    return bars


def load_chain_dir(chain_dir: str | Path) -> pd.DataFrame:
    """Concat all per-day chain parquets (for chain-level signal work)."""
    chain_dir = Path(chain_dir)
    files = sorted(chain_dir.glob("SPXW_*.parquet"))
    parts = [load_chain_parquet(f) for f in files]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
