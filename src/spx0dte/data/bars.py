"""SPX/SPY bar loader.

Three paths, in order of preference for the AFML backtest:
  1. load_spx_from_chain() — reconstruct SPX intraday bars from 0DTE
     option chain via put-call parity (uses parquets pulled by
     scripts/pull_thetadata_chain.py — preferred path)
  2. load_parquet_bars() — read pre-built parquets if any are pushed in
  3. load_spy_bars() — yfinance fallback for quick sanity checks (60d cap)
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"
CHAIN_DIR = CACHE_DIR / "chain"


def load_spx_from_chain(
    interval: str = "5min",
    chain_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Reconstruct SPX intraday OHLC bars from 0DTE chain parquets.

    Returns a UTC-indexed DataFrame with [open, high, low, close, k_atm,
    parity_resid]. Note: no 'volume' column — synthetic-from-parity has no
    direct volume analogue (downstream signals should use option-level volume).
    """
    from .chain import load_spx_bars_from_chain_dir

    d = Path(chain_dir) if chain_dir else CHAIN_DIR
    bars = load_spx_bars_from_chain_dir(d, resample_freq=interval)
    # Standardize tz to UTC for consistency with rest of pipeline
    if bars.index.tz is None:
        # ThetaData v3 returns wall-clock ET
        bars.index = bars.index.tz_localize("America/New_York").tz_convert("UTC")
    else:
        bars.index = bars.index.tz_convert("UTC")
    bars.index.name = "timestamp"
    return bars


def load_parquet_bars(
    symbol: str = "SPY",
    interval: str = "5m",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Load ThetaData-derived parquet bars from data/raw/.

    Expects files named {SYMBOL}_{INTERVAL}_*.parquet with at minimum
    columns [timestamp, open, high, low, close, volume].
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    matches = sorted(CACHE_DIR.glob(f"{symbol}_{interval}_*.parquet"))
    if not matches:
        raise FileNotFoundError(
            f"No parquet found for {symbol} {interval} in {CACHE_DIR}. "
            f"Run scripts/mac_pull_thetadata.py on your Mac and push the parquet here."
        )
    # Use the most recent file (latest end-date in filename)
    df = pd.read_parquet(matches[-1])
    if "timestamp" not in df.columns:
        raise ValueError(f"Parquet missing timestamp column: {matches[-1]}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()
    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.index <= pd.Timestamp(end, tz="UTC")]
    return df[[c for c in ("open", "high", "low", "close", "volume") if c in df.columns]]


def load_spy_bars(
    interval: str = "5m",
    days_back: int = 60,
    cache: bool = True,
    ticker: str = "SPY",
) -> pd.DataFrame:
    """Fallback: yfinance loader for quick sanity checks (60d cap for 5m)."""
    import yfinance as yf

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"yf_{ticker}_{interval}_{days_back}d.parquet"
    if cache and cache_path.exists():
        df = pd.read_parquet(cache_path)
        if not df.empty:
            age_s = (datetime.utcnow() - df.index.max().tz_convert(None)).total_seconds()
            if age_s < 3600:
                return df

    end = datetime.utcnow()
    start = end - timedelta(days=days_back)
    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval=interval,
        auto_adjust=False,
        prepost=False,
        progress=False,
    )
    if df.empty:
        if cache and cache_path.exists():
            print(f"[bars] yfinance empty, falling back to cached {cache_path.name}")
            return pd.read_parquet(cache_path)
        raise RuntimeError(f"yfinance returned empty for {ticker} {interval}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.index.name = "timestamp"

    if cache:
        df.to_parquet(cache_path)
    return df


def to_et(df: pd.DataFrame) -> pd.DataFrame:
    """Convert UTC-indexed df to America/New_York."""
    out = df.copy()
    out.index = out.index.tz_convert("America/New_York")
    return out


def regular_hours_only(df_et: pd.DataFrame) -> pd.DataFrame:
    """Filter to 09:30-16:00 ET regular session."""
    mask = (df_et.index.time >= pd.Timestamp("09:30").time()) & (
        df_et.index.time < pd.Timestamp("16:00").time()
    )
    return df_et[mask].copy()
