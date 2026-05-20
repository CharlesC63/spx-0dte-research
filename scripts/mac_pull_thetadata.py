"""Mac-side ThetaData v3 pull — run this on your MacBook where ThetaData
Terminal v3 is listening on localhost:25503.

Dumps:
  - SPY 5m OHLCV bars, May 2022 → today
  - SPY 30m OHLCV bars, May 2022 → today
  - SPX (^SPX as index) 5m + 30m
  - SPY 1d (sanity)

Writes parquet to ./data/raw/, ready to `pc push` to the sandbox.

Usage:
    cd ~/path/to/spx-0dte-research
    python scripts/mac_pull_thetadata.py
    # then push to sandbox:
    pc push data/raw/*.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import httpx
import pandas as pd

BASE = "http://localhost:25503"
TIMEOUT = 30.0
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ThetaData v3 schema (from your LOCK-27 notes):
#   GET /v3/{asset}/{action}/{type}
#   params: symbol, expiration (YYYYMMDD), start_date (YYYYMMDD), end_date,
#           ivl (interval in ms: 60000=1m, 300000=5m, 1800000=30m, 0=daily)
#   right: 'call' | 'put' (lowercase); strike in dollars; default response CSV.


def _get_csv(path: str, params: dict) -> pd.DataFrame:
    url = f"{BASE}{path}"
    for attempt in range(3):
        try:
            r = httpx.get(url, params=params, timeout=TIMEOUT)
            r.raise_for_status()
            if not r.text.strip():
                return pd.DataFrame()
            df = pd.read_csv(StringIO(r.text))
            return df
        except (httpx.HTTPError, pd.errors.EmptyDataError) as e:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def pull_stock_bars(
    symbol: str,
    interval_ms: int,
    start: date,
    end: date,
    chunk_days: int = 60,
) -> pd.DataFrame:
    """Pull stock OHLCV bars in chunks (ThetaData prefers <=60d windows for intraday)."""
    print(f"  pulling {symbol} ivl={interval_ms}ms {start}→{end}")
    all_chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days), end)
        params = {
            "symbol": symbol,
            "start_date": cur.strftime("%Y%m%d"),
            "end_date": chunk_end.strftime("%Y%m%d"),
            "ivl": str(interval_ms),
            "rth": "true",  # regular trading hours only
        }
        try:
            df = _get_csv("/v3/stock/history/ohlc", params)
            if not df.empty:
                all_chunks.append(df)
                print(f"    {cur}→{chunk_end}: {len(df)} bars")
            else:
                print(f"    {cur}→{chunk_end}: empty")
        except Exception as e:
            print(f"    {cur}→{chunk_end}: ERROR {e}", file=sys.stderr)
        cur = chunk_end + timedelta(days=1)
        time.sleep(0.2)  # be polite to terminal
    if not all_chunks:
        return pd.DataFrame()
    df = pd.concat(all_chunks, ignore_index=True)
    df = df.drop_duplicates().sort_values(df.columns[0]).reset_index(drop=True)
    return df


def normalize_bars(df: pd.DataFrame, symbol: str, interval_label: str) -> pd.DataFrame:
    """Best-effort schema normalization. ThetaData v3 columns vary by version."""
    df = df.copy()
    # Common column names across ThetaData versions
    rename_map = {}
    for c in df.columns:
        lc = c.lower().strip()
        if lc in ("ms_of_day", "ms_of_day2", "time", "timestamp"):
            rename_map[c] = "ms_of_day"
        elif lc == "date":
            rename_map[c] = "date"
        elif lc in ("open", "o"):
            rename_map[c] = "open"
        elif lc in ("high", "h"):
            rename_map[c] = "high"
        elif lc in ("low", "l"):
            rename_map[c] = "low"
        elif lc in ("close", "c"):
            rename_map[c] = "close"
        elif lc in ("volume", "v"):
            rename_map[c] = "volume"
        elif lc in ("count", "n"):
            rename_map[c] = "count"
    df = df.rename(columns=rename_map)

    # Build timestamp
    if "date" in df.columns and "ms_of_day" in df.columns:
        date_str = df["date"].astype(str).str.zfill(8)
        # ms_of_day is milliseconds from midnight ET
        ts = pd.to_datetime(date_str, format="%Y%m%d") + pd.to_timedelta(df["ms_of_day"], unit="ms")
        # ThetaData times are in ET; localize then convert to UTC
        df["timestamp"] = ts.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    elif "timestamp" not in df.columns and "date" in df.columns:
        df["timestamp"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.tz_localize("UTC")

    df["symbol"] = symbol
    df["interval"] = interval_label
    keep = [c for c in ("timestamp", "symbol", "interval", "open", "high", "low", "close", "volume", "count") if c in df.columns]
    return df[keep].dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-05-02", help="ISO date; 0DTE-SPX era launched 2022-05-11 daily")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--symbols", nargs="+", default=["SPY"], help="SPX requires options-only; use SPY proxy for bars")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    intervals = {
        "5m": 300_000,
        "30m": 1_800_000,
        "1d": 0,
    }

    # Connectivity check
    try:
        r = httpx.get(f"{BASE}/v3/system/status", timeout=5.0)
        print(f"ThetaData status: HTTP {r.status_code} — {r.text[:200]}")
    except Exception as e:
        print(f"ERROR: cannot reach ThetaData terminal at {BASE} — {e}", file=sys.stderr)
        print("Make sure ThetaData Terminal v3 is running.", file=sys.stderr)
        sys.exit(1)

    for sym in args.symbols:
        for label, ivl in intervals.items():
            print(f"\n>>> {sym} {label}")
            raw = pull_stock_bars(sym, ivl, start, end)
            if raw.empty:
                print(f"    NO DATA for {sym} {label}")
                continue
            df = normalize_bars(raw, sym, label)
            out = OUT_DIR / f"{sym}_{label}_{start.year}_to_{end.year}.parquet"
            df.to_parquet(out, index=False)
            print(f"    wrote {out}  ({len(df)} bars, range {df['timestamp'].min()} → {df['timestamp'].max()})")

    print("\nDone. Push to sandbox with:")
    print("    pc push data/raw/*.parquet  # or zip + share_file")


if __name__ == "__main__":
    main()
