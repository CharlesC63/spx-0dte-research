"""
Pull SPXW 0DTE option chain quotes from ThetaTerminal v3 (local on Mac).

Strategy:
  For each trading day in window:
    1. Get expirations list, pick the SPXW expiration == that day (true 0DTE)
    2. Get strikes list for that expiration, filter to ATM ± N strikes
       (ATM determined from prior-day SPX close — we use 6000 as anchor in v1
        since SPX has hovered 5800-6000 in May 2026; refined dynamically)
    3. For each (strike, right) in chain, pull /option/history/quote (no interval)
       → 1-second NBBO ticks
    4. Resample to 30-second bars (mid = (bid+ask)/2)
    5. Write per-day parquet: data/raw/chain/SPXW_YYYYMMDD.parquet
       columns: timestamp, strike, right, bid, ask, mid, bid_size, ask_size

Also pulls EOD per-contract row to data/raw/eod/SPXW_YYYYMMDD.parquet
(useful for sanity / total volume / settlement-time bid/ask)

Run on Mac with ThetaTerminal v3 running on :25503.
Push results back to sandbox via: pc push spx-0dte-research/data/raw

Usage:
    python3 scripts/pull_thetadata_chain.py --days 60 --strike-band 50
    python3 scripts/pull_thetadata_chain.py --start 20260101 --end 20260519 --strike-band 30
"""
from __future__ import annotations
import argparse
import io
import sys
import time
from datetime import datetime, timedelta, date
from pathlib import Path

import httpx
import pandas as pd


BASE = "http://localhost:25503"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_CHAIN = REPO_ROOT / "data" / "raw" / "chain"
OUT_EOD = REPO_ROOT / "data" / "raw" / "eod"
OUT_CHAIN.mkdir(parents=True, exist_ok=True)
OUT_EOD.mkdir(parents=True, exist_ok=True)


# ───────────────────────── HTTP wrapper ─────────────────────────

def _get_csv(path: str, params: dict, retries: int = 3) -> pd.DataFrame:
    """GET endpoint, parse CSV body, retry on transient errors."""
    last_err = None
    for attempt in range(retries):
        try:
            r = httpx.get(BASE + path, params=params, timeout=120)
            if r.status_code == 200:
                return pd.read_csv(io.StringIO(r.text))
            if r.status_code == 472:  # No data
                return pd.DataFrame()
            if r.status_code in (500, 502, 503, 504):
                last_err = f"{r.status_code} {r.text[:120]}"
                time.sleep(0.5 * (attempt + 1))
                continue
            # 4xx other than 472 → permanent
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        except httpx.HTTPError as e:
            last_err = str(e)
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed after {retries} retries: {last_err}")


# ───────────────────────── Endpoint helpers ─────────────────────────

def list_expirations(symbol: str = "SPXW") -> pd.Series:
    df = _get_csv("/v3/option/list/expirations", {"symbol": symbol})
    if df.empty:
        return pd.Series(dtype=str)
    return pd.to_datetime(df["expiration"]).dt.date


def list_strikes(symbol: str, expiration: str) -> pd.Series:
    df = _get_csv("/v3/option/list/strikes",
                  {"symbol": symbol, "expiration": expiration})
    if df.empty:
        return pd.Series(dtype=float)
    return df["strike"].astype(float).sort_values().reset_index(drop=True)


def get_eod(symbol: str, expiration: str, strike: float, right: str) -> pd.DataFrame:
    """One row per contract — final settlement quote + total volume."""
    return _get_csv("/v3/option/history/eod", {
        "symbol": symbol,
        "expiration": expiration,
        "strike": f"{strike:.3f}",
        "right": right,
        "start_date": expiration,
        "end_date": expiration,
    })


def get_quotes(symbol: str, expiration: str, strike: float, right: str,
               date_str: str) -> pd.DataFrame:
    """1-second NBBO quote ticks for the contract on `date_str`."""
    return _get_csv("/v3/option/history/quote", {
        "symbol": symbol,
        "expiration": expiration,
        "strike": f"{strike:.3f}",
        "right": right,
        "start_date": date_str,
        "end_date": date_str,
    })


# ───────────────────────── Resampling ─────────────────────────

def resample_quotes_to_bars(q: pd.DataFrame, freq: str = "30s") -> pd.DataFrame:
    """1s NBBO ticks → bars. Uses last-quote-in-bin (NBBO state at bin close)."""
    if q.empty:
        return q
    q = q.copy()
    q["timestamp"] = pd.to_datetime(q["timestamp"])
    q = q.set_index("timestamp").sort_index()
    # last-tick semantics → use ffill-style aggregation
    bars = q.resample(freq).agg({
        "bid": "last",
        "ask": "last",
        "bid_size": "last",
        "ask_size": "last",
    }).dropna(subset=["bid", "ask"])
    bars["mid"] = (bars["bid"] + bars["ask"]) / 2.0
    bars["spread"] = bars["ask"] - bars["bid"]
    return bars.reset_index()


# ───────────────────────── Per-day pull ─────────────────────────

def discover_atm_via_eod(symbol: str, expiration: str,
                        strikes: pd.Series, probe_n: int = 8) -> float:
    """
    Find the true ATM strike by probing EOD on a sparse subset of strikes.
    For each (K, C, P) we compute synthetic SPX = C_mid - P_mid + K (parity).
    The true SPX is the *median* of those synthetics (robust to one bad probe).

    We probe `probe_n` evenly-spaced strikes across the whole list, then return
    the strike closest to the implied SPX.
    """
    if len(strikes) <= probe_n:
        probes = strikes.tolist()
    else:
        # Evenly-spaced indices
        idx = [int(i) for i in pd.Series(range(len(strikes))).quantile(
            [i / (probe_n - 1) for i in range(probe_n)]).tolist()]
        probes = strikes.iloc[idx].tolist()

    synths = []
    for k in probes:
        try:
            c = get_eod(symbol, expiration, k, "C")
            p = get_eod(symbol, expiration, k, "P")
            if c.empty or p.empty:
                continue
            c_mid = (c["bid"].iloc[0] + c["ask"].iloc[0]) / 2.0
            p_mid = (p["bid"].iloc[0] + p["ask"].iloc[0]) / 2.0
            if c_mid > 0 and p_mid > 0:
                synths.append(c_mid - p_mid + k)
        except Exception:
            pass

    if not synths:
        # Fallback: middle of strike list
        return float(strikes.median())
    spx_est = float(pd.Series(synths).median())
    # Round to nearest strike in available list
    return float(strikes.iloc[(strikes - spx_est).abs().argmin()])


def pull_one_day(exp_date: date, strike_band: float = 50.0,
                 anchor_strike: float | None = None,
                 freq: str = "30s") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pull full ATM ± strike_band band for a 0DTE expiration.
    Returns (chain_bars_df, eod_df).

    anchor_strike: center of the ATM band. If None, discovers true ATM via
    sparse EOD probing + put-call parity.
    """
    exp_str = exp_date.strftime("%Y%m%d")
    print(f"\n[{exp_str}] Loading strikes …")

    strikes = list_strikes("SPXW", exp_str)
    if strikes.empty:
        print(f"[{exp_str}] no strikes — skipping")
        return pd.DataFrame(), pd.DataFrame()

    # Pick ATM center
    if anchor_strike is None:
        anchor_strike = discover_atm_via_eod("SPXW", exp_str, strikes)
        print(f"[{exp_str}] discovered ATM ≈ {anchor_strike:.0f}")

    lo, hi = anchor_strike - strike_band, anchor_strike + strike_band
    keep = strikes[(strikes >= lo) & (strikes <= hi)].tolist()
    print(f"[{exp_str}] anchor={anchor_strike:.0f}  "
          f"band=[{lo:.0f}, {hi:.0f}]  strikes={len(keep)}")

    chain_bars_parts: list[pd.DataFrame] = []
    eod_parts: list[pd.DataFrame] = []

    for i, strike in enumerate(keep):
        for right in ("C", "P"):
            # EOD row (cheap, always pull)
            try:
                eod = get_eod("SPXW", exp_str, strike, right)
                if not eod.empty:
                    eod_parts.append(eod)
            except Exception as e:
                print(f"  EOD fail {strike}{right}: {e}")

            # Intraday quotes
            try:
                q = get_quotes("SPXW", exp_str, strike, right, exp_str)
            except Exception as e:
                print(f"  QUOTE fail {strike}{right}: {e}")
                continue
            if q.empty:
                continue
            bars = resample_quotes_to_bars(q, freq=freq)
            bars["strike"] = strike
            bars["right"] = right
            chain_bars_parts.append(bars)

        # Light pacing — ThetaTerminal handles 8 concurrent, we go serial w/ small pause
        if i % 5 == 4:
            time.sleep(0.1)

    chain_df = (pd.concat(chain_bars_parts, ignore_index=True)
                if chain_bars_parts else pd.DataFrame())
    eod_df = (pd.concat(eod_parts, ignore_index=True)
              if eod_parts else pd.DataFrame())
    print(f"[{exp_str}] chain rows={len(chain_df):,}  eod rows={len(eod_df)}")
    return chain_df, eod_df


# ───────────────────────── Date range ─────────────────────────

def daterange_weekdays(start: date, end: date) -> list[date]:
    out = []
    d = start
    while d <= end:
        if d.weekday() < 5:  # Mon-Fri only
            out.append(d)
        d += timedelta(days=1)
    return out


# ───────────────────────── Main ─────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60,
                    help="Lookback in trading days from today (used if --start/--end omitted)")
    ap.add_argument("--start", type=str, default=None,
                    help="YYYYMMDD inclusive")
    ap.add_argument("--end", type=str, default=None,
                    help="YYYYMMDD inclusive (default = today)")
    ap.add_argument("--strike-band", type=float, default=50.0,
                    help="ATM ± dollars; default 50 → ~21 strikes on SPX")
    ap.add_argument("--freq", type=str, default="30s",
                    help="Bar frequency for resampling (e.g. 30s, 1min, 5min)")
    ap.add_argument("--anchor", type=float, default=None,
                    help="Override ATM anchor (otherwise inferred from strike list)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-pull dates already present in data/raw/chain/")
    args = ap.parse_args()

    # Build target trading days
    if args.start and args.end:
        start = datetime.strptime(args.start, "%Y%m%d").date()
        end = datetime.strptime(args.end, "%Y%m%d").date()
    else:
        end = (datetime.strptime(args.end, "%Y%m%d").date()
               if args.end else date.today())
        # ~1.4x trading-day-to-calendar-day ratio
        start = end - timedelta(days=int(args.days * 1.45))
    targets = daterange_weekdays(start, end)
    print(f"Target window: {start} → {end}  ({len(targets)} weekdays)")

    # Filter to actual SPXW expirations
    exps = set(list_expirations("SPXW").tolist())
    targets = [d for d in targets if d in exps]
    print(f"SPXW expirations within window: {len(targets)}")

    # Skip dates already on disk unless --overwrite
    if not args.overwrite:
        existing = {p.stem.split("_")[1]
                    for p in OUT_CHAIN.glob("SPXW_*.parquet")}
        before = len(targets)
        targets = [d for d in targets if d.strftime("%Y%m%d") not in existing]
        if before != len(targets):
            print(f"Skipping {before - len(targets)} dates already on disk")

    t0 = time.time()
    for i, d in enumerate(targets, 1):
        try:
            chain_df, eod_df = pull_one_day(
                d, strike_band=args.strike_band,
                anchor_strike=args.anchor, freq=args.freq,
            )
        except Exception as e:
            print(f"[{d}] FATAL: {e} — continuing")
            continue

        ds = d.strftime("%Y%m%d")
        if not chain_df.empty:
            chain_df.to_parquet(OUT_CHAIN / f"SPXW_{ds}.parquet",
                                compression="zstd")
        if not eod_df.empty:
            eod_df.to_parquet(OUT_EOD / f"SPXW_{ds}.parquet",
                              compression="zstd")

        elapsed = time.time() - t0
        rate = i / elapsed
        eta = (len(targets) - i) / rate if rate > 0 else 0
        print(f"  → saved.  [{i}/{len(targets)}]  "
              f"elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    print(f"\nDone. Output in: {OUT_CHAIN}  +  {OUT_EOD}")
    print("Push to sandbox:")
    print(f"  pc push {REPO_ROOT}/data/raw")


if __name__ == "__main__":
    sys.exit(main())
