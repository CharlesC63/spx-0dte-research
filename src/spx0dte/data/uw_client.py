"""Unusual Whales REST client (sandbox-safe).

Reads UW_API_KEY from env, follows the official endpoint whitelist
from the unusual-whales-api skill. NEVER hardcode tokens.

Endpoints used in this project:
  - /api/stock/{ticker}/spot-exposures        (GEX history, S1)
  - /api/market/market-tide                   (net premium, S3)
  - /api/stock/{ticker}/net-prem-ticks        (intraday net prem, S3)
  - /api/stock/{ticker}/greek-exposure/strike (charm/vanna by strike, S1 power-hour)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

import httpx
import pandas as pd

BASE_URL = "https://api.unusualwhales.com"


def _headers() -> dict[str, str]:
    """Build UW request headers.

    Sandbox path: when api_credentials=['custom-cred:api.unusualwhales.com'] is
    active, the HTTPS proxy injects the Authorization header automatically.
    We send a placeholder so the proxy can replace it.

    Mac path: reads UW_API_KEY from env (AWS Secrets Manager → env in your
    setup).
    """
    token = os.environ.get("UW_API_KEY", "placeholder-overridden-by-proxy")
    return {
        "Authorization": f"Bearer {token}",
        "UW-CLIENT-API-ID": "100001",
        "Accept": "application/json",
    }


@dataclass
class UWClient:
    timeout: float = 30.0
    max_retries: int = 3
    backoff_base: float = 1.5

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        url = f"{BASE_URL}{path}"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                # When using custom-credentials, headers are injected by the proxy.
                # The Authorization header read above works locally; in the sandbox
                # the proxy adds it. Both paths are safe.
                r = httpx.get(url, headers=_headers(), params=params, timeout=self.timeout)
                if r.status_code == 429:
                    sleep_s = self.backoff_base**attempt * 5
                    print(f"[uw] rate-limit, sleeping {sleep_s:.1f}s")
                    time.sleep(sleep_s)
                    continue
                r.raise_for_status()
                return r.json()
            except httpx.HTTPError as e:
                last_err = e
                time.sleep(self.backoff_base**attempt)
        raise RuntimeError(f"UW GET {path} failed after {self.max_retries} attempts: {last_err}")

    # --- S1: GEX (spot exposures) -------------------------------------------
    def spot_exposures(self, ticker: str = "SPY") -> pd.DataFrame:
        """Live spot gamma/charm/vanna per-1pct-move. Intraday series for today."""
        raw = self._get(f"/api/stock/{ticker}/spot-exposures")
        rows = raw.get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        for col in df.columns:
            if col.endswith("_oi") or col.endswith("_dir") or col.endswith("_vol") or col == "price":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_values("time").reset_index(drop=True)

    # --- S3: market-tide & net-prem-ticks -----------------------------------
    def market_tide(self, interval_5m: bool = True, date_iso: Optional[str] = None) -> pd.DataFrame:
        params: dict[str, Any] = {"interval_5m": str(interval_5m).lower()}
        if date_iso:
            params["date"] = date_iso
        raw = self._get("/api/market/market-tide", params=params)
        rows = raw.get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for col in ("net_call_premium", "net_put_premium", "net_volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in df.columns else df

    def net_prem_ticks(self, ticker: str = "SPY", date_iso: Optional[str] = None) -> pd.DataFrame:
        params = {"date": date_iso} if date_iso else None
        raw = self._get(f"/api/stock/{ticker}/net-prem-ticks", params=params)
        rows = raw.get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        ts_col = "timestamp" if "timestamp" in df.columns else "time"
        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
            df = df.sort_values(ts_col).reset_index(drop=True)
        for c in df.columns:
            if c != ts_col and df[c].dtype == object:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    # --- Greek exposure by strike (charm/vanna power-hour) ------------------
    def greek_exposure_strike(self, ticker: str = "SPY", date_iso: Optional[str] = None) -> pd.DataFrame:
        params = {"date": date_iso} if date_iso else None
        raw = self._get(f"/api/stock/{ticker}/greek-exposure/strike", params=params)
        rows = raw.get("data", [])
        return pd.DataFrame(rows) if rows else pd.DataFrame()


if __name__ == "__main__":
    # Smoke test (sandbox-safe: requires custom-credentials saved for UW)
    c = UWClient()
    se = c.spot_exposures("SPY")
    print(f"spot-exposures: {len(se)} rows, columns: {list(se.columns)[:6]}")
    if not se.empty:
        print(se.tail(3))
