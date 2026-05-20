"""IC sanity check — v1 backtest entrypoint.

Pulls recent SPY data + UW spot-exposures + market-tide, computes the 4
candidate signals from MASTER_REPORT, and produces a Pearson/Spearman IC
table per signal at 5/15/30/60 min forward horizons.

This is intentionally light — full AFML protocol (triple barrier, PurgedKFold,
DSR adjustment) goes in run_afml_backtest.py once we know which signals are
worth the effort.

Usage:
    python scripts/run_ic_sanity.py
    python scripts/run_ic_sanity.py --days 30 --ticker SPY

Outputs:
    data/processed/ic_sanity_report.csv
    data/processed/ic_sanity_report.md
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from spx0dte.backtest.ic import compute_ic, compute_ic_table
from spx0dte.data.bars import load_spy_bars, regular_hours_only, to_et
from spx0dte.data.uw_client import UWClient
from spx0dte.signals.s1_gex_rrod import build_s1_features, s1_strategy_returns
from spx0dte.signals.s2_orb import build_s2_features
from spx0dte.signals.s3_net_premium import build_s3_features
from spx0dte.signals.s4_squeeze import build_s4_features

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def run(days: int, ticker: str) -> dict:
    results: list[dict] = []

    # 1. Load SPY/SPX bars
    section(f"1. Loading {ticker} 5m bars ({days}d)")
    # Priority order:
    #   a) SPX-from-chain (ThetaData option chain via put-call parity) — preferred
    #   b) load_parquet_bars (pre-built parquets)
    #   c) yfinance (60d max, 5m only)
    bars = None
    try:
        from spx0dte.data.bars import load_spx_from_chain, CHAIN_DIR
        if any(CHAIN_DIR.glob("SPXW_*.parquet")):
            bars = load_spx_from_chain(interval="5min")
            print(f"   [chain-parity] reconstructed {len(bars)} SPX 5m bars from chain parquets")
    except Exception as e:
        print(f"   [chain-parity] skipped: {e}")
    if bars is None or bars.empty:
        try:
            from spx0dte.data.bars import load_parquet_bars
            bars = load_parquet_bars(symbol=ticker, interval="5m")
            print(f"   [theta-parquet] loaded {len(bars)} bars")
        except FileNotFoundError:
            print("   [theta-parquet] not found, using yfinance fallback")
            bars = load_spy_bars(interval="5m", days_back=days, ticker=ticker)
    print(f"   loaded {len(bars)} bars, {bars.index.min()} → {bars.index.max()}")
    bars_et = regular_hours_only(to_et(bars))
    price_5m = bars_et["close"]

    # 2. UW spot-exposures (live snapshot; for historical, this is what's available today)
    section("2. UW spot-exposures — today's GEX snapshot")
    uw = UWClient()
    try:
        gex = uw.spot_exposures(ticker)
        if not gex.empty:
            gex_col = "gamma_per_one_percent_move_oi"
            print(f"   {len(gex)} ticks; last gamma_per_one_pct_oi = {gex[gex_col].iloc[-1]:,.0f}")
            current_sign = int(np.sign(gex[gex_col].iloc[-1]))
            print(f"   current GEX sign: {'+' if current_sign > 0 else '-'} ({current_sign})")
        else:
            print("   spot-exposures returned empty")
    except Exception as e:
        print(f"   ERROR: {e}")

    # 3. S4 — Squeeze Ultra (price-only, no UW dependency)
    section("3. S4 — Squeeze Ultra L2+L3 (price-only)")
    s4 = build_s4_features(bars_et)
    # Use ideal_squeeze_long as +1, ideal_squeeze_short as -1, else 0
    s4_signal = (
        s4["ideal_squeeze_long"].astype(int) - s4["ideal_squeeze_short"].astype(int)
    )
    n_fires = (s4_signal != 0).sum()
    print(f"   ideal_squeeze fires: {n_fires} bars ({100*n_fires/len(s4):.2f}% of sample)")
    if n_fires >= 10:
        ic_table = compute_ic_table(s4_signal, price_5m, [1, 3, 6, 12], "S4_squeeze_ideal")
        ic_table["horizon_min"] = ic_table["horizon_bars"] * 5
        print(ic_table[["signal_name", "horizon_min", "n", "ic", "rank_ic", "t_stat", "p_value", "ci_low", "ci_high"]].to_string(index=False))
        for _, row in ic_table.iterrows():
            results.append(row.to_dict())
    else:
        print("   too few fires for IC")

    # Squeeze L2 alone (binary)
    s4_l2 = s4["squeeze_L2"].astype(int)
    n_l2 = s4_l2.sum()
    print(f"\n   squeeze_L2 active: {n_l2} bars ({100*n_l2/len(s4):.2f}%)")
    if n_l2 >= 10:
        ic_table = compute_ic_table(s4_l2, price_5m, [1, 3, 6, 12], "S4_squeeze_L2_binary")
        ic_table["horizon_min"] = ic_table["horizon_bars"] * 5
        print(ic_table[["signal_name", "horizon_min", "n", "ic", "rank_ic", "t_stat", "p_value"]].to_string(index=False))
        for _, row in ic_table.iterrows():
            results.append(row.to_dict())

    # 4. S2 — ORB (daily resolution)
    section("4. S2 — Zarattini ORB")
    s2 = build_s2_features(bars)
    n_setups = (s2["first_break_dir"] != 0).sum()
    n_filtered = ((s2["first_break_dir"] != 0) & (s2["rvol"] > 1.0)).sum()
    print(f"   total OR breakouts: {n_setups} | with rvol > 1.0: {n_filtered}")
    print(f"   mean strategy return per trading day: {s2['strategy_return'].mean()*100:+.3f}%")
    if s2["strategy_return"].abs().sum() > 0:
        winners = (s2["strategy_return"] > 0).sum()
        trades = (s2["strategy_return"] != 0).sum()
        print(f"   hit rate: {winners}/{trades} = {100*winners/max(1,trades):.1f}%")
        # Daily Sharpe (annualized)
        daily_ret = s2["strategy_return"]
        if daily_ret.std() > 0:
            sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252)
            print(f"   annualized Sharpe (gross): {sharpe:.2f}")
            results.append({
                "signal_name": "S2_ORB_zarattini",
                "horizon_bars": "session",
                "n": trades,
                "ic": np.nan,
                "rank_ic": np.nan,
                "t_stat": daily_ret.mean() / daily_ret.std() * np.sqrt(trades) if daily_ret.std() > 0 else np.nan,
                "p_value": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "annualized_sharpe": sharpe,
                "hit_rate": winners/max(1, trades),
            })

    # 5. S3 — UW net premium (market tide today only — historical requires loop over dates)
    section("5. S3 — UW market-tide net premium (today only in this run)")
    try:
        mt = uw.market_tide(interval_5m=True)
        if not mt.empty:
            print(f"   loaded {len(mt)} 5m market-tide bars for today")
            s3 = build_s3_features(mt)
            print(f"   net-premium z-score range: [{s3['npd_zscore'].min():.2f}, {s3['npd_zscore'].max():.2f}]")
            # IC against SPY 5m bars — need to align on timestamps
            spy_today = price_5m[price_5m.index.date == s3.index.max().date()]
            if len(spy_today) > 10 and len(s3) > 10:
                # Align to 5-min grid (UTC)
                s3_utc = s3.copy()
                s3_utc.index = s3_utc.index.tz_convert("UTC")
                spy_utc = spy_today.copy()
                spy_utc.index = spy_utc.index.tz_convert("UTC")
                aligned = pd.concat(
                    [s3_utc["npd_zscore"].rename("sig"), spy_utc.rename("price")], axis=1
                ).dropna()
                if len(aligned) >= 15:
                    for h_bars, h_min in [(1, 5), (3, 15), (6, 30)]:
                        r = compute_ic(aligned["sig"], aligned["price"], h_bars, f"S3_net_prem_h{h_min}m")
                        results.append(r.as_dict())
                        print(f"   horizon={h_min}m  IC={r.ic:+.4f}  rank-IC={r.rank_ic:+.4f}  t={r.t_stat:+.2f}  n={r.n}")
        else:
            print("   market-tide empty")
    except Exception as e:
        print(f"   ERROR: {e}")

    # 6. S1 — rROD→rLH on full sample (need GEX history; today we only have today's)
    section("6. S1 — rROD→rLH (GEX history needed for full backtest)")
    s1 = build_s1_features(bars, gex_daily=pd.DataFrame())
    print(f"   {len(s1)} trading days extracted; rROD mean={s1['rROD'].mean()*100:+.3f}%, rLH mean={s1['rLH'].mean()*100:+.3f}%")
    # Pearson IC: does rROD predict rLH? (unconditional, no GEX gate yet)
    aligned = s1[["rROD", "rLH"]].dropna()
    if len(aligned) >= 15:
        r = compute_ic(aligned["rROD"], aligned["rLH"] + 1, 0, "S1_rROD_to_rLH_unconditional")
        # We're using direct correlation of features, not forward returns of a price series.
        # Override to use the rLH directly.
        from scipy import stats
        ic, p = stats.pearsonr(aligned["rROD"], aligned["rLH"])
        rank_ic, _ = stats.spearmanr(aligned["rROD"], aligned["rLH"])
        n = len(aligned)
        t = ic * np.sqrt(n - 2) / np.sqrt(max(1e-12, 1 - ic**2))
        print(f"   unconditional rROD→rLH: IC={ic:+.4f}  rank-IC={rank_ic:+.4f}  t={t:+.2f}  n={n}  p={p:.4f}")
        results.append({
            "signal_name": "S1_rROD_to_rLH_UNCONDITIONAL",
            "horizon_bars": "intraday_15:30→16:00",
            "n": n,
            "ic": ic,
            "rank_ic": rank_ic,
            "t_stat": t,
            "p_value": p,
            "ci_low": np.nan,
            "ci_high": np.nan,
        })
        print("   ⚠️  Baltussen et al. claim t=7.29 ONLY on negative-GEX days.")
        print("       Need GEX history to apply the regime gate. Add UW historical pull next.")

    # 7. Write outputs
    section("7. Writing outputs")
    df_results = pd.DataFrame(results)
    csv_path = OUT_DIR / "ic_sanity_report.csv"
    md_path = OUT_DIR / "ic_sanity_report.md"
    df_results.to_csv(csv_path, index=False)
    with open(md_path, "w") as f:
        f.write(f"# IC Sanity Report — {ticker}\n\n")
        f.write(f"Run date: {datetime.now().isoformat()}\n")
        f.write(f"Sample: {days} days of 5m {ticker} bars from yfinance\n\n")
        f.write("## Results\n\n")
        f.write(df_results.to_markdown(index=False))
        f.write("\n\n## Interpretation thresholds\n\n")
        f.write("- |IC| > 0.05 = weak; > 0.10 = decent; > 0.15 = strong (intraday)\n")
        f.write("- |t-stat| > 2.0 = significant; > 3.0 = Harvey/Liu/Zhu discovery threshold\n")
        f.write("- p < 0.05 = nominally significant; needs DSR adjustment for multiple testing\n")
    print(f"   wrote {csv_path}")
    print(f"   wrote {md_path}")

    return {"results": results, "csv": str(csv_path), "md": str(md_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30, help="days of 5m history (yfinance max 60)")
    ap.add_argument("--ticker", default="SPY")
    args = ap.parse_args()
    run(args.days, args.ticker)
