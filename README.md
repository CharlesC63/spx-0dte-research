# spx-0dte-research

AFML-rigorous backtest of 0DTE SPX intraday signals, derived from the consolidated quant research [`MASTER_REPORT.md`](../zerodte_research/MASTER_REPORT.md).

## Goal

Before building a dashboard or thinkScript study, **validate which signals carry real edge** under López de Prado's AFML protocol (PurgedKFold + embargo + triple barrier + Deflated Sharpe Ratio).

## Signals under test (v1)

| ID | Signal | Source | Hypothesis from master report |
|----|--------|--------|-------------------------------|
| S1 | **GEX sign + rROD→rLH last-30-min momentum** | UW spot-exposures + SPY bars | t-stat 7.29, OOS R² 2.88%, Sharpe 0.87–1.73 on negative-GEX days only |
| S2 | **Zarattini ORB** (5-min opening range + relative-volume filter) | SPY 5m bars | Sharpe 2.81, alpha 36% (Zarattini et al. SSRN 4729284) |
| S3 | **UW net premium / market tide** (0DTE-isolated) | UW market-tide + net-prem-ticks | t-stat 3–5 at 5–30m horizons (Lee, Ryu, Yang 2021 analogue) |
| S4 | **Squeeze Ultra L2+L3 concurrent** | SPY 5m bars (BB + KC) | 78.7% win rate per Carter sample — not independently verified |

## Data sources

- **Equity bars (SPY 5m/30m)**: yfinance for sanity check → Massive API for production
- **UW historical**: GEX (spot-exposures), market-tide, net-prem-ticks via REST
- **ORATS**: SPX option chains for ground-truth GEX reconstruction
- **Date range**: May 2022 (0DTE launch) → today

## AFML protocol

- **Bar type**: time bars v1 (5m), dollar bars v2 (per AFML Ch. 2)
- **Labels**: triple barrier (PT/SL/vertical) on forward 5/15/30m windows
- **CV**: PurgedKFold(n_splits=5, embargo_pct=0.01)
- **Significance**: t-stat > 3.0 (Harvey/Liu/Zhu 2016) + Deflated Sharpe Ratio
- **Multiple testing**: ~45 effective trials → DSR Sharpe threshold > 2.0

## Repo structure

```
src/spx0dte/
  data/        # Loaders: uw_client, orats_client, bars
  signals/     # S1-S4 implementations
  backtest/    # IC computation, triple barrier, PurgedKFold, DSR
  viz/         # Plotting helpers
notebooks/     # Jupyter exploration
scripts/       # CLI entry points (run_ic_sanity.py, etc.)
data/raw/      # Raw API pulls (parquet, gitignored)
data/processed/# Feature-engineered (parquet, gitignored)
tests/         # pytest
```

## Quick start

```bash
# 1. Install
pip install -e .

# 2. Set env vars (use AWS Secrets Manager in prod)
export UW_API_KEY=...
export ORATS_TOKEN=...

# 3. Run IC sanity check (this session's deliverable)
python scripts/run_ic_sanity.py --start 2025-01-01 --end 2025-05-19 --signals all
```

## Status

- [x] Repo scaffolded
- [ ] Data loaders (UW, ORATS, bars)
- [ ] IC sanity script (Pearson IC + t-stat per signal)
- [ ] Full AFML pipeline (triple barrier + PurgedKFold + DSR)
- [ ] Survivor signals → dashboard + thinkScript

## Reference

- Master research report: `/home/user/workspace/zerodte_research/MASTER_REPORT.md` (655 lines, 155 citations)
- 6 agent reports in `/home/user/workspace/zerodte_research/`
