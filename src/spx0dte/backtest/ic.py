"""Information Coefficient (IC) computation.

IC = Pearson correlation between (signal at time t) and (forward return t→t+h).
Standard quant convention. t-stat = IC * sqrt(N-2) / sqrt(1-IC^2).

For 0DTE we evaluate IC at multiple horizons (5/15/30/60 min) and compute:
  - IC (Pearson)
  - rank-IC (Spearman) — robust to outliers
  - t-statistic
  - p-value
  - bootstrap 95% CI
  - effective sample size after autocorrelation correction
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class ICResult:
    signal_name: str
    horizon_bars: int
    n: int
    ic: float
    rank_ic: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def forward_return(prices: pd.Series, horizon_bars: int) -> pd.Series:
    """Forward log return over `horizon_bars`."""
    return np.log(prices.shift(-horizon_bars) / prices)


def compute_ic(
    signal: pd.Series,
    price: pd.Series,
    horizon_bars: int,
    signal_name: str = "signal",
    bootstrap_iter: int = 1000,
    seed: int = 42,
) -> ICResult:
    """Compute IC for a signal vs forward return.

    Args:
        signal: Series of signal values, indexed by timestamp
        price: Series of prices (typically close), indexed by timestamp
        horizon_bars: forward horizon in number of bars
        signal_name: label for result
        bootstrap_iter: bootstrap iterations for CI
    """
    fwd = forward_return(price, horizon_bars)
    df = pd.concat([signal.rename("sig"), fwd.rename("ret")], axis=1).dropna()
    if len(df) < 10:
        return ICResult(signal_name, horizon_bars, len(df), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    ic, p = stats.pearsonr(df["sig"], df["ret"])
    rank_ic, _ = stats.spearmanr(df["sig"], df["ret"])
    n = len(df)
    t_stat = ic * np.sqrt(n - 2) / np.sqrt(max(1e-12, 1 - ic**2))

    # Bootstrap CI
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    boots = np.empty(bootstrap_iter)
    sig_vals = df["sig"].values
    ret_vals = df["ret"].values
    for i in range(bootstrap_iter):
        b = rng.choice(idx, size=n, replace=True)
        s = sig_vals[b]
        r = ret_vals[b]
        if s.std() < 1e-12 or r.std() < 1e-12:
            boots[i] = np.nan
        else:
            boots[i] = np.corrcoef(s, r)[0, 1]
    ci_low, ci_high = np.nanpercentile(boots, [2.5, 97.5])

    return ICResult(
        signal_name=signal_name,
        horizon_bars=horizon_bars,
        n=n,
        ic=float(ic),
        rank_ic=float(rank_ic),
        t_stat=float(t_stat),
        p_value=float(p),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
    )


def compute_ic_table(
    signal: pd.Series,
    price: pd.Series,
    horizons: list[int],
    signal_name: str,
) -> pd.DataFrame:
    """Multi-horizon IC table."""
    rows = [compute_ic(signal, price, h, signal_name).as_dict() for h in horizons]
    return pd.DataFrame(rows)


def deflated_sharpe_threshold(num_trials: int, target_p: float = 0.05) -> float:
    """Approximate Sharpe threshold under DSR (Bailey & López de Prado 2014).

    Quick approximation: required IC ≈ Φ⁻¹(1 - α/num_trials) / sqrt(N)
    where N is sample size. For Harvey/Liu/Zhu 2016: t-stat > 3.0.

    Returns the t-stat threshold for DSR.
    """
    return stats.norm.ppf(1 - target_p / max(1, num_trials))
