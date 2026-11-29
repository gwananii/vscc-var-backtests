"""Banks' disclosed VaR exceptions against the volatility state (Section 6.6; Tables S9 and S10): do banks'
own backtesting exceptions concentrate in volatile years?

Data: data/bank_disclosed_exceptions.csv, the yearly count of days on which each bank's trading loss exceeded
its own one-day VaR, as disclosed in its 10-K (JPMorgan, Bank of America, Citigroup, Goldman Sachs and
Morgan Stanley, 2006-2025; 95 bank-years). JPMorgan's series is split at its change from 99% to 95% VaR.

State: the share of trading days in each calendar year that fall in the top EWMA(0.94) volatility quintile
of the Financial Select Sector SPDR fund (XLF), with thresholds from the previous 1,000 days, as in the paper.
Robustness: the same share computed from the VIX (top quintile of the previous 1,000 closes).

Because banks' VaR levels and P&L definitions differ, and most banks' VaRs are conservative on average, every
test compares each series with its own average exception rate, so it tests only whether exceptions move
with the state (the state-independence part of VSCC), not the unconditional rate.
  (1) Poisson regression of the count on the state share with a fixed effect per series and the trading
      days as exposure; the rate ratio exp(b * 0.5) compares a year with half its days in the top state
      with a year with none.
  (2) A VSCC-type trend score S = sum (x - p_s n)(z - zbar), with p_s each series' own average rate.
  Inference for both: permutation of the state across years, applied to all banks at once (so the
  dependence across banks within a year is kept), 20,000 draws; and quasi-Poisson standard errors for (1).
writes res_bank_disclosed.json
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from common import DATA, ewma, load_bank_prices

rng = np.random.default_rng(81)
NPERM = 20000

d = pd.read_csv(os.path.join(DATA, "bank_disclosed_exceptions.csv"), comment="#")
d["series"] = d.bank + np.where((d.bank == "JPM") & (d.year <= 2009), " (99%)", "")
d["days"] = d["days"].fillna(252).astype(float)


def top_share(dates, x, W=1000, k=5):
    """Share of the trading days of each calendar year on which x is in its top quintile over the previous W days."""
    top = np.full(len(x), np.nan)
    for t in range(W, len(x)):
        top[t] = x[t] > np.quantile(x[t - W:t], 1 - 1 / k)
    s = pd.Series(top, index=dates).dropna()
    return s.groupby(s.index.year).mean()


px = load_bank_prices()["XLF"].dropna()
r = 100 * np.log(px).diff().dropna()
Z = {"XLF EWMA": top_share(r.index, ewma(r.values))}
vix = pd.read_csv(os.path.join(DATA, "vix_daily.csv"))
vix.columns = [c.upper() for c in vix.columns]
vix["DATE"] = pd.to_datetime(vix["DATE"])
vix = vix.set_index("DATE")["CLOSE"].astype(float).dropna()
Z["VIX"] = top_share(vix.index, vix.values)


def fit(df, z):
    """Poisson regression of the counts on z with a fixed effect per series and trading days as exposure;
    returns the coefficient on z, its quasi-Poisson standard error and the dispersion."""
    X = pd.get_dummies(df.series, dtype=float)
    X["z"] = z
    m = sm.GLM(df.exceptions.values, X, family=sm.families.Poisson(), exposure=df.days.values).fit()
    phi = max(1.0, (m.resid_pearson ** 2).sum() / m.df_resid)
    return m.params["z"], m.bse["z"] * np.sqrt(phi), phi


def score(df, z):
    """Trend score sum (x - p n)(z - zbar), with p each series' own average exception rate."""
    p = df.groupby("series").exceptions.transform("sum") / df.groupby("series").days.transform("sum")
    return float(((df.exceptions - p * df.days) * (z - z.mean())).sum())


out = {"n_bank_years": int(len(d)), "series": sorted(d.series.unique())}
for zn, zs in Z.items():
    samples = {"2006-2025": d, "2010-2025": d[d.year >= 2010], "excluding 2007-2008": d[~d.year.isin([2007, 2008])]}
    for sample, df in samples.items():
        df = df[df.year.isin(zs.index)].reset_index(drop=True)
        years = np.array(sorted(df.year.unique()))
        zy = zs.reindex(years).values
        z = pd.Series(zy[np.searchsorted(years, df.year)], index=df.index)
        b, se, phi = fit(df, z)
        S = score(df, z)
        sp = np.empty(NPERM)
        for i in range(NPERM):
            zp = rng.permutation(zy)
            zz = pd.Series(zp[np.searchsorted(years, df.year)], index=df.index)
            sp[i] = score(df, zz)
        # high-stress years: those whose share is in the top quarter of the sample years
        q75 = np.quantile(zy, 0.75)
        hi = z >= q75
        own = df.groupby("series").exceptions.transform("sum") / df.groupby("series").days.transform("sum")
        out[f"{zn}|{sample}"] = dict(
            beta=float(b), se_quasi=float(se), dispersion=float(phi), p_quasi=float(1 - stats.norm.cdf(b / se)),
            rate_ratio_half=float(np.exp(b * 0.5)), score=S, p_perm=float((sp >= S).mean()),
            hi_years=[int(y) for y in years[zy >= q75]],
            obs_over_own_hi=float(df.exceptions[hi].sum() / (own[hi] * df.days[hi]).sum()),
            obs_over_own_lo=float(df.exceptions[~hi].sum() / (own[~hi] * df.days[~hi]).sum()),
            share_exc_hi=float(df.exceptions[hi].sum() / df.exceptions.sum()),
            share_days_hi=float(df.days[hi].sum() / df.days.sum()))
        print(zn, sample, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[f"{zn}|{sample}"].items()}, flush=True)
out["state_share_by_year"] = {zn: {int(k): float(v) for k, v in zs.items() if 2006 <= k <= 2025} for zn, zs in Z.items()}
out["exceptions_by_year"] = {int(y): int(v) for y, v in d.groupby("year").exceptions.sum().items()}
out["by_series_year"] = d.pivot_table(index="year", columns="series", values="exceptions").fillna(-1).astype(int).to_dict()
json.dump(out, open("res_bank_disclosed.json", "w"), indent=1)
print("written res_bank_disclosed.json")
