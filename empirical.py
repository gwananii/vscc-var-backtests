"""Empirical application (Section 6): 18 equity, currency and cryptocurrency series and seven VaR models
(Table 4; Tables S1 to S3 of the online appendix). banks.py and portfolio.py apply the same function, run(),
to bank stocks and to diversified portfolios.

Series: eight international equity indices and Bitcoin and Ether (qrmdata; equities to 2015, crypto to May
2018), the S&P 500 and NASDAQ Composite (arch package, to 2018), and six US dollar exchange rates (Federal
Reserve H.10, 2000-2026), each expressed as the dollar value of one unit of foreign currency.
Models are re-estimated every 20 days on a rolling window of W = 1,000 days (500 for Ether). States are EWMA
quintiles with thresholds from the previous W days, so they are known in advance.

usage: python empirical.py all            (or one or more series names)
writes emp_series/<series>.json (p-values of every test) and emp_series/<series>.npz (daily hits, VaRs,
returns and states, used by panel_econ.py, state_compare.py and emp_extra.py)
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from arch.data import nasdaq, sp500
from arch.univariate import SkewStudent
from scipy import stats

from backtests import p_values
from common import (ALPHAS, DATA, EMP_MODELS, K, ewma, garch_filter, hs_var, log_returns, rolling_states,
                    safe_name, t_quantile)

warnings.filterwarnings("ignore")
STEP = 20                                   # re-estimation frequency (days)
EQUITY_QRM = {"FTSE 100": "FTSE", "DAX": "DAX", "CAC 40": "CAC", "SMI": "SMI", "Euro Stoxx 50": "EURSTOXX",
              "Nikkei 225": "NIKKEI", "Hang Seng": "HSI", "Shanghai Composite": "SSEC"}
FX_COUNTRY = {"EUR/USD": "Euro", "GBP/USD": "United Kingdom", "JPY/USD": "Japan", "ZAR/USD": "South Africa",
              "BRL/USD": "Brazil", "INR/USD": "India"}


def fx_prices(country):
    """Dollar value of one unit of the foreign currency (the H.10 file quotes units per dollar)."""
    d = pd.read_csv(os.path.join(DATA, "fx_daily.csv"))
    d = d[d.Country == country].copy()
    d["Date"] = pd.to_datetime(d.Date)
    s = pd.to_numeric(d.set_index("Date")["Exchange rate"], errors="coerce").dropna()
    s = s[(s.index >= "2000-01-01") & (s > 0)]
    return 1.0 / s


def qrmdata(name):
    """A qrmdata series (saved from the package's .rda file as data/<name>.csv), indexed by date."""
    return pd.read_csv(os.path.join(DATA, f"{name}.csv"), index_col=0, parse_dates=True)


def series_catalog():
    """name -> (asset class, price loader, estimation window W) for the 18 series, in the paper's order."""
    crypto = lambda col: qrmdata("crypto")[col].dropna()
    cat = {nm: ("Equity", lambda f=f: qrmdata(f).iloc[:, 0], 1000) for nm, f in EQUITY_QRM.items()}
    cat["S&P 500"] = ("Equity", lambda: sp500.load()["Adj Close"], 1000)
    cat["NASDAQ Composite"] = ("Equity", lambda: nasdaq.load()["Adj Close"], 1000)
    for nm, c in FX_COUNTRY.items():
        cat[nm] = ("FX", lambda c=c: fx_prices(c), 1000)
    cat["Bitcoin"] = ("Crypto", lambda: crypto("BTC")[lambda s: s.index >= "2011-01-01"], 1000)
    cat["Ether"] = ("Crypto", lambda: crypto("ETH"), 500)
    return cat


def var_forecasts(r, W, sig_ew):
    """One-day VaR of the seven models for every day from W on, re-estimating every STEP days."""
    N = len(r)
    VaR = {a: {m: np.full(N, np.nan) for m in EMP_MODELS} for a in ALPHAS}
    for start in range(W, N, STEP):
        est = r[start - W:start]
        idx = np.arange(start, min(start + STEP, N))
        seg = r[start - W:idx[-1] + 1]
        fit = lambda **kw: arch_model(est, mean="Zero", vol="GARCH", **kw).fit(disp="off").params
        pN, pT, pJ, pS = fit(dist="normal"), fit(dist="t"), fit(o=1, dist="t"), fit(o=1, dist="skewt")
        s0 = np.var(est)
        sN = garch_filter(seg, pN["omega"], pN["alpha[1]"], pN["beta[1]"], s0)
        sT = garch_filter(seg, pT["omega"], pT["alpha[1]"], pT["beta[1]"], s0)[W:]
        sJ = garch_filter(seg, pJ["omega"], pJ["alpha[1]"], pJ["beta[1]"], s0, pJ["gamma[1]"])[W:]
        sS = garch_filter(seg, pS["omega"], pS["alpha[1]"], pS["beta[1]"], s0, pS["gamma[1]"])[W:]
        zres = est / sN[:W]
        for a in ALPHAS:
            V = VaR[a]
            V["HS-250"][idx] = hs_var(r, idx[0], idx[-1] + 1, a)
            V["EWMA-N"][idx] = sig_ew[idx] * stats.norm.ppf(a)
            V["GARCH-N"][idx] = sN[W:] * stats.norm.ppf(a)
            V["GARCH-t"][idx] = sT * t_quantile(a, pT["nu"])
            V["GJR-t"][idx] = sJ * t_quantile(a, pJ["nu"])
            V["GJR-skt"][idx] = sS * SkewStudent().ppf(a, np.array([pS["eta"], pS["lambda"]]))
            V["FHS"][idx] = sN[W:] * np.quantile(zres, a)
    return VaR


def run(name, kind, prices, W, outdir="emp_series"):
    """Backtests every model on one price series and saves the results in outdir."""
    r = log_returns(prices, kind)
    dates, r = r.index, r.values
    sig_ew = ewma(r)
    VaR = var_forecasts(r, W, sig_ew)
    s = rolling_states(sig_ew, W)
    ev = np.arange(W, len(r))                     # evaluation days
    res = dict(kind=kind, W=W, start=str(dates[W].date()), end=str(dates[-1].date()), T=int(len(ev)),
               n=np.bincount(s, minlength=K).tolist(), full={})
    arrays = {"dates": np.array([str(d.date()) for d in dates[ev]]), "r": r[ev], "s": s, "sig": sig_ew[ev]}
    for a in ALPHAS:
        for m in EMP_MODELS:
            v = VaR[a][m][ev]
            I = (r[ev] < v).astype(float)
            arrays[f"{a}|{m}|I"], arrays[f"{a}|{m}|V"] = I, v
            res["full"][f"{a}|{m}"] = dict(hits=int(I.sum()), rate=float(I.mean()), **p_values(I, v, s, K, a))
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f"{safe_name(name)}.json"), "w"))
    np.savez(os.path.join(outdir, f"{safe_name(name)}.npz"), **arrays)
    print("done", name, res["start"], res["end"], res["T"], flush=True)
    return res


if __name__ == "__main__":
    cat = series_catalog()
    for nm in (list(cat) if sys.argv[1] == "all" else sys.argv[1:]):
        kind, loader, W = cat[nm]
        run(nm, kind, loader(), W)
