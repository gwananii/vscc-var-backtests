"""Choice of state variable (Section 6.5; Online Appendix S7, Table S23).

Re-uses the hits saved by empirical.py and recomputes the states from five predetermined measures:
  EWMA      RiskMetrics EWMA forecast, lambda = 0.94 (the baseline)
  GARCH     the volatility forecast of the GARCH-N model (re-estimated every 20 days)
  RV-5      realized volatility over the previous 5 days
  RV-22     realized volatility over the previous 22 days
  VIX       the previous day's close of the CBOE VIX, a common stress indicator
plus, for the S&P 500 and NASDAQ only, Range-22, the Parkinson range-based volatility over the previous 22 days.
Thresholds are quintiles of the same measure over the previous W observations available up to t - 1 (at
least 250). All measures are compared on a common sample per series: the days on which every measure is
defined, which drops the first 250 evaluation days and days without a VIX value.
Data: data/vix_daily.csv (from github.com/datasets/finance-vix).

writes res_state_compare.json
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from arch.data import nasdaq, sp500
from scipy import stats

from backtests import christoffersen_ind, kupiec, vs_tests
from common import DATA, GARCH_FAMILY, K, assign, ewma, log_returns, safe_name, thresholds
from empirical import series_catalog

warnings.filterwarnings("ignore")
MIN_HIST = 250
TOP = K - 1
MEASURES = ["EWMA", "GARCH", "RV-5", "RV-22", "VIX"]
US = ("S&P 500", "NASDAQ Composite")
cat = series_catalog()
order = list(cat)

vix = pd.read_csv(os.path.join(DATA, "vix_daily.csv"), parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
vix.index = vix.index.strftime("%Y-%m-%d")


def past_rv(x, L):
    """Square root of the mean of x over the previous L days (x[t - L:t]), nan for the first L days."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    for t in range(L, len(x)):
        out[t] = (c[t] - c[t - L]) / L
    return np.sqrt(out)


def states(v, W):
    """State of each day from quintiles of the measure over its previous W defined values; -1 if undefined."""
    s = np.full(len(v), -1)
    for t in range(len(v)):
        past = v[max(0, t - W):t]
        past = past[np.isfinite(past)]
        if len(past) >= MIN_HIST and np.isfinite(v[t]):
            s[t] = assign(v[t], thresholds(past))
    return s


per_series, pooled = {}, {}
for nm in order:
    kind, loader, W = cat[nm]
    r = log_returns(loader(), kind)
    dates, rv = np.array([str(d.date()) for d in r.index]), r.values
    A = np.load(os.path.join("emp_series", f"{safe_name(nm)}.npz"))
    ev = A["dates"]
    pos = np.searchsorted(dates, ev)
    full = {"EWMA": ewma(rv), "RV-5": past_rv(rv ** 2, 5), "RV-22": past_rv(rv ** 2, 22),
            # the VIX close of the last US trading day before date t
            "VIX": vix.reindex(sorted(set(vix.index) | set(dates))).ffill().shift(1).reindex(dates).values}
    if nm in US:
        d = (sp500 if nm == "S&P 500" else nasdaq).load()
        park = (np.log(d["High"] / d["Low"]) ** 2 / (4 * np.log(2))) * 1e4
        full["Range-22"] = past_rv(np.nan_to_num(park.reindex(r.index).values), 22)
    S = {k: states(v, W)[pos] for k, v in full.items()}
    # the GARCH forecast exists only on evaluation days: thresholds from its own past evaluation values
    S["GARCH"] = states(A["0.01|GARCH-N|V"] / stats.norm.ppf(0.01), W)
    keep = np.all([S[k] >= 0 for k in S], axis=0)
    res = {"days": int(keep.sum()), "agree_top_with_EWMA": {}, "tests": {}}
    for k in S:
        res["agree_top_with_EWMA"][k] = float(np.mean(S[k][keep & (S["EWMA"] == TOP)] == TOP))
        for a in ("0.01", "0.05"):
            for m in GARCH_FAMILY:
                I, s = A[f"{a}|{m}|I"][keep], S[k][keep]
                vs = vs_tests(I, s, K, float(a))
                luc, ind = kupiec(I, float(a)), christoffersen_ind(I)
                key = f"{k}|{a}|{m}"
                res["tests"][key] = dict(
                    p_kup=float(stats.chi2.sf(luc, 1)), p_cc=float(stats.chi2.sf(luc + ind, 2)),
                    p_stress=float(vs["p_stress"]), p_trend=float(np.nan_to_num(stats.norm.sf(vs["trend"]), nan=1.0)),
                    x5=int(vs["x"][TOP]), n5=int(vs["n"][TOP]))
                g = pooled.setdefault(key, {"x5": 0, "n5": 0, "by_date": {}})
                g["x5"] += int(vs["x"][TOP]); g["n5"] += int(vs["n"][TOP])
                for d_, v_ in zip(ev[keep], (I - float(a)) * (s == TOP)):
                    g["by_date"][d_] = g["by_date"].get(d_, 0.0) + v_
    per_series[nm] = res
    print("done", nm, res["days"], flush=True)

summary = {}
for key, g in pooled.items():
    k, a, m = key.split("|")
    if k not in MEASURES:
        continue
    gd = np.array(list(g["by_date"].values()))
    z = gd.sum() / np.sqrt(((gd - gd.mean()) ** 2).sum())                # clustered by date
    T = {n: per_series[n]["tests"][key] for n in order}
    summary[key] = dict(top_ratio=g["x5"] / g["n5"] / float(a), z_cluster=float(z), p_cluster=float(stats.norm.sf(z)),
                        stress_rejections=int(sum(T[n]["p_stress"] < 0.05 for n in order)),
                        hidden=int(sum(T[n]["p_kup"] > 0.05 and T[n]["p_cc"] > 0.05
                                       and min(T[n]["p_stress"], T[n]["p_trend"]) < 0.05 for n in order)))
agree = {k: float(np.mean([per_series[n]["agree_top_with_EWMA"][k] for n in order])) for k in MEASURES}
us = {f"{k}|{a}|{m}": [per_series[n]["tests"][f"{k}|{a}|{m}"]["p_stress"] for n in US]
      for a in ("0.01", "0.05") for m in GARCH_FAMILY for k in MEASURES + ["Range-22"]}
json.dump(dict(per_series=per_series, summary=summary, agree=agree, us_stress_p=us),
          open("res_state_compare.json", "w"), indent=1)

print("\nShare of EWMA top-state days that are also top-state days under each measure:",
      {k: round(v, 2) for k, v in agree.items()})
for a in ("0.01", "0.05"):
    print(f"\n{float(a):.0%} VaR: top ratio / cluster z / stress rejections / pass Kupiec and CC but fail stress or trend")
    for k in MEASURES:
        print(f"  {k:6s}", "  ".join(f"{m}: {summary[f'{k}|{a}|{m}']['top_ratio']:.2f} "
                                     f"{summary[f'{k}|{a}|{m}']['z_cluster']:.1f} "
                                     f"{summary[f'{k}|{a}|{m}']['stress_rejections']}/{summary[f'{k}|{a}|{m}']['hidden']}"
                                     for m in GARCH_FAMILY))
