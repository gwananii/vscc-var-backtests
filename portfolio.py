"""Diversified portfolios (Section 6.6; Table S6).

Two equally weighted portfolios of the series of the empirical application, backtested with the same seven
VaR models and tests as empirical.py:
  Equity portfolio   the ten equity indices, on days when all ten trade (1999-2015)
  FX portfolio       the six US dollar exchange rates (2000-2026)
The daily portfolio return is the average of the constituents' log returns (daily rebalancing).

writes emp_portfolios/<portfolio>.json|npz and res_portfolio.json
"""
import json

import numpy as np
import pandas as pd

from common import safe_name
from empirical import EQUITY_QRM, FX_COUNTRY, run, series_catalog

cat = series_catalog()
PORTFOLIOS = {"Equity portfolio": (list(EQUITY_QRM) + ["S&P 500", "NASDAQ Composite"], "Equity"),
              "FX portfolio": (list(FX_COUNTRY), "FX")}


def portfolio_index(names):
    """A price index whose log returns are the equally weighted average of the constituents' log returns."""
    rets = []
    for n in names:
        px = cat[n][1]().sort_index()
        px = px[~px.index.duplicated()]
        rets.append(np.log(px).diff().rename(n))
    return np.exp(pd.concat(rets, axis=1, join="inner").dropna().mean(axis=1).cumsum())


out = {}
for name, (names, kind) in PORTFOLIOS.items():
    px = portfolio_index(names)
    print(name, px.index[0].date(), px.index[-1].date(), len(px), flush=True)
    run(name, kind, px, 1000, outdir="emp_portfolios")
    out[name] = json.load(open(f"emp_portfolios/{safe_name(name)}.json"))

json.dump(out, open("res_portfolio.json", "w"), indent=1)
for name, res in out.items():
    print("\n" + name, res["start"], res["end"], res["T"])
    for a in ("0.01", "0.05"):
        for m in ["HS-250", "EWMA-N", "GARCH-t", "GJR-t", "GJR-skt", "FHS"]:
            r = res["full"][f"{a}|{m}"]
            print(f"  {a} {m:8s} rate/alpha {r['rate'] / float(a):.2f}  Q5/alpha {r['x'][4] / r['n'][4] / float(a):.2f}  "
                  f"p: Kupiec {r['p_kupiec']:.3f} CC {r['p_cc']:.3f} DQ {r['p_dq']:.3f} "
                  f"stress {r['p_stress']:.3f} trend {r['p_trend']:.3f}")
