"""Bank stocks and bank-sector funds (Section 6.6; Table 6 and Tables S7 and S8).

Runs the seven VaR models and all tests of empirical.py on six large US banks (JPM, BAC, C, GS, MS, WFC) and
three bank-sector funds (KBWB, KBE, XLF), then computes (a) pooled stress and trend tests for each group with
date-clustered and moving-block-bootstrap inference and (b) exception counts at 1% VaR in four crisis windows
against the number expected.
Data: data/bank_prices.csv (Yahoo Finance daily adjusted closes, 2000-2026, downloaded with yfinance).

writes emp_banks/<ticker>.json|npz and res_banks.json
"""
import json
import os

import numpy as np

from common import (ALPHAS, BANK_FUNDS, BANKS, EMP_MODELS, GARCH_FAMILY, K, block_indices, date_index, date_sums,
                    load_bank_prices, pooled_z)
from empirical import run

TICKERS = BANKS + BANK_FUNDS
GROUPS = {"banks": BANKS, "etfs": BANK_FUNDS}
CRISES = {"Global financial crisis": ("2007-07-01", "2009-06-30"),
          "European debt crisis": ("2010-04-01", "2012-12-31"),
          "COVID-19": ("2020-02-01", "2020-12-31"),
          "SVB and regional banks": ("2023-03-01", "2023-06-30")}
TOP = K - 1

close = load_bank_prices()
for t in TICKERS:
    if not os.path.exists(f"emp_banks/{t}.npz"):
        s = close[t].dropna()
        run(t, "Bank", s[s > 0], 1000, outdir="emp_banks")

S = {t: dict(np.load(f"emp_banks/{t}.npz")) for t in TICKERS}
R = {t: json.load(open(f"emp_banks/{t}.json")) for t in TICKERS}
out = {"per_asset": {}, "pooled": {}, "crisis": {},
       "samples": {t: [R[t]["start"], R[t]["end"], R[t]["T"]] for t in TICKERS}}
for t in TICKERS:
    for key, r in R[t]["full"].items():
        a = float(key.split("|")[0])
        out["per_asset"][f"{t}|{key}"] = dict(rate=r["rate"] / a, q5=r["x"][TOP] / r["n"][TOP] / a,
                                              **{p: r[p] for p in ("p_kupiec", "p_cc", "p_dq", "p_stress",
                                                                   "p_trend", "p_vs")})

# ---------------- (a) pooled tests over each group, inference by calendar date
rng = np.random.default_rng(61)
alld, didx = date_index([S[t]["dates"] for t in TICKERS])
D = len(alld)
dates = {t: S[t]["dates"] for t in TICKERS}
for group, members in GROUPS.items():
    for a in ALPHAS:
        for m in EMP_MODELS:
            e_top, e_trend = {}, {}
            x5 = n5 = 0
            v_trend = 0.0
            for t in members:
                I, s = S[t][f"{a}|{m}|I"], S[t]["s"]
                e_top[t], e_trend[t] = (I - a) * (s == TOP), (I - a) * (s - 2.0)
                x5 += I[s == TOP].sum(); n5 += (s == TOP).sum(); v_trend += ((s - 2.0) ** 2).sum()
            out["pooled"][f"{group}|{a}|{m}"] = dict(
                top_ratio=float(x5 / n5 / a),
                stress=pooled_z(date_sums(e_top, dates, didx, D), a * (1 - a) * n5, block_indices(D, rng)),
                trend=pooled_z(date_sums(e_trend, dates, didx, D), a * (1 - a) * v_trend, block_indices(D, rng)))

# ---------------- (b) crisis windows, 1% VaR
for group, members in GROUPS.items():
    for c, (d0, d1) in CRISES.items():
        row = {"days": 0, "expected": 0.0, "top_share": 0.0}
        top = 0
        for t in members:
            w = (S[t]["dates"] >= d0) & (S[t]["dates"] <= d1)
            row["days"] += int(w.sum()); top += int((S[t]["s"][w] == TOP).sum())
            for m in EMP_MODELS:
                row[m] = row.get(m, 0) + int(S[t][f"0.01|{m}|I"][w].sum())
        row["expected"], row["top_share"] = 0.01 * row["days"], top / max(row["days"], 1)
        out["crisis"][f"{group}|{c}"] = row

json.dump(out, open("res_banks.json", "w"), indent=1)
print("samples:", out["samples"])
for a in ("0.01", "0.05"):
    print(f"\n{a}: asset model  rate  Q5  | p Kupiec CC DQ stress trend")
    for t in TICKERS:
        for m in GARCH_FAMILY:
            r = out["per_asset"][f"{t}|{a}|{m}"]
            print(f"  {t:5s} {m:8s} {r['rate']:.2f} {r['q5']:.2f} | {r['p_kupiec']:.3f} {r['p_cc']:.3f} "
                  f"{r['p_dq']:.3f} {r['p_stress']:.3f} {r['p_trend']:.3f}")
print("\npooled: top ratio, stress z (naive / date-clustered / block), block p, trend block z")
for k, v in out["pooled"].items():
    st = v["stress"]
    print(f"  {k} {v['top_ratio']:.2f} {st['z_naive']:.1f} / {st['z_cluster']:.1f} / {st['z_block']:.1f} "
          f"p {st['p_block']:.3f} trend {v['trend']['z_block']:.1f}")
print("\ncrises:")
for k, v in out["crisis"].items():
    print(" ", k, v)
