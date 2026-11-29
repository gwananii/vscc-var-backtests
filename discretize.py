"""Discrete states against continuous instruments (Theorem 5; Tables S15 and S16).

(A) Efficiency as a function of the number of states k, and of the functional form of a continuous instrument
    (v, log v, v^2, rank of v), measured on the failure pattern delta_t as in instr_eff.py.
(B) Size of Wald tests with continuous instruments and of the state tests under the Oracle (hits independent
    Bernoulli(alpha) draws, unrelated to v), with GARCH-t volatility.

writes res_discretize.json
"""
import json
import warnings

import numpy as np
from scipy import stats

from backtests import vs_tests
from common import assign, ewma, hs_var, noncentrality, simulate, thresholds, true_cdf

warnings.filterwarnings("ignore")
rng = np.random.default_rng(31)
out = {"A": {}, "B": {}}

# ---------------- (A) efficiency
N, ST = 300_000, 1000
for dgp in ("garch_t", "gjr_t"):
    r, sig = simulate(dgp, N, rng)
    cdf = true_cdf(dgp)
    sew = ewma(r)
    v = sew[ST:]
    a = 0.05
    VaR = {"HS-250": hs_var(r, ST, N, a, chunk=20000), "EWMA-N": v * stats.norm.ppf(a)}
    for m, V in VaR.items():
        delta = cdf(V / sig[ST:]) - a
        one = np.ones((len(delta), 1))
        ls, lk = np.mean(delta ** 2), noncentrality(delta, one)

        def beyond(H):
            return (noncentrality(delta, H) - lk) / (ls - lk)

        row = {f"states k={k}": beyond(np.eye(k)[assign(v, thresholds(sew[:ST], k))]) for k in (2, 3, 5, 10, 20, 50)}
        rank = (np.argsort(np.argsort(v)) + 0.5) / len(v)
        for lab, h in (("v", v), ("log v", np.log(v)), ("v^2", v ** 2), ("rank of v", rank)):
            row[f"continuous: {lab}"] = beyond(np.column_stack([one, h]))
        # fine bins: an upper bound for any function of v
        row["best function of v (200 bins)"] = beyond(np.eye(200)[assign(v, thresholds(v, 200))])
        out["A"][f"{dgp}|{a}|{m}"] = row
        print(dgp, m, {k: round(100 * x) for k, x in row.items()}, flush=True)

# ---------------- (B) size under the Oracle
NREP = 2000
for a in (0.01, 0.05):
    for T in (250, 1000):
        rej = {"Wald: 1, v": 0, "Wald: 1, log v": 0, "Wald: 1, v^2": 0, "VS omnibus (5 states)": 0, "VS trend": 0}
        for rep in range(NREP):
            r, sig = simulate("garch_t", 1000 + T, rng)
            sew = ewma(r)
            v = sew[1000:]
            I = (rng.random(T) < a).astype(float)
            e = I - a
            for nm, h in (("Wald: 1, v", v), ("Wald: 1, log v", np.log(v)), ("Wald: 1, v^2", v ** 2)):
                H = np.column_stack([np.ones(T), h])
                g = H.T @ e / np.sqrt(T)
                W = g @ np.linalg.solve(H.T @ H / T, g) / (a * (1 - a))
                rej[nm] += W > stats.chi2.ppf(0.95, 2)
            vt = vs_tests(I, assign(v, thresholds(sew[:1000])), 5, a)
            rej["VS omnibus (5 states)"] += vt["LR_VS"] > stats.chi2.ppf(0.95, 5)
            rej["VS trend"] += np.nan_to_num(vt["trend"]) > stats.norm.ppf(0.95)
        out["B"][f"{a}|{T}"] = {k: x / NREP for k, x in rej.items()}
        print(a, T, {k: round(100 * x / NREP, 1) for k, x in rej.items()}, flush=True)
json.dump(out, open("res_discretize.json", "w"), indent=1)
