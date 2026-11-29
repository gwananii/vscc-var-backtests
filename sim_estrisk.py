"""Estimation risk and re-estimation frequency (Section 5.8, Table S14).

A correctly specified GARCH-t model under GARCH-t data, with parameters (a) known (Oracle), (b) estimated once
on R = 1,000 days, (c) re-estimated every 20 days on a rolling 1,000-day window, (d) re-estimated every day.
Evaluation samples of 250 and 1,000 days; EWMA quintile states with estimation-window thresholds.

usage: python sim_estrisk.py NREP SEED            writes res_estrisk_SEED.json
(run_all.py averages the two seeds of the paper, 11 and 12, into res_estrisk.json)
"""
import json
import sys
import time
import warnings

import numpy as np
from arch import arch_model

from backtests import all_tests
from common import ALPHAS, K, TESTS, assign, ewma, progress, simulate, t_quantile, thresholds, true_quantile

warnings.filterwarnings("ignore")
NREP, SEED = int(sys.argv[1]), int(sys.argv[2])
R, P = 1000, 1000
WINDOWS = (250, 1000)
SCHEMES = ["Oracle", "Fixed", "Rolling-20", "Rolling-1"]
rng = np.random.default_rng(SEED)
rej = {(a, sc, w, t): 0 for a in ALPHAS for sc in SCHEMES for w in WINDOWS for t in TESTS}


def fit(x, start=None):
    """GARCH(1,1)-t parameters (omega, alpha, beta, nu), warm-started from `start` when given."""
    m = arch_model(x, mean="Zero", vol="GARCH", dist="t")
    res = m.fit(disp="off", starting_values=start, options={"maxiter": 100}) if start is not None else m.fit(disp="off")
    return res.params.values


def one_step(r, t, p):
    """sigma_t and nu from parameters p, filtering the window r[t - R:t] from its sample variance."""
    om, a, b, nu = p
    x = r[t - R:t]
    s2 = np.var(x)
    for v in x:
        s2 = om + a * v * v + b * s2
    return np.sqrt(s2), nu


t0 = time.time()
for rep in range(NREP):
    progress(rep, NREP, t0)
    r, sig = simulate("garch_t", R + P, rng)
    sew = ewma(r)
    s_all = assign(sew[R:], thresholds(sew[:R]))
    sigma = {sc: np.empty(P) for sc in SCHEMES}
    nus = {sc: np.empty(P) for sc in SCHEMES}
    sigma["Oracle"] = sig[R:]
    p0 = fit(r[:R])
    p1, p20 = p0.copy(), p0.copy()
    om, a, b, nu = p0                                   # fixed: filter forward with the first estimates
    s2 = np.var(r[:R])
    for t in range(R + P):
        if t >= R:
            sigma["Fixed"][t - R], nus["Fixed"][t - R] = np.sqrt(s2), nu
        s2 = om + a * r[t] ** 2 + b * s2
    for i, t in enumerate(range(R, R + P)):
        if i % 20 == 0 and i > 0:
            p20 = fit(r[t - R:t], p20)
        sigma["Rolling-20"][i], nus["Rolling-20"][i] = one_step(r, t, p20)
        if i > 0:
            p1 = fit(r[t - R:t], p1)
        sigma["Rolling-1"][i], nus["Rolling-1"][i] = one_step(r, t, p1)
    for al in ALPHAS:
        for sc in SCHEMES:
            q = true_quantile("garch_t", al) if sc == "Oracle" else t_quantile(al, nus[sc])
            V = sigma[sc] * q
            I = (r[R:] < V).astype(float)
            for w in WINDOWS:
                res = all_tests(I[:w], V[:w], s_all[:w], K, al)
                for t in TESTS:
                    rej[(al, sc, w, t)] += bool(res[t])
json.dump({"|".join(map(str, k)): v / NREP for k, v in rej.items()}, open(f"res_estrisk_{SEED}.json", "w"))
print("done")
