"""Instrument efficiency (Theorem 4; Table 3).

In simulation the true exception probability p_t is known, so the failure pattern delta_t = p_t - alpha is
observed. An instrument vector h_t has local noncentrality lambda_h = E[delta h]' E[hh']^{-1} E[delta h] /
(alpha (1 - alpha)); the optimal instrument, delta itself, gives lambda* = E[delta^2] / (alpha (1 - alpha)).
For each design and VaR model the script reports the share of the state-dependent part captured,
(lambda_h - lambda_K) / (lambda* - lambda_K), where lambda_K is Kupiec's (a constant only).

writes res_instr.json
"""
import json
import warnings

import numpy as np
from arch import arch_model
from scipy import stats

from common import K, assign, ewma, garch_filter, hs_var, noncentrality, simulate, t_var, thresholds, true_cdf

warnings.filterwarnings("ignore")
N, BURN, ST = 300_000, 1000, 1000            # path length, burn-in, first evaluation day
out = {}

for dgp, seed in (("garch_t", 21), ("gjr_t", 22), ("sv", 23)):
    rng = np.random.default_rng(seed)
    r, sig = simulate(dgp, N, rng, burn=BURN)
    cdf = true_cdf(dgp)
    sew = ewma(r)
    p = arch_model(r[:ST], mean="Zero", vol="GARCH", dist="t").fit(disp="off").params   # GARCH-t, fitted once
    sGt = garch_filter(r, p["omega"], p["alpha[1]"], p["beta[1]"], np.var(r[:ST]))
    sl = slice(ST, len(r))
    s = assign(sew[sl], thresholds(sew[:ST]))
    D = np.eye(K)[s]
    rank = s + 1.0
    lv = np.log(sew[sl])
    dlv = np.log(sew[ST:]) - np.log(sew[ST - 22:len(r) - 22])          # 22-day change in log EWMA volatility
    for a in (0.01, 0.05):
        VaR = {"HS-250": hs_var(r, ST, len(r), a, chunk=20000),
               "EWMA-N": sew[sl] * stats.norm.ppf(a),
               "GARCH-t (estimated)": t_var(sGt[sl], a, p["nu"])}
        if dgp != "sv":
            VaR["True volatility, normal quantile"] = sig[sl] * stats.norm.ppf(a)
        for m, v in VaR.items():
            pt = cdf(v / sig[sl])
            delta = pt - a
            I = (rng.random(len(pt)) < pt).astype(float)          # hits drawn from the true p_t
            lags = np.column_stack([np.concatenate([np.full(j, a), I[:-j]]) for j in range(1, 5)])
            one = np.ones((len(delta), 1))
            inst = {"Kupiec (constant)": one,
                    "VS states (5 dummies)": D,
                    "VS trend (constant + rank)": np.column_stack([one, rank]),
                    "Log volatility (constant + log v)": np.column_stack([one, lv]),
                    "Level and 22-day change of log v": np.column_stack([one, lv, dlv]),
                    "DQ (constant, 4 lagged hits, VaR)": np.column_stack([one, lags, v]),
                    "DQ enriched with state dummies": np.column_stack([one, lags, v, D[:, 1:]]),
                    "DQ: constant + VaR only": np.column_stack([one, v]),
                    "DQ: constant + 4 lagged hits": np.column_stack([one, lags])}
            ls, lk = np.mean(delta ** 2), noncentrality(delta, one)
            row = {"mean_delta_over_alpha": float(np.mean(delta) / a), "sd_delta_over_alpha": float(np.std(delta) / a),
                   "state_share": float((ls - lk) / ls)}
            for nm, H in inst.items():
                lh = noncentrality(delta, H)
                row[nm] = dict(total=lh / ls, beyond=(lh - lk) / (ls - lk) if ls - lk > 1e-14 else float("nan"),
                               df=H.shape[1])
            out[f"{dgp}|{a}|{m}"] = row
            print(dgp, a, m, "state-dependent share %.2f" % row["state_share"],
                  " ".join("%s %.2f" % (k.split(" (")[0][:14], row[k]["beyond"]) for k in inst if k != "Kupiec (constant)"),
                  flush=True)
json.dump(out, open("res_instr.json", "w"), indent=1)
