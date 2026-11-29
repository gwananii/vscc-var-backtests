"""Monte Carlo study of Section 5 (Tables 1 and 2; Tables S12, S13, S17 and S21).

Each replication simulates R = 1,000 estimation days and P = 1,000 evaluation days from one design, fits the
VaR models once on the estimation window, and applies the eight tests to the first 250 and the first 1,000
evaluation days. States are EWMA quintiles, with thresholds from the estimation window ('pre', the paper's
rule) or from the evaluation window itself ('full', the look-ahead pitfall of Section 5.7).
With 'pre' thresholds the script also computes the enriched DQ tests (DQ + state dummies, chi2(10);
DQ + state rank, chi2(7)) on the same draws.

usage: python sim_mc.py DGP NREP SEED [pre|full]      DGP = garch_t, gjr_t or sv
writes res{pre|full}_mc_DGP_SEED.json (rejection rates, hit rates by state), stats{pre|full}_DGP_SEED.npz
(raw statistics, for sizeadj.py) and, for 'pre', statsdqx_DGP_SEED.npz (for dqx_power.py).
"""
import json
import sys
import time
import warnings

import numpy as np
from arch import arch_model
from scipy import stats

from backtests import all_tests, dq_test
from common import (ALPHAS, K, TESTS, assign, ewma, garch_filter, hs_var, progress, simulate, t_var,
                    thresholds, true_quantile)

warnings.filterwarnings("ignore")
DGP, NREP, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
THR = sys.argv[4] if len(sys.argv) > 4 else "pre"
R, P = 1000, 1000
WINDOWS = (250, 1000)
MODELS = ["Oracle", "HS-250", "EWMA-N", "GARCH-N", "GARCH-t", "FHS"]
rng = np.random.default_rng(SEED)

cells = [(a, m, w) for a in ALPHAS for m in MODELS for w in WINDOWS]
rej = {c + (t,): 0 for c in cells for t in TESTS}
hits = {c + (j,): 0.0 for c in cells for j in range(K)}
days = {c + (j,): 0.0 for c in cells for j in range(K)}
STATS = {c: [] for c in cells}
STATS_DQX = {c: [] for c in cells}

t0 = time.time()
for rep in range(NREP):
    progress(rep, NREP, t0)
    r, sig = simulate(DGP, R + P, rng)
    rin, rout = r[:R], r[R:]
    sig_ew = ewma(r)
    pN = arch_model(rin, mean="Zero", vol="GARCH", dist="normal").fit(disp="off").params
    pT = arch_model(rin, mean="Zero", vol="GARCH", dist="t").fit(disp="off").params
    sN = garch_filter(r, pN["omega"], pN["alpha[1]"], pN["beta[1]"], np.var(rin))
    sT = garch_filter(r, pT["omega"], pT["alpha[1]"], pT["beta[1]"], np.var(rin))
    zres = rin / sN[:R]
    thr_pre = thresholds(sig_ew[:R])
    for a in ALPHAS:
        var = {"Oracle": sig[R:] * true_quantile(DGP, a),
               "HS-250": hs_var(r, R, R + P, a),
               "EWMA-N": sig_ew[R:] * stats.norm.ppf(a),
               "GARCH-N": sN[R:] * stats.norm.ppf(a),
               "GARCH-t": t_var(sT[R:], a, pT["nu"]),
               "FHS": sN[R:] * np.quantile(zres, a)}
        for m in MODELS:
            I_all = (rout < var[m]).astype(float)
            for w in WINDOWS:
                I, v = I_all[:w], var[m][:w]
                ew = sig_ew[R:R + w]
                s = assign(ew, thresholds(ew) if THR == "full" else thr_pre)
                res = all_tests(I, v, s, K, a)
                STATS[(a, m, w)].append(res["_stats"])
                for t in TESTS:
                    rej[(a, m, w, t)] += bool(res[t])
                for j in range(K):
                    hits[(a, m, w, j)] += res["_x"][j]
                    days[(a, m, w, j)] += res["_n"][j]
                if THR == "pre":
                    dqs, rk1 = dq_test(I, v, a, extra=np.eye(K)[s][:, 1:])
                    dqr, rk2 = dq_test(I, v, a, extra=s + 1.0)
                    st = res["_stats"]
                    STATS_DQX[(a, m, w)].append(np.array([st[2], st[4], st[6], st[7], dqs, dqr, rk1, rk2]))


def key(c):
    return "|".join(map(str, c))


json.dump(dict(DGP=DGP, NREP=NREP,
               rej={key(c): v / NREP for c, v in rej.items()},
               hitrate={key(c): v / max(days[c], 1) for c, v in hits.items()},
               occ={key(c): v / NREP for c, v in days.items()}),
          open(f"res{THR}_mc_{DGP}_{SEED}.json", "w"))
np.savez(f"stats{THR}_{DGP}_{SEED}.npz", **{key(c): np.array(v) for c, v in STATS.items()})
if THR == "pre":
    np.savez(f"statsdqx_{DGP}_{SEED}.npz", **{key(c): np.array(v) for c, v in STATS_DQX.items()})
print("done", DGP)
