"""Size-adjusted power (Table 2) and the enriched-DQ comparison (Table S21), from the statistics saved by
sim_mc.py. Each test's critical value is the 95% quantile of its statistic under the Oracle model in the same
replications, randomized at ties, so that every test has size exactly 5%.

writes res_sizeadj.json (Table 2) and res_dqx_power.json (Table S21: nominal and size-adjusted rejection
rates of DQ, the VSCC omnibus, stress and trend tests, and DQ enriched with state dummies or the state rank).
"""
import json

import numpy as np
from scipy import stats

from common import TESTS, size_adjusted

RUNS = {"garch_t_1": "GARCH-t", "gjr_t_2": "GJR-GARCH-t", "sv_3": "Stochastic vol."}
DQX_TESTS = ["DQ", "VS-LR", "VS-Stress", "VS-Trend", "DQ + state dummies", "DQ + state rank"]

# ---------------- Table 2: the eight tests
res = {}
for f, lab in RUNS.items():
    A = np.load(f"statspre_{f}.npz")
    for k in A.files:
        a, m, w = k.split("|")
        if m != "Oracle":
            res[f"{lab}|{a}|{w}|{m}"] = [float(x) for x in
                                         size_adjusted(np.nan_to_num(A[k]), np.nan_to_num(A[f"{a}|Oracle|{w}"]))]
json.dump(res, open("res_sizeadj.json", "w"), indent=1)
print("Tests:", ", ".join(TESTS))
for k, v in res.items():
    if "HS-250" in k:
        print(k, [round(100 * x, 1) for x in v])

# ---------------- Table S21: enriched DQ
# columns of statsdqx: DQ, LR_VS, -p_stress, trend, DQ + dummies, DQ + rank, and the two enriched df
out = {}
for f, lab in RUNS.items():
    A = np.load(f"statsdqx_{f}.npz")
    for k in A.files:
        a, m, w = k.split("|")
        S = A[k]
        p = [stats.chi2.sf(S[:, 0], 6), stats.chi2.sf(S[:, 1], 5), -S[:, 2], stats.norm.sf(S[:, 3]),
             stats.chi2.sf(S[:, 4], S[:, 6]), stats.chi2.sf(S[:, 5], S[:, 7])]
        raw = [float(np.mean(x < 0.05)) for x in p]
        adj = None if m == "Oracle" else size_adjusted(np.nan_to_num(S[:, :6]), np.nan_to_num(A[f"{a}|Oracle|{w}"][:, :6]))
        out[f"{lab}|{a}|{w}|{m}"] = dict(raw=dict(zip(DQX_TESTS, raw)), adj=dict(zip(DQX_TESTS, adj)) if adj else None)
json.dump(out, open("res_dqx_power.json", "w"), indent=1)
for k, v in out.items():
    if k.split("|")[2] == "1000":
        print(k, "raw", [round(100 * x) for x in v["raw"].values()],
              "adj", [round(100 * x) for x in v["adj"].values()] if v["adj"] else "")
