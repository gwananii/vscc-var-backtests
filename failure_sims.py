"""When volatility states are the wrong instrument (Section 5.10, Table S18).

(A) Jumps. Returns follow GARCH(1,1)-t plus compound-Poisson jumps (probability 2% a day, size N(-1, 3^2) in
    percent); the VaR model is the true GARCH-t filter and quantile but ignores the jumps. A jump of a given
    size matters more when volatility is low, so the model's exceptions concentrate in calm states. Reported:
    the share of the variance of the failure pattern delta_t explained by each instrument (on one long path),
    and rejection rates at T = 1,000.
(B) Structural break. GARCH(1,1)-t data whose unconditional variance quadruples halfway through a 1,000-day
    evaluation window. Models: Oracle (size), HS-250, and GARCH-t estimated before the break. States from the
    EWMA forecast with thresholds fixed in advance (estimation window) or rolling (previous 1,000 days).

usage: python failure_sims.py [NREP]          writes res_failure.json
"""
import json
import sys

import numpy as np
from arch import arch_model
from scipy import stats

from backtests import all_tests
from common import (ALPHAS, K, NU, TESTS, TSCALE, assign, ewma, garch_filter, hs_var, rolling_states,
                    t_var, thresholds, true_quantile)

rng = np.random.default_rng(51)
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 300
JUMP_P, JUMP_MU, JUMP_SD = 0.02, -1.0, 3.0
R, P = 1000, 1000


def sim_jump(n, burn=500):
    """GARCH(1,1)-t returns plus compound-Poisson jumps; returns r and the GARCH sigma (jumps excluded)."""
    N = n + burn
    z = rng.standard_t(NU, N) * TSCALE
    jump = (rng.random(N) < JUMP_P) * rng.normal(JUMP_MU, JUMP_SD, N)
    s2 = np.empty(N); r = np.empty(N); s2[0] = 1.0
    for t in range(N):
        if t > 0:
            s2[t] = 0.02 + 0.08 * r[t - 1] ** 2 + 0.90 * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t] + jump[t]
    return r[burn:], np.sqrt(s2[burn:])


def sim_break(burn=500):
    """GARCH(1,1)-t returns over R + P days whose unconditional variance rises from 1 to 4 at R + P / 2."""
    N = R + P + burn
    z = rng.standard_t(NU, N) * TSCALE
    om = np.where(np.arange(N) < burn + R + P // 2, 0.02, 0.08)
    s2 = np.empty(N); r = np.empty(N); s2[0] = 1.0
    for t in range(N):
        if t > 0:
            s2[t] = om[t] + 0.08 * r[t - 1] ** 2 + 0.90 * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t]
    return r[burn:], np.sqrt(s2[burn:])


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)          # quadrature over the normal jump size


def true_p(var, sig):
    """Pr(r_t < VaR_t | F_{t-1}) under the jump design."""
    p0 = stats.t.cdf(var / sig / TSCALE, NU)
    J = JUMP_MU + JUMP_SD * GH_X[None, :]
    pj = (stats.t.cdf((var[:, None] - J) / sig[:, None] / TSCALE, NU) * GH_W[None, :]).sum(1) / GH_W.sum()
    return (1 - JUMP_P) * p0 + JUMP_P * pj


def explained_share(delta, H):
    """Share of Var(delta) explained by a regression on H with a constant."""
    X = np.column_stack([np.ones(len(delta)), H])
    b, *_ = np.linalg.lstsq(X, delta, rcond=None)
    return float(np.var(X @ b) / np.var(delta))


out = {"jump_eff": {}, "jump_rej": {}, "break_rej": {}, "break_occ": {}}

# ---------------- (A) jumps: which instruments track the failure pattern (one long path)
r, sig = sim_jump(300_000)
v = ewma(r)
s = assign(v[R:], thresholds(v[:R]))
D = np.column_stack([(s == j).astype(float) for j in range(1, K)])
for a in ALPHAS:
    var = sig * true_quantile("garch_t", a)
    p = true_p(var[R:], sig[R:])
    delta = p - p.mean()               # the state-dependent part of the failure pattern
    I = (r[R:] < var[R:]).astype(float)
    lags = np.column_stack([np.concatenate([np.full(j, a), I[:-j]]) for j in range(1, 5)])
    out["jump_eff"][str(a)] = dict(
        overall_rate=float(p.mean() / a),
        rate_by_state=[float(p[s == j].mean() / a) for j in range(K)],
        states=explained_share(delta, D), log_vol=explained_share(delta, np.log(v[R:])),
        lagged_hits=explained_share(delta, lags), dq=explained_share(delta, np.column_stack([lags, var[R:]])))
print("jump efficiency", json.dumps(out["jump_eff"], indent=0))

# ---------------- (A) jumps: rejection rates at T = 1,000
rej = {(a, t): 0 for a in ALPHAS for t in TESTS}
for rep in range(NREP):
    r, sig = sim_jump(R + P)
    v = ewma(r)
    s = assign(v[R:], thresholds(v[:R]))
    for a in ALPHAS:
        var = t_var(sig[R:], a, NU)
        res = all_tests((r[R:] < var).astype(float), var, s, K, a)
        for t in TESTS:
            rej[(a, t)] += bool(res[t])
out["jump_rej"] = {f"{a}|{t}": c / NREP for (a, t), c in rej.items()}
print("jump rejections", {k: round(x, 3) for k, x in out["jump_rej"].items()})

# ---------------- (B) structural break
MODELS = ["Oracle", "HS-250", "GARCH-t"]
SCHEMES = ("fixed", "rolling")
rej = {(sc, a, m, t): 0 for sc in SCHEMES for a in ALPHAS for m in MODELS for t in TESTS}
occ = {(sc, h): 0.0 for sc in SCHEMES for h in ("before", "after")}
for rep in range(NREP):
    r, sig = sim_break()
    p = arch_model(r[:R], mean="Zero", vol="GARCH", dist="t").fit(disp="off").params
    sT = garch_filter(r, p["omega"], p["alpha[1]"], p["beta[1]"], np.var(r[:R]))
    v = ewma(r)
    states = {"fixed": assign(v[R:], thresholds(v[:R])), "rolling": rolling_states(v, R)}
    for sc, s in states.items():
        occ[(sc, "before")] += np.mean(s[:P // 2] == K - 1) / NREP
        occ[(sc, "after")] += np.mean(s[P // 2:] == K - 1) / NREP
    for a in ALPHAS:
        var = {"Oracle": t_var(sig[R:], a, NU), "HS-250": hs_var(r, R, R + P, a),
               "GARCH-t": t_var(sT[R:], a, p["nu"])}
        for m in MODELS:
            I = (r[R:] < var[m]).astype(float)
            for sc, s in states.items():
                res = all_tests(I, var[m], s, K, a)
                for t in TESTS:
                    rej[(sc, a, m, t)] += bool(res[t])
    if rep % 50 == 0:
        print("break replication", rep, flush=True)
out["break_rej"] = {f"{sc}|{a}|{m}|{t}": c / NREP for (sc, a, m, t), c in rej.items()}
out["break_occ"] = {f"{sc}|{h}": float(x) for (sc, h), x in occ.items()}
json.dump(out, open("res_failure.json", "w"), indent=1)
print("top-state occupancy", out["break_occ"])
for a in ALPHAS:
    for m in MODELS:
        for sc in SCHEMES:
            print(a, m, sc, {t: out["break_rej"][f"{sc}|{a}|{m}|{t}"] for t in TESTS})
