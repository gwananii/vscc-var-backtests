"""Pooled tests across the 18 series, Figure 2, and economic significance (Section 6.4 and Table 5;
Figure 2; Online Appendices S3 and S8).

Uses the daily arrays saved by empirical.py (emp_series/*.npz).
(1) Pooled stress, trend and unconditional tests with three variances: independence across series and days,
    clustering by calendar date, and a moving-block bootstrap over dates (20-day blocks).
(2) Pooled exception ratios by volatility quintile with block-bootstrap 95% intervals (Figure 2).
(3) Economic significance: the VaR multiplier that restores coverage in the top and bottom states, the
    two-horizon traffic light on rolling 1,000-day windows, and the capital multiplier implied by the Basel
    plus factor when a stress-state zone is used alongside the annual zone.

writes res_panel_econ.json
"""
import glob
import json
import os

import numpy as np
from scipy import stats

from common import ALPHAS, EMP_MODELS, GARCH_FAMILY, K, block_indices, date_index, date_sums, pooled_z

rng = np.random.default_rng(41)
TOP = K - 1
series = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in sorted(glob.glob("emp_series/*.npz"))}
names = list(series)
dates = {n: series[n]["dates"] for n in names}
alld, didx = date_index(list(dates.values()))
D = len(alld)
out = {"pooled": {}, "fig2": {}, "multiplier": {}, "two_horizon": {}, "capital": {}}

# ---------------- (1) pooled tests
for a in ALPHAS:
    for m in EMP_MODELS:
        e_top, e_trend, e_all = {}, {}, {}
        x5 = n5 = 0
        for n in names:
            I, s = series[n][f"{a}|{m}|I"], series[n]["s"]
            e = I - a
            e_top[n], e_trend[n], e_all[n] = e * (s == TOP), e * (s - 2.0), e     # trend score: state rank, centred
            x5 += I[s == TOP].sum(); n5 += (s == TOP).sum()
        v_naive = {"stress": a * (1 - a) * n5,
                   "trend": a * (1 - a) * sum(((series[n]["s"] - 2.0) ** 2).sum() for n in names),
                   "uc": a * (1 - a) * sum(len(series[n]["s"]) for n in names)}
        res = {"top_ratio": float(x5 / n5 / a), "x5": int(x5), "n5": int(n5)}
        for lab, e_ in (("stress", e_top), ("trend", e_trend), ("uc", e_all)):
            res[lab] = pooled_z(date_sums(e_, dates, didx, D), v_naive[lab], block_indices(D, rng))
        out["pooled"][f"{a}|{m}"] = res

# ---------------- (2) Figure 2: exception ratios by quintile with block-bootstrap intervals
for a in ALPHAS:
    for m in GARCH_FAMILY:
        ratio, lo, hi = [], [], []
        for j in range(K):
            num = date_sums({n: series[n][f"{a}|{m}|I"] * (series[n]["s"] == j) for n in names}, dates, didx, D)
            den = date_sums({n: (series[n]["s"] == j).astype(float) for n in names}, dates, didx, D)
            idx = block_indices(D, rng)
            boot = num[idx].sum(1) / den[idx].sum(1) / a
            ratio.append(float(num.sum() / den.sum() / a))
            lo.append(float(np.quantile(boot, 0.025))); hi.append(float(np.quantile(boot, 0.975)))
        out["fig2"][f"{a}|{m}"] = dict(ratio=ratio, lo=lo, hi=hi)

# ---------------- (3a) VaR multiplier that restores coverage in the top and bottom states
for a in ALPHAS:
    for m in EMP_MODELS:
        per = {TOP: [], 0: []}
        pooled = {TOP: [], 0: []}
        for n in names:
            u = series[n]["r"] / series[n][f"{a}|{m}|V"]          # > 1: the loss exceeded the VaR
            for j in (TOP, 0):
                uj = u[series[n]["s"] == j]
                per[j].append(float(np.quantile(uj, 1 - a)))
                pooled[j].append(uj)
        top = per[TOP]
        out["multiplier"][f"{a}|{m}"] = dict(
            top_median=float(np.median(top)), top_iqr=[float(np.quantile(top, .25)), float(np.quantile(top, .75))],
            bottom_median=float(np.median(per[0])),
            top_pooled=float(np.quantile(np.concatenate(pooled[TOP]), 1 - a)),
            bottom_pooled=float(np.quantile(np.concatenate(pooled[0]), 1 - a)),
            per_series_top=dict(zip(names, top)))

# ---------------- (3b) two horizons and (3c) the capital plus factor, 1% VaR
PLUS = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}      # Basel (1996) yellow-zone plus factors


def plus_factor(x):
    return 0.0 if x <= 4 else PLUS.get(x, 1.0)


def basel_equivalent(x5, n5, a=0.01):
    """Number of exceptions out of 250 with the same binomial cumulative probability as x5 out of n5."""
    p = stats.binom.cdf(x5, n5, a)
    return int(np.searchsorted(stats.binom.cdf(np.arange(0, 251), 250, a), p - 1e-12))


a, W, STEP = 0.01, 1000, 20
for m in EMP_MODELS:
    wins = ann_green = st_bad = both = 0
    mult_ann, mult_comb = [], []
    for n in names:
        I, s = series[n][f"{a}|{m}|I"], series[n]["s"]
        for start in range(0, len(I) - W + 1, STEP):
            Iw, sw = I[start:start + W], s[start:start + W]
            x_ann = int(Iw[-250:].sum())
            x5, n5 = int(Iw[sw == TOP].sum()), int((sw == TOP).sum())
            green = x_ann <= 4
            bad = (stats.binom.cdf(x5, n5, a) if n5 > 0 else 0.0) >= 0.95
            wins += 1; ann_green += green; st_bad += bad; both += green and bad
            k_ann = plus_factor(x_ann)
            k_st = plus_factor(basel_equivalent(x5, n5, a)) if n5 > 0 else 0.0
            mult_ann.append(3 + k_ann); mult_comb.append(3 + max(k_ann, k_st))
    mult_ann, mult_comb = np.array(mult_ann), np.array(mult_comb)
    out["two_horizon"][m] = dict(windows=wins, annual_green=ann_green / wins, stress_bad=st_bad / wins,
                                 both=both / wins)
    out["capital"][m] = dict(mean_mult_annual=float(mult_ann.mean()), mean_mult_combined=float(mult_comb.mean()),
                             mean_increase_pct=float(100 * (mult_comb / mult_ann - 1).mean()),
                             share_windows_increase=float((mult_comb > mult_ann).mean()))

json.dump(out, open("res_panel_econ.json", "w"), indent=1)

# ---------------- summary
for a in ALPHAS:
    print(f"\nPooled tests, {a:.0%} VaR: top ratio | stress z naive / cluster / block | trend z naive / cluster / block")
    for m in EMP_MODELS:
        r = out["pooled"][f"{a}|{m}"]
        st, tr = r["stress"], r["trend"]
        print(f"  {m:8s} {r['top_ratio']:.2f} | {st['z_naive']:.1f} / {st['z_cluster']:.1f} / {st['z_block']:.1f}"
              f" | {tr['z_naive']:.1f} / {tr['z_cluster']:.1f} / {tr['z_block']:.1f}"
              f" | var ratio stress {st['var_ratio_block']:.2f}")
for a in ALPHAS:
    print(f"\nVaR multiplier restoring coverage, {a:.0%}: top median [IQR] / bottom median / pooled top, bottom")
    for m in EMP_MODELS:
        r = out["multiplier"][f"{a}|{m}"]
        print(f"  {m:8s} {r['top_median']:.2f} [{r['top_iqr'][0]:.2f}, {r['top_iqr'][1]:.2f}] / "
              f"{r['bottom_median']:.2f} / {r['top_pooled']:.2f}, {r['bottom_pooled']:.2f}")
print("\nTwo horizons and capital (1% VaR)")
for m in EMP_MODELS:
    t, c = out["two_horizon"][m], out["capital"][m]
    print(f"  {m:8s} windows {t['windows']} green {t['annual_green']:.0%} stress-bad {t['stress_bad']:.0%} "
          f"both {t['both']:.0%} | multiplier {c['mean_mult_annual']:.2f} -> {c['mean_mult_combined']:.2f} "
          f"(+{c['mean_increase_pct']:.1f}%), windows raised {c['share_windows_increase']:.0%}")
