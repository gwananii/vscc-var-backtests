"""Backtest statistics for VaR hit sequences, including the volatility-state (VSCC) family.

Conventions: r_t is the return, VaR_t the alpha-quantile forecast (a negative number for small alpha) and
I_t = 1{r_t < VaR_t} the hit. States s_t in {0, ..., k - 1} must be known at the close of day t - 1.
"""
import numpy as np
from scipy import optimize, stats
from scipy.special import xlogy


def bern_ll(x, n, p):
    """Bernoulli log-likelihood of x hits in n days at probability p (0 log 0 = 0)."""
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return xlogy(x, p) + xlogy(n - x, 1 - p)


def bern_ll_hat(x, n):
    """Bernoulli log-likelihood at the maximum likelihood estimate x / n."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ph = np.where(n > 0, x / np.maximum(n, 1), 0.0)
    return xlogy(x, ph) + xlogy(n - x, 1 - ph)


def kupiec(I, alpha):
    """Kupiec (1995) proportion-of-failures statistic LR_UC, chi2(1)."""
    T, x = len(I), I.sum()
    return 2 * (bern_ll_hat(x, T) - bern_ll(x, T, alpha))


def christoffersen_ind(I):
    """Christoffersen (1998) first-order Markov independence statistic LR_IND, chi2(1)."""
    a, b = I[:-1], I[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    l1 = bern_ll_hat(n01, n00 + n01) + bern_ll_hat(n11, n10 + n11)
    l0 = bern_ll_hat(n01 + n11, n00 + n01 + n10 + n11)
    return 2 * (l1 - l0)


def dq_test(I, var, alpha, lags=4, extra=None):
    """Engle and Manganelli (2004) DQ statistic: the demeaned hit regressed on a constant, `lags` lagged hits
    and the VaR forecast, chi2(lags + 2). With `extra` (further regressors known at t - 1, one row per day)
    the regression is enriched and the function also returns the degrees of freedom (the regressor rank)."""
    hit = I - alpha
    T = len(I)
    X = [np.ones(T - lags)] + [hit[lags - l:T - l] for l in range(1, lags + 1)] + [var[lags:]]
    if extra is not None:
        X.append(np.asarray(extra, float).reshape(T, -1)[lags:])
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, hit[lags:], rcond=None)
    fitted = X @ beta
    stat = fitted @ fitted / (alpha * (1 - alpha))
    return stat if extra is None else (stat, int(np.linalg.matrix_rank(X)))


def duration_test(I):
    """Christoffersen and Pelletier (2004) Weibull duration test of independence, chi2(1);
    nan with fewer than two hits."""
    idx = np.flatnonzero(I)
    T = len(I)
    if len(idx) < 2:
        return np.nan
    d = np.diff(np.concatenate(([-1], idx, [T - 1]))).astype(float)
    # the first duration is censored unless the sample starts with a hit, the last unless it ends with one
    cens = np.zeros(len(d), bool)
    cens[0] = I[0] == 0
    cens[-1] = I[-1] == 0
    if d[-1] == 0:
        d, cens = d[:-1], cens[:-1]
    d = np.maximum(d, 1.0)
    nunc = np.sum(~cens)

    def prof_ll(b):
        ab = nunc / np.sum(d ** b)                    # a^b in closed form
        la = np.log(ab) / b
        lf = b * la + np.log(b) + (b - 1) * np.log(d) - ab * d ** b
        ls = -ab * d ** b
        return np.sum(np.where(cens, ls, lf))

    res = optimize.minimize_scalar(lambda lb: -prof_ll(np.exp(lb)), bounds=(-3, 3), method="bounded")
    return 2 * (-res.fun - prof_ll(1.0))


def vs_tests(I, s, k, alpha):
    """The VSCC family.
    LR_VS   omnibus, H0: pi_j = alpha for all j, chi2(k)
    LR_VSI  state independence, H0: pi_j equal across j, chi2(k - 1); LR_VS = LR_UC + LR_VSI exactly
    stress  one-sided exact binomial p-value for the top state, H1: pi_k > alpha
    trend   one-sided Cochran-Armitage score for pi_j increasing in j (alpha known), N(0, 1)
    """
    n = np.bincount(s, minlength=k).astype(float)
    x = np.bincount(s, weights=I, minlength=k)
    lr_vs = 2 * np.sum(bern_ll_hat(x, n) - bern_ll(x, n, alpha))
    lr_uc = 2 * (bern_ll_hat(x.sum(), n.sum()) - bern_ll(x.sum(), n.sum(), alpha))
    p_stress = stats.binom.sf(x[-1] - 1, n[-1], alpha)
    g = np.arange(1, k + 1, dtype=float)
    gbar = np.sum(n * g) / n.sum()
    num = np.sum((x - n * alpha) * (g - gbar))
    den = np.sqrt(alpha * (1 - alpha) * np.sum(n * (g - gbar) ** 2))
    return dict(LR_VS=lr_vs, LR_VSI=lr_vs - lr_uc, p_stress=p_stress, trend=num / den, x=x, n=n)


def exact_vs_critical(n, alpha, level, reps=200_000, seed=0):
    """Binomial Monte Carlo critical value of LR_VS given the state counts n (independent-hits benchmark)."""
    rng = np.random.default_rng(seed)
    x = rng.binomial(n.astype(int)[None, :], alpha, size=(reps, len(n)))
    lr = 2 * np.sum(bern_ll_hat(x, n[None, :]) - bern_ll(x, n[None, :], alpha), axis=1)
    return np.quantile(lr, 1 - level)


def asymptotic_power(mu, k, level=0.05):
    """Asymptotic power of Kupiec's test and the VSCC tests from Theorem 2, for equal-share states and
    standardized drifts mu_j = sqrt(w_j) delta_j / sqrt(alpha (1 - alpha))."""
    w = np.full(k, 1 / k)
    lam_vs = np.sum(mu ** 2)
    mu_uc = np.sum(np.sqrt(w) * mu)
    p_kup = stats.ncx2.sf(stats.chi2.ppf(1 - level, 1), 1, mu_uc ** 2) if mu_uc != 0 else level
    p_vs = stats.ncx2.sf(stats.chi2.ppf(1 - level, k), k, lam_vs) if lam_vs > 0 else level
    lam_i = lam_vs - mu_uc ** 2
    p_vsi = stats.ncx2.sf(stats.chi2.ppf(1 - level, k - 1), k - 1, lam_i) if lam_i > 1e-12 else level
    p_st = stats.norm.sf(stats.norm.ppf(1 - level) - mu[-1])
    g = np.arange(1, k + 1.0)
    gc = (g - g.mean()) / np.sqrt(np.mean((g - g.mean()) ** 2))
    p_tr = stats.norm.sf(stats.norm.ppf(1 - level) - np.sum(np.sqrt(w) * gc * mu))
    return dict(Kupiec=p_kup, VS_LR=p_vs, VS_Ind=p_vsi, VS_Stress=p_st, VS_Trend=p_tr)


def p_values(I, var, s, k, alpha):
    """p-values of the conventional and VSCC tests for one hit sequence."""
    luc, ind, du = kupiec(I, alpha), christoffersen_ind(I), duration_test(I)
    vs = vs_tests(I, s, k, alpha)
    return dict(p_kupiec=float(stats.chi2.sf(luc, 1)), p_cc=float(stats.chi2.sf(luc + ind, 2)),
                p_dq=float(stats.chi2.sf(dq_test(I, var, alpha), 6)),
                p_dur=float(stats.chi2.sf(du, 1)) if np.isfinite(du) else None,
                p_vs=float(stats.chi2.sf(vs["LR_VS"], k)), p_vsi=float(stats.chi2.sf(vs["LR_VSI"], k - 1)),
                p_stress=float(vs["p_stress"]), p_trend=float(stats.norm.sf(vs["trend"])),
                x=vs["x"].tolist(), n=vs["n"].tolist())


def all_tests(I, var, s, k, alpha, level=0.05):
    """Reject indicators of the eight tests at nominal size `level` (asymptotic critical values; exact
    binomial for the stress test), plus the raw statistics (_stats, large = reject) and the state counts."""
    luc, ind = kupiec(I, alpha), christoffersen_ind(I)
    dq, du = dq_test(I, var, alpha), duration_test(I)
    v = vs_tests(I, s, k, alpha)
    return {
        "Kupiec": luc > stats.chi2.ppf(1 - level, 1),
        "Chr-CC": luc + ind > stats.chi2.ppf(1 - level, 2),
        "DQ": dq > stats.chi2.ppf(1 - level, 6),
        "Duration": (du > stats.chi2.ppf(1 - level, 1)) if np.isfinite(du) else False,
        "VS-LR": v["LR_VS"] > stats.chi2.ppf(1 - level, k),
        "VS-Ind": v["LR_VSI"] > stats.chi2.ppf(1 - level, k - 1),
        "VS-Stress": v["p_stress"] < level,
        "VS-Trend": v["trend"] > stats.norm.ppf(1 - level),
        "_stats": np.array([luc, luc + ind, dq, du if np.isfinite(du) else 0.0,
                            v["LR_VS"], v["LR_VSI"], -v["p_stress"], v["trend"]]),
        "_x": v["x"], "_n": v["n"],
    }
