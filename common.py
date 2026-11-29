"""Settings and helpers shared by the replication scripts.

Importing this module makes this folder the working directory, so every script reads data/ and writes its
results here, whichever folder it is started from.
"""
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
DATA = os.path.join(HERE, "data")

# ---------------------------------------------------------------- settings used throughout the paper
K = 5                                   # volatility states (quintiles)
LAMBDA = 0.94                           # RiskMetrics EWMA decay of the state variable
NU = 5                                  # Student-t degrees of freedom in the simulated designs
TSCALE = np.sqrt((NU - 2) / NU)         # scales a t(NU) draw to unit variance
ALPHAS = (0.01, 0.05)                   # VaR levels
TESTS = ["Kupiec", "Chr-CC", "DQ", "Duration", "VS-LR", "VS-Ind", "VS-Stress", "VS-Trend"]
EMP_MODELS = ["HS-250", "EWMA-N", "GARCH-N", "GARCH-t", "GJR-t", "GJR-skt", "FHS"]
GARCH_FAMILY = ["GARCH-t", "GJR-t", "GJR-skt", "FHS"]
BANKS = ["JPM", "BAC", "C", "GS", "MS", "WFC"]
BANK_FUNDS = ["KBWB", "KBE", "XLF"]

# Simulated data-generating processes: (omega, alpha, gamma, beta) of the GARCH recursion
GARCH_PARAMS = {"garch_t": (0.02, 0.08, 0.0, 0.90), "gjr_t": (0.02, 0.02, 0.12, 0.90)}
SV_PHI, SV_SD = 0.98, 0.2


# ---------------------------------------------------------------- volatility
def ewma(r, lam=LAMBDA):
    """EWMA volatility forecast for every date; sigma_t uses returns up to t - 1 only."""
    s2 = np.empty(len(r))
    s2[0] = np.var(r[:250])
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(s2)


def garch_filter(r, omega, alpha, beta, s2_0, gamma=0.0):
    """GARCH(1,1) or GJR-GARCH(1,1) volatility path, sigma_t from returns up to t - 1."""
    s2 = np.empty(len(r))
    s2[0] = s2_0
    for t in range(1, len(r)):
        s2[t] = omega + (alpha + gamma * (r[t - 1] < 0)) * r[t - 1] ** 2 + beta * s2[t - 1]
    return np.sqrt(s2)


def t_quantile(a, nu):
    """Alpha-quantile of a Student-t with nu degrees of freedom scaled to unit variance."""
    return stats.t.ppf(a, nu) * np.sqrt((nu - 2) / nu)


def t_var(sig, a, nu):
    """VaR of a model with volatility sig and unit-variance Student-t(nu) innovations. (The product is formed
    in this order, rather than as sig * t_quantile(a, nu), so that the paper's results reproduce bit for bit.)"""
    return sig * stats.t.ppf(a, nu) * np.sqrt((nu - 2) / nu)


def simulate(dgp, n, rng, burn=500):
    """Returns r_t and the true sigma_t for n days after a burn-in.
    dgp: 'garch_t' or 'gjr_t' (standardized t(5) innovations) or 'sv' (log-AR(1) volatility, normal)."""
    N = n + burn
    if dgp in GARCH_PARAMS:
        z = rng.standard_t(NU, N) * TSCALE
        om, a, g, b = GARCH_PARAMS[dgp]
        s2 = np.empty(N); r = np.empty(N); s2[0] = 1.0
        for t in range(N):
            if t > 0:
                s2[t] = om + (a + g * (r[t - 1] < 0)) * r[t - 1] ** 2 + b * s2[t - 1]
            r[t] = np.sqrt(s2[t]) * z[t]
    else:
        mu = -0.5 * SV_SD ** 2 / (1 - SV_PHI ** 2)       # makes E[sigma_t^2] = 1
        h = np.empty(N); h[0] = mu
        e = rng.standard_normal(N)
        for t in range(1, N):
            h[t] = mu + SV_PHI * (h[t - 1] - mu) + SV_SD * e[t]
        s2 = np.exp(h)
        r = np.sqrt(s2) * rng.standard_normal(N)
    return r[burn:], np.sqrt(s2[burn:])


def true_quantile(dgp, a):
    """Alpha-quantile of the standardized innovation of a simulated design (the Oracle VaR multiplier)."""
    return stats.t.ppf(a, NU) * TSCALE if dgp in GARCH_PARAMS else stats.norm.ppf(a)


def true_cdf(dgp):
    """Distribution function of the standardized innovation of a simulated design."""
    return (lambda x: stats.t.cdf(x / TSCALE, NU)) if dgp in GARCH_PARAMS else stats.norm.cdf


def hs_var(r, start, end, a, chunk=None):
    """Historical-simulation VaR (250-day window ending t - 1) for t = start, ..., end - 1."""
    win = np.lib.stride_tricks.sliding_window_view(r[start - 250:end - 1], 250)
    if chunk is None:
        return np.quantile(win, a, axis=1)
    return np.concatenate([np.quantile(win[i:i + chunk], a, axis=1) for i in range(0, len(win), chunk)])


# ---------------------------------------------------------------- states
def thresholds(x, k=K):
    """Quantile thresholds splitting x into k equally likely states."""
    return np.quantile(x, np.arange(1, k) / k)


def assign(v, thr):
    """State 0, ..., k - 1 of each value of v given the thresholds."""
    return np.searchsorted(thr, v, side="right")


def rolling_states(sig, W, k=K, window="W"):
    """States for t = W, ..., N - 1 from thresholds over the previous W days ('W'), the previous `window`
    days (an integer), or all past days ('expanding')."""
    s = np.zeros(len(sig), int)
    for t in range(W, len(sig)):
        lo = 0 if window == "expanding" else t - (W if window == "W" else min(window, t))
        s[t] = assign(sig[t], thresholds(sig[lo:t], k))
    return s[W:]


# ---------------------------------------------------------------- efficiency and size adjustment
def noncentrality(delta, H):
    """E[delta h]' E[hh']^{-1} E[delta h], the local noncentrality of instruments H (Theorem 4),
    without the common factor 1 / (alpha (1 - alpha))."""
    m = H.T @ delta / len(delta)
    S = H.T @ H / len(delta)
    return float(m @ np.linalg.solve(S, m))


def size_adjusted(S, O, level=0.05):
    """Rejection rates of the statistics in the columns of S (large = reject) at critical values taken from
    the same statistics under the Oracle model, O, randomized at ties so that every test has size `level`."""
    out = []
    for j in range(S.shape[1]):
        o, s = O[:, j], S[:, j]
        c = np.quantile(o, 1 - level)
        pg, pe = (o > c).mean(), (o == c).mean()
        g = min(max((level - pg) / pe, 0), 1) if pe > 0 else 0
        out.append((s > c).mean() + g * (s == c).mean())
    return out


# ---------------------------------------------------------------- pooled inference over calendar dates
def date_index(date_lists):
    """Sorted union of the dates and a map from date to position."""
    alld = np.array(sorted(set(np.concatenate(date_lists))))
    return alld, {d: i for i, d in enumerate(alld)}


def date_sums(values, dates, didx, D):
    """Sum per-series daily values (dicts keyed by series) over series for each calendar date."""
    g = np.zeros(D)
    for n, v in values.items():
        np.add.at(g, np.array([didx[d] for d in dates[n]]), v)
    return g


def block_indices(D, rng, nboot=2000, block=20):
    """Index arrays of a moving-block bootstrap over D dates (blocks of `block` days)."""
    nb = int(np.ceil(D / block))
    st = rng.integers(0, D - block + 1, size=(nboot, nb))
    return (st[:, :, None] + np.arange(block)[None, None, :]).reshape(nboot, -1)[:, :D]


def pooled_z(g, v_naive, idx):
    """z-statistics for the sum of a date-level score g: naive (independence), clustered by date, and
    moving-block bootstrap (idx from block_indices)."""
    stat, gc = g.sum(), g - g.mean()
    v = {"naive": v_naive, "cluster": (gc ** 2).sum(), "block": gc[idx].sum(axis=1).var()}
    out = {f"z_{k}": float(stat / np.sqrt(x)) for k, x in v.items()}
    out.update({f"p_{k}": float(stats.norm.sf(stat / np.sqrt(x))) for k, x in v.items()})
    out["var_ratio_block"] = float(v["block"] / v_naive)
    return out


# ---------------------------------------------------------------- data
def log_returns(px, kind):
    """Daily log returns in percent; for crypto, days with a zero return (stale prices) are dropped."""
    px = px.sort_index()
    px = px[~px.index.duplicated()]
    r = 100 * np.log(px).diff().dropna()
    r = r[r != 0] if kind == "Crypto" else r
    return r[np.isfinite(r)]


BANK_PRICES = os.path.join(DATA, "bank_prices.csv")
BANK_SAMPLE = ("2000-01-01", "2026-11-26")   # Yahoo Finance sample used in the paper (end date exclusive)


def download_bank_prices():
    """Downloads the bank and bank-fund prices from Yahoo Finance into data/bank_prices.csv.
    Yahoo's terms do not allow the prices to be redistributed, so the public repository does not include
    the file; it is downloaded once, on first use, with the settings used for the paper."""
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("data/bank_prices.csv is missing. Install yfinance (pip install yfinance) and run "
                          "again: the bank prices are then downloaded from Yahoo Finance.") from None
    print("    downloading bank prices from Yahoo Finance (once) ...")
    px = yf.download(BANKS + BANK_FUNDS, start=BANK_SAMPLE[0], end=BANK_SAMPLE[1], auto_adjust=True,
                     progress=False)
    if px is None or px.empty:
        raise RuntimeError("Yahoo Finance returned no data; check the internet connection and try again.")
    px.to_csv(BANK_PRICES)
    return BANK_PRICES


def load_bank_prices():
    """Adjusted closes of the six banks and three bank-sector funds (data/bank_prices.csv, from yfinance)."""
    if not os.path.exists(BANK_PRICES):
        download_bank_prices()
    raw = pd.read_csv(BANK_PRICES, header=[0, 1], index_col=0)
    raw = raw.iloc[1:] if not str(raw.index[0])[:2].isdigit() else raw
    raw.index = pd.to_datetime(raw.index)
    return raw["Close"].astype(float)


def safe_name(name):
    """File name of a series' results."""
    return name.replace("/", "-").replace(" ", "_").replace("&", "and")


# ---------------------------------------------------------------- progress messages
def progress(rep, nrep, t0):
    """Prints progress about twenty times during a long loop."""
    if rep and rep % max(1, nrep // 20) == 0:
        el = time.time() - t0
        print(f"      {rep}/{nrep} replications, {el / 60:.1f} min elapsed, "
              f"about {el / rep * (nrep - rep) / 60:.0f} min left", flush=True)
