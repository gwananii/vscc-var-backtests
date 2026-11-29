"""Apply the VSCC tests to your own VaR forecasts.

Replace the simulated returns and the VaR forecasts below with your own, then run:
    python example_quickstart.py
"""
import numpy as np

from backtests import p_values
from common import assign, ewma, thresholds

rng = np.random.default_rng(1)
r = rng.standard_t(5, 2000) * 0.01                    # your daily returns
alpha = 0.01                                          # VaR level
var = np.full(len(r), np.quantile(r[:1000], alpha))   # your VaR forecasts (return quantiles, negative numbers)

v = ewma(r)                                           # predetermined volatility forecast (RiskMetrics, lambda = 0.94)
est, ev = slice(0, 1000), slice(1000, None)           # estimation window and evaluation window
s = assign(v[ev], thresholds(v[est], k=5))            # quintile states, thresholds fixed before evaluation
I = (r[ev] < var[ev]).astype(float)                   # exceptions

for name, p in p_values(I, var[ev], s, k=5, alpha=alpha).items():
    print(f"{name:10s} {p}")
