"""Proposition 2 (direction of the tilt): the sign of D = Cov(h, h^S) - Cov(h^M, h^S) when the model and the
state variable are EWMA filters of a Gaussian AR(1) log variance h.

D > 0 means that exceptions rise with the volatility state. The script checks the closed forms for parts 1
and 2 and locates the single sign change in the model's decay lambda_M.

writes res_prop2.json
"""
import json

import numpy as np

import common  # noqa: F401  (sets the working folder)

RHO, V, J = 0.98, 1.0, 4000                       # AR(1) persistence and variance; filter length
j = np.arange(1, J + 1)


def weights(lam):
    """EWMA filter weights on h_{t-1}, ..., h_{t-J}."""
    return (1 - lam) * lam ** (j - 1)


R = V * RHO ** np.abs(j[:, None] - j[None, :])   # Cov(h_{t-i}, h_{t-j})
rvec = V * RHO ** j                               # Cov(h_t, h_{t-j})


def D(lm, ls):
    """D for model decay lm and state decay ls."""
    wm, ws = weights(lm), weights(ls)
    return ws @ rvec - wm @ R @ ws


out = {}
for ls in (0.90, 0.94, 0.97):
    grid = np.round(np.arange(0.50, 0.9951, 0.005), 3)
    d = np.array([D(lm, ls) for lm in grid])
    changes = np.where(np.diff(np.sign(d)) != 0)[0]
    out[str(ls)] = {"sign_changes": int(len(changes)),
                    "between": [float(grid[changes[0]]), float(grid[changes[0] + 1])] if len(changes) else None}
    # part 1 closed form
    cf1 = -V * (1 - ls) * (1 - RHO) / ((1 - ls * RHO) * (1 + ls))
    out[str(ls)]["part1_numeric"], out[str(ls)]["part1_closed"] = float(D(ls, ls)), float(cf1)
    # part 2 closed form (model does not react)
    out[str(ls)]["part2_closed"] = float(V * (1 - ls) * RHO / (1 - ls * RHO))
    out[str(ls)]["part2_efficiency"] = float((1 - ls ** 2) * RHO ** 2 / (1 - ls ** 2 * RHO ** 2))
print(json.dumps(out, indent=1))
json.dump(out, open("res_prop2.json", "w"), indent=1)
