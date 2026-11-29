# Volatility-state conditional coverage (VSCC) tests for VaR backtests

Replication code and data for

> Gwanani, I., Dhliwayo, L., Nadarajah, S. and Makurumidze, S. (2026). *Instruments for VaR Backtests:
> Volatility States and the Detection of Stress-Period Failures.* Manuscript submitted for publication.

The paper asks which conditioning information a Value-at-Risk coverage backtest should use. It shows that
tests on volatility states approximate the optimal instrument when VaR errors move with the volatility level,
and that GARCH-type models often pass Kupiec's and Christoffersen's tests yet under-cover in high-volatility
states. This repository reproduces every table and figure in the paper and its online appendix, and provides
the tests for use on your own VaR forecasts.

## Contents

| Path | What it is |
|---|---|
| `backtests.py` | The test statistics: Kupiec, Christoffersen, DQ (standard and enriched), Weibull duration, the four VSCC tests and binomial Monte Carlo critical values |
| `common.py` | Shared settings and helpers: data loading, volatility filters, simulated designs, state thresholds, pooled inference |
| `run_all.py` | Runs the whole replication in order, with restart support |
| `report.py`, `show_results.py`, `compare_results.py` | Check the paper's claims, display the tables and figures, compare a run with the paper |
| `replicate.ipynb` | Notebook that runs the replication end to end |
| `example_quickstart.py` | The VSCC tests applied to your own returns and VaR forecasts |
| `get_bank_prices.py` | Downloads the bank prices from Yahoo Finance (see [Data](#data)) |
| Other `.py` files | One script per group of results (table below) |
| `data/` | Input data and their sources ([data/README.md](data/README.md)) |
| `paper_results/` | The results reported in the paper, as `.json`/`.npz` files and figures |

## Requirements

Python 3.10 or later with numpy, scipy, pandas, arch, statsmodels, matplotlib and yfinance:

    pip install -r requirements.txt

The paper's results were produced with Python 3.12 and the versions in `requirements-exact.txt`
(numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, arch 9.0.0, statsmodels 0.15.0). With other versions the
simulation results are unchanged, but the GARCH fits in the empirical scripts can stop at slightly different
optima: p-values then move in the third decimal and a few tests with p close to 0.05 change decision. To
reproduce the paper's numbers exactly:

    pip install -r requirements-exact.txt

or, with conda, `conda env create -f environment.yml` and `conda activate vscc`.

## Quick start: use the tests on your own VaR forecasts

```python
import numpy as np
from backtests import p_values
from common import assign, ewma, thresholds

# r: daily returns; var: VaR forecasts (return quantiles, negative numbers); alpha: VaR level
v = ewma(r)                                    # predetermined volatility forecast (RiskMetrics, lambda = 0.94)
est, ev = slice(0, 1000), slice(1000, None)    # estimation window and evaluation window
s = assign(v[ev], thresholds(v[est], k=5))     # quintile states, thresholds fixed before evaluation
I = (r[ev] < var[ev]).astype(float)            # exceptions
p_values(I, var[ev], s, k=5, alpha=alpha)
```

`p_values` returns the p-values of Kupiec's, Christoffersen's, the DQ and the duration tests, and of the four
VSCC tests (omnibus `p_vs`, state independence `p_vsi`, stress state `p_stress`, monotone trend `p_trend`), with
the exception counts `x` and day counts `n` in each state. The thresholds must be fixed before the evaluation
period (paper, Section 2.2). `example_quickstart.py` is a runnable version.

## Reproduce the paper

From this folder:

    python run_all.py --quick     # check that everything works (a few minutes, few Monte Carlo replications)
    python run_all.py             # full replication as in the paper (about 2 hours)

In Jupyter use `%run run_all.py --quick`, or open `replicate.ipynb` and run its cells in order.

- Each step's results are saved as soon as it finishes. Running `run_all.py` again skips the steps that
  already finished with the same settings, so a run can be stopped and restarted at any time. Add `--rerun` to
  run everything again.
- `--only theory`, `--only simulation`, `--only estrisk` or `--only empirical` runs one part.
- The quick run writes into `quick_run/`; the full run writes into this folder. Neither touches
  `paper_results/`.
- The bank prices are downloaded from Yahoo Finance the first time they are needed, so the empirical part
  needs an internet connection once.

Then check and display the results:

```python
from report import report
report(".")                 # checks twelve of the paper's claims, then shows every table and figure

from compare_results import compare, decisions
compare(".")                # file-by-file comparison with paper_results/
decisions(".")              # every 5% test decision that differs from the paper's
```

Use `"quick_run"` instead of `"."` for the quick run, and `"paper_results"` to see the paper's own results
without computing anything.

### Expected agreement with the paper

- Theory and simulation scripts are seeded and reproduce `paper_results/` exactly.
- Empirical scripts reproduce it exactly with the versions in `requirements-exact.txt`. With other versions,
  p-values can differ in the third decimal (see [Requirements](#requirements)).
- The bank prices are downloaded rather than shipped. Yahoo Finance rescales past adjusted prices after new
  dividends; this does not change log returns, but a revision of Yahoo's history could change the bank results
  slightly.

### Scripts and the results they produce

Table numbers are those of the manuscript; S-tables are in the online appendix.

| Script | Produces |
|---|---|
| `sim_local.py` | Table S11, Figure 1 and Proposition A.1 (20,000 replications per cell) |
| `prop2.py` | Proposition 2: closed forms and the numerical sign change |
| `instr_eff.py` | Table 3 (300,000 simulated days per design), including the enriched DQ column |
| `discretize.py` | Tables S15 and S16: states against continuous instruments |
| `sim_mc.py DGP NREP SEED pre/full` | Table 1 and Tables S12, S13 and S17 (GARCH-t, GJR-GARCH-t and stochastic-volatility designs, 1,000 replications each); with `pre`, also the enriched DQ statistics for Table S21 |
| `sizeadj.py` | Table 2 and Table S21 (size-adjusted power) |
| `failure_sims.py NREP` | Table S18: jumps and a variance break (300 replications) |
| `sim_estrisk.py NREP SEED` | Table S14 (400 replications; seeds 11 and 12) |
| `empirical.py all` | Table 4 and Tables S1 to S3 (18 series, seven VaR models) |
| `panel_econ.py` | Table 5, Tables S4, S5 and S25, and the intervals in Figure 2 |
| `state_compare.py` | Table S23 (five state variables) |
| `portfolio.py` | Table S6 (diversified portfolios) |
| `banks.py` | Table 6 and Tables S7 and S8 (six bank stocks and three bank-sector funds) |
| `bank_disclosed.py` | Tables S9 and S10: banks' disclosed VaR exceptions against the volatility state |
| `emp_extra.py` | Tables S22 and S24: enriched DQ tests in the data and sensitivity to the state definition |
| `make_figures.py` | Figures 1, 2 and S1 |

## Data

All data are public. Details, column descriptions and licences are in [data/README.md](data/README.md).

- Equity indices, Bitcoin and Ether: the qrmdata R package (Hofert, Hornik and McNeil), saved unchanged as CSV.
- Exchange rates: Federal Reserve H.10 daily rates.
- S&P 500 and NASDAQ Composite: shipped with the arch package.
- VIX daily close.
- VaR exceptions disclosed in five US banks' 10-K filings, 2006-2025.
- Bank stocks and bank-sector funds (JPM, BAC, C, GS, MS, WFC, XLF, KBE, KBWB): **not included**, because
  Yahoo Finance's terms do not allow redistribution. They are downloaded automatically on first use with the
  settings used in the paper (adjusted closes, 3 January 2000 to 25 November 2026), or in advance with
  `python get_bank_prices.py`.

## Citation

If you use this code, please cite the paper (and, for the code itself, the archived release; see
`CITATION.cff`). GitHub's "Cite this repository" button gives both in APA and BibTeX.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The data files keep the licences of their
sources, listed in [data/README.md](data/README.md).

## Contact

Isaac Gwanani, Department of Mathematics and Computational Science, University of Zimbabwe,
gwananii@gmail.com. Please report problems on the [Issues page](https://github.com/gwananii/vscc-var-backtests/issues).
