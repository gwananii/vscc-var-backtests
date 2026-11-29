# Changelog

## 1.0.0 (2026-11-29)

First public release, accompanying the submitted manuscript "Instruments for VaR Backtests: Volatility States
and the Detection of Stress-Period Failures".

- Reproduces every table and figure of the paper and its online appendix with `run_all.py`.
- `report.py` checks twelve of the paper's main claims against a run; `compare_results.py` compares a run
  with `paper_results/` file by file and lists any 5% test decision that changed.
- Bank prices are downloaded from Yahoo Finance on first use instead of being shipped with the repository.
