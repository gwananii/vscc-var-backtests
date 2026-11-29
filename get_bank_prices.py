"""Downloads data/bank_prices.csv from Yahoo Finance (needed by banks.py, bank_disclosed.py and emp_extra.py).

The scripts do this automatically on first use; run this file only to download the prices in advance:
    python get_bank_prices.py
"""
import os
from common import BANK_PRICES, download_bank_prices

if os.path.exists(BANK_PRICES):
    print("data/bank_prices.csv is already present; delete it first to download it again.")
else:
    download_bank_prices()
    print("written", os.path.relpath(BANK_PRICES))
