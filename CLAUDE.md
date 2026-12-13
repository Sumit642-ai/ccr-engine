# CCR Engine — project context

## Goal
A Counterparty Credit Risk (CCR) engine in Python: simulate rates and FX, revalue a
derivatives portfolio, compute EE / PFE95 / EPE, CVA (with wrong-way risk), Basel SA-CCR,
and show it all in a Streamlit dashboard. This is a portfolio project for finance/risk
job interviews, so clarity and correctness matter more than cleverness.

## Environment
- Windows, PowerShell, everything on D:\ drive
- Python venv at D:\ccr-engine\venv (always use it)
- Libraries: numpy, pandas, scipy, matplotlib, plotly, streamlit, pytest

## Structure
- src/config.py      all inputs (trades, market data, counterparty, CSA) in one place
- src/pricing.py     swap and FX forward pricing
- src/simulate.py    Vasicek rates + GBM FX, correlated
- src/revalue.py     values on every path and date (paths x dates x trades)
- src/exposure.py    netting, collateral, EE, PFE95, EPE
- src/cva.py         hazard rates, CVA, wrong-way risk
- src/saccr.py       Basel SA-CCR (CRE52)
- app.py             Streamlit dashboard
- tests/             pytest tests
- notebooks/         exploration only

## Portfolio (bank's point of view)
- T1: INR IRS, notional 100 cr, 5y, bank pays fixed 7.0%, semi-annual
- T2: INR IRS, notional 50 cr, 3y, bank receives fixed 7.2%, semi-annual
- T3: INR IRS, notional 75 cr, 10y, bank pays fixed 7.3%, semi-annual
- T4: USD/INR forward, USD 10 mn, 1y, bank buys USD
- T5: USD/INR forward, USD 5 mn, 2y, bank sells USD
- Counterparty: BBB, credit spread 250 bp, recovery 40% (LGD 60%)
- CSA: threshold 5 cr, MTA 1 cr, MPOR 10 business days

## Coding rules
- Vectorised NumPy, no Python loops over paths
- Every function has a docstring explaining the FINANCE in plain English
- Type hints everywhere; amounts in rupees internally, print in crore
- Every new function gets a pytest test
- Keep code simple and readable: I must be able to explain every line in an interview
- After writing code, explain what you did in simple English and list any assumptions