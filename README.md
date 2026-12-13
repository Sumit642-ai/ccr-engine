# CCR Engine

A Counterparty Credit Risk engine in Python. It simulates INR rates (Vasicek) and USD/INR
(GBM), revalues a derivatives portfolio on every path and date, then produces exposure
profiles (EE, PFE95, EPE, Effective EPE), CVA (with wrong-way risk), and Basel SA-CCR
(CRE52). The target counterparty is a BBB-rated Indian corporate, ABC.

## Results (at_market book, real-data calibration)

Headline numbers from `scripts/run_results.py`, netted + collateral case, in crore:

| Metric | Value |
|---|---|
| Portfolio V today | −0.40 |
| Peak EE | 1.67 |
| Peak PFE95 | 5.88 |
| EPE | 0.96 |
| Effective EPE (1y) | 0.92 |
| CVA | 0.163 |
| CVA at β = 1 (WWR) | 0.344 |
| CS01 (cr / bp) | 0.00056 |
| SA-CCR EAD | 8.09 |
| 1.4 × Effective EPE | 1.29 |

Today's Vasicek par rates (r0 = 5.61%, b = 5.76%, a = 0.35, σ = 1.25%): 3y 5.74%,
5y 5.75%, 10y 5.76%. The at_market book re-strikes T1 to par − 12 bp, T2 to par + 8 bp
and T3 to par + 18 bp, so V today is close to zero (−0.40 cr).

## Legacy book after rate cuts

The pre-rate-cut book is kept as the scenario `legacy_7pct_book`: T1 pays 7.0%, T2
receives 7.2%, T3 pays 7.3%. Today the market is at 5.6–5.8%, so:

- **V today = −12.07 cr.** The bank pays 7.0% on 100 cr for 5y (T1) and 7.3% on 75 cr
  for 10y (T3) when the market pays 5.75%. PVC01 × 140 bp × duration gets you most of
  the way there; the FX forwards are small.
- **CVA (netted + collateral) = 0.009 cr, about 95% below the at_market book.** Exposure
  is `max(V_net, 0)`, so the bank gets no CVA when it owes the counterparty money. The
  loss has flipped to the counterparty's side; what this book carries, from the bank's
  view, is **DVA** (debt valuation adjustment), the credit value of our own default risk.
  The engine does not compute DVA yet.
- **SA-CCR EAD = 3.17 cr, 59% below the at_market book.** Add-on is almost unchanged
  (it is 0.5% × notional × duration, insensitive to the market). The multiplier falls
  to 0.3785 (hand-checked: 0.05 + 0.95 × exp(−12.07 / (2 × 0.95 × 5.98))), and
  unmargined RC is 0 because V < 0. Note: an earlier draft said the multiplier was
  ~0.19; that was a mistake. The formula and the code give 0.3785.

## Running

```powershell
# Create and activate venv, then install
D:\ccr-engine\venv\Scripts\python.exe -m pip install -r requirements.txt

# Download real market data (once)
.\venv\Scripts\python.exe scripts\download_data.py

# Run the full pipeline: placeholder vs calibrated
.\venv\Scripts\python.exe scripts\run_results.py

# Tests
.\venv\Scripts\python.exe -m pytest -q
```

Toggle in [src/config.py](src/config.py):
- `USE_CALIBRATED`: load the real-data parameters (default False, placeholders).
- `R0_OVERRIDE`: today's 91-day T-bill yield, typed by hand. The FRED series stops in
  October 2026 at 5.61%.
- `BOOK_SCENARIO`: `"at_market"` (default; swap fixed rates = today's Vasicek par rate
  plus `SPREAD_OVER_PAR`) or `"legacy_7pct_book"` (the pre-rate-cut 7.0% / 7.2% / 7.3%).

## Layout
- `src/config.py` — trades, market, counterparty, CSA, simulation config
- `src/pricing.py` — closed-form swap and FX forward pricing (flat curve)
- `src/simulate.py` — Vasicek + correlated GBM, union grid with MPOR lookbacks
- `src/revalue.py` — grid revaluation with the Vasicek bond price
- `src/exposure.py` — netting, CSA collateral, EE / PFE95 / EPE / Effective EPE
- `src/cva.py` — hazard rate, CVA by year, CS01, wrong-way risk
- `src/saccr.py` — Basel SA-CCR (CRE52) EAD
- `src/calibrate.py` — Vasicek + FX vol + correlation calibrated from CSVs
- `tests/` — pytest tests, 104 as of Week 8
- `notebooks/` — one per week, exploratory
- `scripts/` — `download_data.py`, `run_results.py`

## Data sources

Real market data lives in `data/` (top level, loaded automatically). Synthetic demo
files live in `data/demo/` and are **ignored** by the loader; real and demo data never
mix.

| File | Source | Series | Description | Range | Rows | Downloaded |
|---|---|---|---|---|---|---|
| `data/india_3m_rate.csv` | FRED (OECD data) | [`INDIR3TIB01STM`](https://fred.stlouisfed.org/series/INDIR3TIB01STM) | India 3-month interbank rate, monthly, % per year | 2011-11 to 2026-10 | 180 | 2026-12-13 |
| `data/usdinr_daily.csv` | Yahoo Finance via `yfinance` | `USDINR=X` (close) | USD/INR daily close | 2015-01-02 to 2026-12-13 | 3,110 | 2026-12-13 |

**Why the 3-month interbank rate and not the 91-day T-bill.** FRED carries a long OECD
series of India's 3-month interbank rate, which is a standard short-rate proxy. RBI's
91-day T-bill cut-off yield is closer to the swaps' discounting rate but is not on
FRED. The interbank series tracks the T-bill closely in level and in volatility, so it
is used as a proxy for calibrating `a`, `b` and `sigma`. For today's starting rate `r0`,
set `R0_OVERRIDE` in `src/config.py` to the latest RBI 91-day T-bill cut-off yield (a
decimal, e.g. `0.0561` for 5.61%). The FRED series runs only to October 2026.

**Terms.** FRED data is free to use. Yahoo Finance historical data is free to use for
non-commercial research (we are not redistributing it).

To refresh, delete the two CSVs and re-run `scripts\download_data.py`.
