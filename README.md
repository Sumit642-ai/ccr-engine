# CCR engine

A Counterparty Credit Risk engine for a BBB-rated Indian corporate (ABC). Simulates INR rates
(Hull-White 1-factor, fitted exactly to today's INR zero curve; Vasicek available for comparison)
and USD/INR (correlated GBM), revalues a swap + FX forward book on every path, and produces
exposure profiles (EE, PFE95, EPE, Effective EPE), CVA with wrong-way risk, and Basel SA-CCR EAD
(CRE52). Shipped as a Streamlit dashboard.

**Live app:** _coming soon_ — replace with the `share.streamlit.io` URL after the first deploy.

![Dashboard screenshot](docs/dashboard.png)

_(Add `docs/dashboard.png` after the first deploy: screenshot of the live app at its default view.)_

## Headline results

Hull-White 1-factor fitted to the **CCIL ZCYC** curve for 15-Dec-2026, at-market book, same
calibrated (a = 0.35, σ = 1.25 %) as Vasicek, spot = 92.42, 10,000 paths, netted + collateral:

| Metric | Hull-White (default) | Vasicek (comparison) |
|---|---|---|
| Model 10y par | **7.246 %** (= CCIL) | 5.831 % (−141 bp vs CCIL) |
| Portfolio V today | **−0.35 cr** | −0.39 cr |
| Peak EE | **2.10 cr** | 1.63 cr |
| Peak PFE 95 % | **6.10 cr** | 5.83 cr |
| EPE (horizon) | **1.36 cr** | 0.91 cr |
| CVA | **0.216 cr** (= 21.6 lakh) | 0.154 cr |
| CVA at β = +1 (WWR) | 0.399 cr | 0.332 cr |
| CS01 | ₹ 7,354 / bp | ₹ 5,288 / bp |
| SA-CCR EAD | 8.13 cr | 8.10 cr |
| 1.4 × Effective EPE | 1.48 cr | 1.28 cr |

The legacy 7 % book scenario is also included: V today ≈ −12 cr, CVA near zero because exposure
has flipped to the counterparty (would call for DVA; not implemented).

### Bank book (20 counterparties, ~300 trades — SYNTHETIC)

Upgrade 2 adds a **synthetic multi-counterparty book** under `data/book/` so the engine can be
exercised as a real bank CCR system would see it. Everything about the book is illustrative:
rating → credit-spread tables, sector mix, CSA mix, trade economics are generated reproducibly
by `scripts/generate_book.py --seed 7` and committed to `data/book/*.csv`.

Headline numbers (Hull-White + CCIL, 5,000 paths, seed 42, 20 CPs, 300 trades):

| Slice | n_trades | V today (cr) | peak EE (cr) | EPE (cr) | CVA (cr) | SA-CCR EAD (cr) |
|---|---|---|---|---|---|---|
| **Portfolio total** | 300 | −4.1 | 53.4 | 22.4 | **2.65** | 291.1 |
| By rating: AAA | 46 | −33.3 | 3.8 | 1.2 | 0.04 | 38.1 |
| By rating: AA  | 116 | 23.0 | 9.9 | 3.0 | 0.18 | 89.5 |
| By rating: A   | 34 | 4.4 | 15.7 | 7.0 | 0.69 | 58.7 |
| By rating: BBB | 104 | 1.8 | 24.0 | 11.2 | **1.76** | 104.7 |
| By sector: banks           | 90 | 3.8 | 6.1 | 1.7 | 0.09 | 68.7 |
| By sector: NBFCs           | 69 | 18.4 | 13.9 | 5.3 | 0.52 | 83.0 |
| By sector: large corporates | 122 | −26.8 | 26.0 | 11.9 | 1.61 | 115.6 |
| By sector: mid corporates   | 19 | 0.5 | 7.4 | 3.5 | 0.43 | 23.9 |

CVA by CSA type (same portfolio, same simulation):

| CSA kind | Share of CVA |
|---|---|
| No CSA (6 CPs)                  | **1.64 cr** |
| Threshold (TH 5-10 cr, 9 CPs)   | 0.90 cr |
| Zero-threshold daily VM (5 CPs) | **0.11 cr** |

A zero-threshold daily VM CSA takes a counterparty's CVA down to roughly 7 % of what the same
trades would cost uncollateralised. The 5 banks with daily VM contribute 4 % of the book's CVA
despite holding 30 % of the trades.

**Top-5 CVA contributors** (each one's share of total book CVA): Lyntra Paper (21 %, BBB, no
CSA), Brintax Textiles (18 %, A, no CSA), Rhomul Hotels (13 %, BBB, no CSA), Indrax Pharma (10 %,
BBB, threshold CSA), ABC Steel (9 %, BBB, threshold CSA). **CVA is driven by rating, CSA and
trade direction — in that order**: the two biggest numbers are BBB/A names with no CSA; the next
three carry a CSA but either have a lot of 10y pay-fixed risk (ABC Steel's T3 is a 75 cr 10y swap
on which the bank pays fixed, so the bank's exposure grows when rates rise) or large notional.
No bank makes the top 5 even though banks hold 30 % of the trades, because daily VM wipes out the
exposure. All counterparty names are invented.

### Why Hull-White

Vasicek's calibrated `b` is 5.76 % — a historical long-run average of the Indian 3-month rate.
But the current CCIL curve is upward-sloping: 3M at 5.82 %, 5y at 6.92 %, 10y at 7.19 %. Vasicek
pulls the simulated short rate towards 5.76 %, so its model-implied par rates sit **~115 bp low
at the 5y** and **~141 bp low at the 10y**. Hull-White matches the whole curve by construction,
so new swaps written on today's curve are worth exactly `N · A · spread` at inception; Vasicek's
new swaps are born mispriced. Exposure and CVA on the pay-fixed 10y (T3) rise by roughly 25-50 %
under HW because the rising forward curve means larger expected floating payouts.

## Rate model

The engine supports two short-rate models, picked via the sidebar's "Rate model" radio or via
`config.RATE_MODEL`:

- **Hull-White 1-factor** (default). `dr = (theta(t) - a r) dt + sigma dW`, where `theta(t)` is
  chosen so the model's `P(0, T)` equals today's `P_market(0, T)` at every tenor. We use the
  decomposition `r(t) = x(t) + alpha(t)` with `x` an OU process (`x(0) = 0`), simulated with the
  exact OU transition on the MPOR-union grid, and `alpha(t) = f_M(0, t) + sigma^2/(2 a^2) (1 - e^{-a t})^2`.
  The market curve is a Nelson-Siegel-Svensson fit to typed FBIL/CCIL tenors in `data/inr_curve.json`
  (with a cubic-spline fallback if NSS cannot fit to within 3 bp). Closed-form bond prices use
  `P(t, T) = A(t, T) exp(-B(t, T) r(t))`, with `A, B` the standard HW expressions.
- **Vasicek** (comparison). `dr = a (b - r) dt + sigma dW` with historical `a`, `b`, `sigma` from
  `data/calibrated_params.json`. Vasicek matches `r_0` and a long-run mean, not the full curve, so
  at-par swaps have a small residual value at `t = 0`.

Historical `a` and `sigma` are kept as the default for Hull-White too. A bank would calibrate
`sigma` (and often `a`) to INR swaption vols; these are not freely available, so we flag it in the
code (`src/hull_white.py: sigma_source`) and leave them easy to override.

## Run locally

```powershell
# venv (Python 3.12)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Streamlit dashboard
streamlit run app.py

# Headline CLI pipeline (placeholder vs real at_market vs real legacy)
python scripts\run_results.py

# Dev tasks (tests, notebooks, data refresh)
pip install -r requirements-dev.txt
pytest -q
python scripts\download_data.py
```

At 2,000 paths (the default) a page refresh takes about 1 s; 10,000 paths takes about 5 s. Changing
credit inputs only (spread, LGD, β) re-uses the cached simulation and finishes in about 2 s.

## Layout

- `app.py` — Streamlit dashboard
- `src/engine.py` — `run_simulation` and `compute_metrics` that the app and tests call
- `src/{pricing,simulate,revalue,exposure,cva,saccr,calibrate,config}.py` — the engine
- `src/{curve,hull_white,rate_model}.py` — NSS/cubic zero-curve fit, Hull-White 1-factor, and the
  thin wrapper that lets the pipeline swap between Vasicek and Hull-White
- `scripts/{download_data.py,run_results.py}` — data refresh and CLI pipeline
- `tests/` — pytest tests, 120 total
- `notebooks/` — one per build week, exploratory only
- `data/calibrated_params.json` — committed; the app reads this when the CSVs are missing
- `data/inr_curve.json` — committed NSS fit of today's INR zero curve (Hull-White reads this)
- `.streamlit/config.toml` — dark theme

## Data sources

Real market data lives in `data/` (top level, loaded automatically). Synthetic demo files used to
live in `data/demo/` and are now excluded from the repo.

| File | Source | Series | Description | Range | Downloaded |
|---|---|---|---|---|---|
| `data/india_3m_rate.csv` | FRED (OECD data) | [`INDIR3TIB01STM`](https://fred.stlouisfed.org/series/INDIR3TIB01STM) | India 3-month interbank rate, monthly | 2011-11 to 2026-10 | 2026-12-13 |
| `data/usdinr_daily.csv` | Yahoo Finance via `yfinance` | `USDINR=X` (close) | USD/INR daily close | 2015-01 to 2026-12 | 2026-12-13 |

Both CSVs are git-ignored. **`data/calibrated_params.json` is committed** and holds every calibrated
parameter, its standard error, sample sizes and provenance (series ids, URLs, last observation and
calibration date). The dashboard reads this file when the raw CSVs are missing, so a fresh clone
runs with no download step.

To refresh: re-run `scripts\download_data.py`; the JSON is rewritten atomically.

FRED is public-domain. Yahoo Finance historical data is free for non-commercial research (we do
not redistribute it; only the derived calibrated JSON is committed).

## Deploy to Streamlit Community Cloud

1. **Push to GitHub.** Create a public repo (e.g. `sumitrau/ccr-engine`) and push `main`. Raw CSVs
   under `data/` are git-ignored by design; `data/calibrated_params.json` is committed so the app
   runs on a fresh clone.
2. **Sign in at [share.streamlit.io](https://share.streamlit.io/)** with your GitHub account.
3. **Click "Create app" → "Deploy a public app from GitHub"**, then pick your fork of this repo.
4. **Fill in the deploy form:**
   - Branch: `main`
   - Main file path: `app.py`
   - Click **"Advanced settings"** → Python version: **3.12**
   - Leave the URL as the auto-suggested one or pick a custom slug.
5. **Click Deploy.** First build takes about 2 minutes while Streamlit resolves `requirements.txt`.
   Subsequent reruns on push are faster.
6. **Paste the live URL back into this README** at the top (replace _coming soon_).

The deployed app reads `data/calibrated_params.json` straight from the repo — no secrets or env
vars need setting. `yfinance`, `pytest`, and the notebooks live in `requirements-dev.txt` and are
not installed on Streamlit Cloud.

## Caveats & limitations

- The input INR curve uses a G-sec / 3-month proxy as a stand-in for the MIBOR OIS curve, which is
  the correct discount curve for INR IRS. The structure is the same (replace the CSV); we have not
  typed MIBOR OIS tenors here because FBIL caps intraday use.
- Historical `a` and `sigma` come from the OECD India 3-month interbank rate (FRED series
  INDIR3TIB01STM) — a short-rate proxy with a wide standard error on `a` (± 0.2 on 15 years of
  monthly data). A bank would calibrate `sigma` to INR swaption vols; those are not freely
  available. `src/hull_white.py` exposes both parameters.
- Vasicek, when selected, matches only `r_0` and a long-run mean, so at-par swaps have a small
  residual value at t=0; Hull-White prices them at exactly 0.
- Flat credit curve, no ratings migration. β is a stress dial, not a calibrated WWR correlation.
- Monthly margining; daily margining would cut exposure further.
- No DVA. The legacy 7 % book is deep OTM, so the CVA number nearly vanishes; the loss is on the
  bank's side there.
- One counterparty, one netting set.

## Attribution

Weekly build log in `CLAUDE.md`. Written as an interview portfolio project.
