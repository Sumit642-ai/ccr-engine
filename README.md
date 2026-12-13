# CCR engine

A Counterparty Credit Risk engine for a BBB-rated Indian corporate (ABC). Simulates INR rates
(Vasicek) and USD/INR (correlated GBM), revalues a swap + FX forward book on every path, and
produces exposure profiles (EE, PFE95, EPE, Effective EPE), CVA with wrong-way risk, and Basel
SA-CCR EAD (CRE52). Shipped as a Streamlit dashboard.

**Live app:** _coming soon_ — replace with the `share.streamlit.io` URL after the first deploy.

![Dashboard screenshot](docs/dashboard.png)

_(Add `docs/dashboard.png` after the first deploy: screenshot of the live app at its default view.)_

## Headline results

At-market book, real-data calibration (r₀ = 5.61 %, b = 5.76 %, a = 0.35, σ = 1.25 %, spot = 92.42),
10,000 paths, main case = netted + collateral:

| Metric | Value |
|---|---|
| Portfolio V today | **−0.40 cr** |
| Peak EE | 1.67 cr |
| Peak PFE 95 % | 5.88 cr |
| EPE (horizon) | 0.96 cr |
| Effective EPE (1 y) | 0.92 cr |
| CVA | **0.163 cr** (= 16.3 lakh) |
| CVA at β = +1 (WWR) | 0.344 cr |
| CS01 | ₹ 5,600 / bp |
| SA-CCR EAD | 8.09 cr |
| 1.4 × Effective EPE | 1.29 cr |

The legacy 7 % book scenario is also included: V today −12.07 cr, CVA near zero because exposure
has flipped to the counterparty (would call for DVA; not implemented).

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
- `scripts/{download_data.py,run_results.py}` — data refresh and CLI pipeline
- `tests/` — pytest tests, 120 total
- `notebooks/` — one per build week, exploratory only
- `data/calibrated_params.json` — committed; the app reads this when the CSVs are missing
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

- Vasicek is fitted to the OECD India 3-month interbank rate as a short-rate proxy, not the full
  yield curve. Mean-reversion speed `a` has a wide standard error (± 0.2 on 15 years of monthly
  data).
- Flat credit curve, no ratings migration. β is a stress dial, not a calibrated WWR correlation.
- Monthly margining; daily margining would cut exposure further.
- No DVA. The legacy 7 % book is deep OTM, so the CVA number nearly vanishes; the loss is on the
  bank's side there.
- One counterparty, one netting set.

## Attribution

Weekly build log in `CLAUDE.md`. Written as an interview portfolio project.
