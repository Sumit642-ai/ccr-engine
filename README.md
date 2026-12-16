# CCR engine

[![tests](https://github.com/Sumit642-ai/ccr-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/Sumit642-ai/ccr-engine/actions/workflows/tests.yml)

A Counterparty Credit Risk engine for a BBB-rated Indian corporate (ABC Steel) and a 20-CP
synthetic bank book. Simulates INR rates (Hull-White 1-factor, fitted exactly to today's
CCIL ZCYC; Vasicek retained for comparison) and USD/INR (correlated GBM), revalues a swap
+ FX forward book on every path, and produces exposure profiles (EE, PFE95, EPE, Effective
EPE), CVA (independent, β-dial WWR, **CIR++ stochastic-intensity WWR** since Upgrade 6),
Basel SA-CCR EAD (CRE52), and BA-CVA / SA-CVA capital (MAR50). Shipped as a Streamlit
dashboard.

- **Live app:** _coming soon_ (replace with the Streamlit Community Cloud URL after deploy).
- **Model document:** [`docs/model_document.pdf`](docs/model_document.pdf) (also as
  [Markdown](docs/model_document.md)) — 12-page methodology, testing, limitations, and
  Basel references.
- **Architecture:**
  ```mermaid
  flowchart LR
      D[data/\nCCIL, FRED, Yahoo] --> C[src/calibrate.py]
      C --> P[config / SimulationConfig]
      P --> S[simulate_all\nVasicek / HW + GBM]
      S --> R[revalue_portfolio\nswap + FX fwd]
      R --> E[exposure.py\nnetting + CSA + MPOR]
      E --> V1[cva.py\nindependent + β-dial WWR]
      E --> V2[credit_model.py\nCIR++ WWR]
      E --> X[saccr.py\nCRE52]
      V1 --> K[cva_capital.py\nBA-CVA / SA-CVA]
      X --> K
      E --> B[portfolio.py\n20-CP engine]
      B --> A[app.py\nStreamlit]
      V1 --> A
      V2 --> A
      X --> A
      K --> A
  ```
- **Screenshots** (fill after deploy): place PNGs under `docs/` — `overview.png`,
  `single_cp.png`, `bank_book.png`, `cva_capital.png`.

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

### Model validation (Upgrade 4)

`src/backtest.py` runs a **rolling, no-look-ahead backtest** of the two risk-factor models
(Vasicek rates, GBM USD/INR) across horizons 1 / 3 / 6 / 12 months. At every monthly test
date the model is re-calibrated using only data up to that date; the closed-form conditional
distribution is formed; the PIT of the realised value is recorded; and breaches are counted at
the full **Basel ladder — 95 % / 97.5 % / 99 %**. Metrics: **Kupiec POF** breach test at each
level, **Cramér-von Mises** uniformity of PITs, a three-zone **traffic light** on the Kupiec
p-value. We always use the non-overlapping subsample for the primary p-value (every h-th test
date — unbiased); overlap stats are shown alongside for context.

**Wording note.** On a short sample, a green light is *not rejected*, not *pass* — on n = 10
observations the test cannot distinguish a correctly-sized band from one twice as wide. We
tag such cells "not rejected (low power)" explicitly.

**Level 1 (risk factors), 2015-01 → 2026-10 rolling, non-overlap:**

| Factor | h | n | Breach 95 % | Breach 97.5 % | Breach 99 % | Lights (95/97.5/99) | Verdict |
|---|---|---|---|---|---|---|---|
| INR rate (Vasicek) | 1m | 141 | 1.4 % | 0.7 % | 0.7 % | 🟡 / 🟢 / 🟢 | flagged (95 %) |
| INR rate (Vasicek) | 3m |  47 | 2.1 % | 0.0 % | 0.0 % | 🟢 / 🟢 / 🟢 | not rejected |
| INR rate (Vasicek) | 6m |  23 | 4.3 % | 0.0 % | 0.0 % | 🟢 / 🟢 / 🟢 | not rejected (low power) |
| INR rate (Vasicek) | 12m | 11 | 9.1 % | 9.1 % | 0.0 % | 🟢 / 🟢 / 🟢 | not rejected (low power) |
| USD/INR (GBM) | 1m | 121 | 3.3 % | 3.3 % | 1.7 % | 🟢 / 🟢 / 🟢 | not rejected |
| USD/INR (GBM) | 3m |  40 | 7.5 % | 2.5 % | 0.0 % | 🟢 / 🟢 / 🟢 | not rejected |
| USD/INR (GBM) | 6m |  20 | 5.0 % | 0.0 % | 0.0 % | 🟢 / 🟢 / 🟢 | not rejected (low power) |
| USD/INR (GBM) | 12m | 10 | 0.0 % | 0.0 % | 0.0 % | 🟢 / 🟢 / 🟢 | not rejected (low power) |

**Level 2 (ABC Steel static portfolio, flat-r Vasicek, n_sims = 400), 2016-01 →:**

| h | n | Breach 95 % | Breach 97.5 % | Breach 99 % | Kupiec p (99 %) | Verdict |
|---|---|---|---|---|---|---|
| 3m  | 43 | 7.0 % | 4.7 % | 4.7 % | 0.080 | flagged at 99 % (amber) |
| 6m  | 21 | 4.8 % | 4.8 % | 0.0 % | 0.52  | not rejected (low power) |
| 12m | 10 | 10.0 % | 10.0 % | 0.0 % | 0.65  | not rejected (low power) |

**On simulated Student-t(5) data** (same variance, fatter tails) the backtest tilts the ladder
exactly as the theory predicts: 95 % breaches **fall** (OLS inflates sigma, band gets too wide
on average) while 99 % breaches **rise** above 1 % (tails are still thin relative to t5). The
test `test_fat_tails_tilt_the_basel_ladder` asserts this tilt.

**What this says — in plain English.**

- **Rate 1m amber at 95 %, green at 97.5 % and 99 %.** Only 1.4 % breaches at 95 % against an
  expected 5 %, and the CvM test strongly rejects uniformity (p ≈ 0): PITs pile up in the
  middle. OLS absorbs rare large moves (demonetisation Nov 2016, COVID Mar 2020) into a single
  `sigma`, so the forecast band is too wide in quiet months and still narrow in loud ones. A
  validator would recommend a **GARCH** vol or a **jump-diffusion** short rate.
- **Rate 3m shows the same pattern more weakly.** Breaches below expected at every level.
- **Rate 6m / 12m "not rejected (low power)".** With n = 23 / 11 non-overlap observations, a
  wide range of models survives this test. A validator would ask for pre-2011 rate data.
- **USD/INR 1m-3m not rejected across the ladder.** Realised breach rates sit between 1.7 %
  and 7.5 %, close to each level's expected value. CvM is a touch weak at 1m, suggesting a
  small positive bias in realised vs CIP-implied drift (persistent INR depreciation), not a
  variance misfit.
- **FX 6m / 12m low power.** Not disproved; not confirmed.
- **L2 portfolio amber at 99 % / 3m.** Two breach-levels of realised portfolio PnL over
  rolling 3-month windows sit at ~5 % against an expected 1 %, which the Kupiec test catches
  at p = 0.08. The source is the thin tail of the short-rate forecast at 3m carrying through
  the 10y pay-fixed swap (T3) into portfolio value. At 6m and 12m the sample is too small to
  conclude.

**What the model passes, where it fails, who it hurts.** The engine is used for EE / PFE / CVA
at exposure horizons of ~1 y; those forecasts live or die on the 6-12m tail of the factor
models, not the 1m. The backtest is reassuring there (within the limits of the short sample).
The 1m amber light is a **model-validation finding**, not a trading-day failure of the engine
itself — it would matter for a short-horizon one-day VaR but has little impact on the credit
exposure numbers this project produces.

**Known limitations (validator checklist).**

- **Vasicek, not Hull-White, is what gets backtested.** The engine runs Hull-White in
  production; Hull-White shares a and sigma with Vasicek but fits theta(t) to today's CCIL
  curve. This backtest validates the model's **DISPERSION** (a, sigma) but not the
  **curve-driven MEAN** under HW, because we do not have historical CCIL zero curves archived
  in this repo. A full HW backtest needs daily or monthly snapshots of the CCIL ZCYC (G-sec
  yields at every tenor).
- **FRED series is a monthly AVERAGE, not month-end.** `INDIR3TIB01STM` publishes the simple
  average of daily 3-month interbank rates within each calendar month, labelled with that
  month's first day. We align it to month-ends in the loop for convenience; the small timing
  mismatch adds a few basis points of noise at the 1m horizon and essentially none at 6m / 12m.
- **FX drift under GBM is `r_INR − r_USD` (CIP).** The realised USD/INR has a modest
  INR-depreciation premium above CIP; PITs skew above 0.5.
- **L2 portfolio uses a flat-rate Vasicek curve** at the sampled short rate. Term-structure
  mis-specification folds into the model residual, so the L2 test under-states curve-shape
  errors (none of which this project's 1-factor model could catch anyway).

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

## CVA risk & capital (Upgrade 5)

CVA sensitivities and Basel CVA capital, implemented from MAR50.

**Sensitivities** (`src/sensitivities.py`, bump-and-reprice with common random numbers):
- **IR delta by tenor bucket** (1y, 2y, 5y, 10y) — tent-shaped 1 bp shift of the CCIL zero
  curve, rebuild Hull-White, re-simulate on the SAME Brownian shocks, reprice every trade,
  diff the CVA. The sum of bucket deltas sits inside a loose band around a 1 bp parallel shift
  (locked in by `test_sum_of_bucket_deltas_is_close_to_parallel_shift`).
- **FX delta** — CVA change for a +1% USD/INR move, same CRN shocks, rates untouched.
- **Credit-spread delta by tenor** (0.5, 1, 3, 5, 10y) — tent shift of the piecewise-flat
  hazard rate. Exposure does not depend on the spread, so no re-simulation is needed.

**Capital** (`src/cva_capital.py`, both MAR50 methods side by side; values corrected in v1.5.1
against the official BCBS text with the July 2020 targeted revisions):
- **BA-CVA reduced** (MAR50.14):
  `SCVA_c = (1/α) · RW_c · Σ_NS (M_NS · EAD_NS · DF_NS)`, α=1.4, DF=(1−exp(−0.05M))/(0.05M),
  EAD from SA-CCR, M floored at 1y and capped at 5y.
  `K_reduced = sqrt((ρ · Σ SCVA_c)² + (1 − ρ²) · Σ SCVA_c²)`, ρ=0.5.
  **Capital = DS · K_reduced**, DS = 0.65 (MAR50.14).
- **SA-CVA delta-only** (MAR50.17 onwards, 2020 revisions). `WS = RW · s`, aggregated within
  bucket (ρ_kl), across buckets (γ_bc), across risk classes.
  `K_CVA = m_CVA · sqrt(K_IR² + K_FX² + K_CS²)`, **m_CVA = 1.0** (2020 revision).
  **2020 targeted-revision risk weights**: IR tenor RWs cut by 30 % (1.11 %, 0.93 %, 0.74 %,
  0.74 %, 0.74 %); FX RW cut by 50 % (5.5 % per pair). INR treated as a specified currency
  via the home-currency footnote.

**Headline capital numbers at n_paths=3000, seed=3** (CRN; reproduce with
`python -m scripts.capital_snapshot --n-paths 3000`):

| Capital | Crore |
|---|---|
| BA-CVA reduced (DS × K_reduced) | 10.20 |
|   pre-DS K_reduced | 15.69 |
| SA-CVA K_CVA | 1.64 |
|   of which IR | 1.56 |
|   of which FX | 0.02 |
|   of which CS | 0.48 |

SA-CVA is lower than in v1.5 because the IR tenor RWs were cut by 30 %, the FX RW by 50 %
and m_CVA was lowered from 1.25 to 1.0 (all 2020 targeted revisions).

**MC standard error at n_paths=3000, three seeds (3, 11, 42), CRN — MEASURED**
(reproduce with `python -m scripts.capital_snapshot --n-paths 3000`):

| Tenor | IR delta mean (cr/bp) | MC SE | SE / \|mean\| |
|---|---|---|---|
| 1y | +0.00044 | 0.00002 | 5.4 % |
| 2y | −0.00584 | 0.00012 | 2.1 % |
| 5y | −0.00960 | 0.00009 | 0.9 % |
| 10y | +0.03335 | 0.00031 | 0.9 % |

The dominant 10y bucket is measured to under 1 % relative accuracy with CRN at 3000 paths;
the small-mean 1y bucket is still ~5 % because its signal is near zero. FX delta book-wide:
+0.00464 ± 0.00059 cr/+1 %. Credit-spread ladder is very tight at every bucket (all under
2 % relative SE). SE scales as 1/√N with CRN, so a 5000-path run would push the 10y
relative SE to ~0.7 %. The 3000-path snapshot completes in ~30 min on a laptop; the 5000-path
option (`--n-paths 5000`) also exists and takes ~50 min.

**Hedge views** (both shown on the app page and printed by `capital_snapshot`). Names are the
cosmetic-fix from v1.5.2 so the NAME matches the sector (banks end in "Bank", NBFCs in
"Finance", corporates have company-style names):

- **Economic hedge (top 5 by CS01)** — reflects the actual exposure profile and the
  collateral the bank holds. On the synthetic book: **CP17 Vexora Finance (NBFC A, no CSA),
  CP14 Zephyra Trading (BBB, no CSA), CP20 Brintax Textiles (BBB, no CSA), CP09 Himbra Autos
  (AA, no CSA), CP16 Trenbar Holdings (BBB, threshold CSA)**. Buy CDS on these names and
  pay-fix at the top-|delta| IR tenor (10y).
- **Capital hedge (top 5 by SCVA)** — reflects the BA-CVA SA-CCR EAD and the sector × rating
  RW table. On the synthetic book: **CP17 Vexora Finance, CP04 Zylphon Bank (bank AA),
  CP18 Indrax Pharma (bank AA), CP19 Plixor Agro (NBFC AA), CP14 Zephyra Trading**.
- **Why they differ**: banks and NBFCs carry a 5 % BA-CVA RW vs 3 % for corporates, so three
  bank/NBFC AA names (CP04/18/19) climb the capital table without being in the CS01 top.
  Conversely CP20 and CP09 have real exposure (CS01) but modest SA-CCR EAD and lower RW, so
  they drop off the capital ranking. SA-CCR EAD also floors replacement cost at
  `threshold + MTA` and uses an additive PFE formula (not the simulated EE), so collateralised
  CPs can look larger under SA-CCR than under the model.

**Hedge sizing**. The **pay-fixed** INR swap notional that offsets the top IR bucket, reported
both in `capital_snapshot` and the app's "Economic hedge" panel.

Direction: a positive CVA IR delta means CVA (a loss) rises when rates rise, so the hedge
must GAIN when rates rise — that is a pay-fixed swap. Receive-fixed would compound the loss,
not offset it.

Sizing: `N = |delta| / (1 bp × annuity_per_unit)`, with
`annuity_per_unit = tau × Σ P(0, t_i)` at semi-annual coupons. At n_paths=3000 the 10y bucket
delta of +0.03335 cr/bp and the demo CCIL curve's 10y annuity of **7.08** give
**N = 46.94 cr pay-fixed 10y** (measured, printed by the script; not the v1.5.2 README's
"420 cr" — that was a single-digit typo, the code and tests were always correct).

The function returns a dict `{notional, annuity_per_unit, direction}`.

**Full per-CP table** (shown in the app's "CVA risk & capital" page and printed at the end
of `capital_snapshot`): all 20 CPs with name, sector, rating, CSA kind, CVA (cr),
CS01 (rupees/bp), **CS01/CVA ratio**, SCVA (cr), SA-CCR EAD (cr). The CS01/CVA ratio is
constant within a rating group (credit-triangle derivative: higher spread → smaller d(PD)/dλ),
so AAA CPs can top the CS01 table even with modest CVA — this is **not** a bug, it's the
reason CDS hedging of low-spread names has outsized sensitivity.

### MAR50 points still to verify in the PDF

v1.5.1 replaced the from-memory RW tables with the 2020 targeted-revision values (DS = 0.65,
m_CVA = 1.0, IR −30 %, FX −50 %). What remains in `src.cva_capital.MAR50_OPEN_QUESTIONS`:

- The SA-CVA counterparty credit-spread RW table uses a flat 0.5 % (IG) / 3 % (HY); the actual
  table in MAR50.66-68 varies by sector.
- The SA-CVA across-CP correlation γ for the CS risk class uses 50 % same-IG/HY, 10 % across;
  MAR50.70 is more granular.
- Effective maturity M uses notional-weighted remaining maturity (floor 1y, cap 5y); a bank
  would compute M from cashflow timing per MAR50.8.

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
- **CIR++ wrong-way risk (Upgrade 6).** The stochastic-intensity model ships alongside the β dial;
  defaults are `kappa = 0.5`, `theta = y0 = lambda = spread/LGD`, `sigma_l` widening with rating
  (0.06 AAA → 0.18 B), `rho ∈ [-0.5, +0.5]`. Feller and Brigo-Mercurio `phi ≥ 0` are checked at
  startup; `rho = 0` matches the independent CVA within MC error. **CIR++ WWR is milder than the β
  dial because intensity-model WWR is bounded by spread volatility**; severe WWR (sovereign-financial
  loops, commodity-producer vs oil) needs **jump-diffusion intensity or copula models**. `rho` for
  real would be the correlation of the standardised model innovations (not regression residuals) of
  the short rate and the log-spread per rating bucket.
- Monthly margining; daily margining would cut exposure further.
- No DVA. The legacy 7 % book is deep OTM, so the CVA number nearly vanishes; the loss is on the
  bank's side there.
- One counterparty, one netting set.

## Attribution

Weekly build log in `CLAUDE.md`. Written as an interview portfolio project.
