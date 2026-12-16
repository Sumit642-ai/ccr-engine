# CCR Engine — Model Document

**Version**: v2.0 · **Date**: 2026-12-16 · **Status**: Portfolio project (not production)
**Author**: Sumit · **Repository**: https://github.com/Sumit642-ai/ccr-engine

---

## 1. Purpose & Scope

The CCR Engine is a Monte-Carlo counterparty-credit-risk, CVA, and Basel capital calculator
for an INR-denominated derivatives book — interest-rate swaps and USD/INR forwards — against
up to 20 corporate and financial counterparties. It is an interview-portfolio project
designed to exercise the full end-to-end workflow a bank risk desk runs each day:

1. Simulate correlated risk-factor paths (INR short rate, USD/INR).
2. Revalue every trade on every path and date.
3. Apply netting and collateral (CSA with threshold, MTA, MPOR).
4. Compute Expected Exposure (EE), 95 % Potential Future Exposure (PFE), and EPE/Effective-EPE.
5. Price unilateral CVA — independent, β-dial WWR, and CIR++ stochastic-intensity WWR.
6. Compute Basel capital under SA-CCR (CRE52) and BA-CVA / SA-CVA (MAR50) and offer a
   hedge ladder.
7. Backtest risk-factor behaviour (Kupiec and Cramér-von Mises).
8. Produce a Streamlit dashboard for single-counterparty and bank-book views.

**Out of scope** (deliberately): DVA, FVA / MVA / KVA, CCP initial margin, settlement risk,
multi-currency books beyond USD/INR, multi-netting-set CPs, intraday / daily margining,
ratings migration.

---

## 2. Products

| Instrument | Currency | Example trade | Pricer |
|---|---|---|---|
| INR Interest Rate Swap (semi-annual) | INR | 100 cr, 5y, pay 7.0 %, semi | HW / Vasicek ZCB pricer |
| USD/INR FX Forward | INR/USD | USD 10 mn, 1y, buy USD | Covered-interest-parity forward |

The synthetic book (`data/book/`, `scripts/generate_book.py`) contains **20 counterparties /
~300 trades**, generated with a fixed seed and committed to the repo so results are
reproducible.

---

## 3. Data Sources

| Factor | Series | Source | Last obs |
|---|---|---|---|
| INR short rate | India 3-month interbank rate (monthly) | FRED `INDIR3TIB01STM` | **2026-10-31** |
| INR zero curve | CCIL ZCYC (Nelson-Siegel-Svensson) | CCIL daily | demo data |
| USD/INR spot & history | USDINR=X daily close | Yahoo Finance (yfinance) | **2026-12-13** |
| Starting `r0` | RBI 91-day T-bill latest cut-off | Typed into `R0_OVERRIDE` | 5.61 % |

Calibration date: **2026-12-13** (field `calibration_date` in `data/calibrated_params.json`).

**Current calibrated parameters** (production run):

| Param | Value | SE | Meaning |
|---|---|---|---|
| `r0` | 0.0561 | — | starting INR short rate |
| `a` | 0.35268 | 0.1986 | HW / Vasicek mean-reversion speed |
| `b` | 0.05764 | 0.0098 | long-run mean of short rate |
| `sigma` | 0.01250 | 0.000672 | rate vol |
| `sigma_fx` | 0.05946 | 0.000754 | FX vol |
| `rho` | -0.1025 | 0.0844 | rate-FX correlation |
| `spot` | 92.42 | — | USD/INR spot |

The large SE on `a` (±0.20 on 15 years of monthly data) is a known caveat; results do not
change direction over the plausible range.

---

## 4. Methodology

### 4.1 Interest-rate model: Hull-White 1F

`dr = (theta(t) - a r) dt + sigma dW`

Fitted so the model reproduces today's INR zero curve exactly (`theta(t)` chosen so
`E[exp(- integral r)] = P_mkt(0, T)`), with `a` and `sigma` from history. Simulation uses the
exact OU update for `x = r - alpha(t)`, which keeps rates and FX statistics identical on the
monthly grid under MPOR refinements. Discount factors use the HW closed-form ZCB.

A Vasicek alternative is retained (`cfg.rate_model = "vasicek"`) for Weeks 1-9 regression
comparison and as a baseline in `scripts/compare_rate_models.py`.

### 4.2 FX model: GBM

`dS / S = (r_INR(t) - r_USD) dt + sigma_fx dW`

Log-normal, exact scheme, driven by its own correlated Brownian shock (Cholesky factor of the
`[[1, rho], [rho, 1]]` matrix with the rate shock). `r_USD` is a flat 4.5 %.

### 4.3 CSA / MPOR

`CSA = {threshold, MTA, MPOR_days}` per counterparty. Collateral uses the value at
`t - MPOR` business days (lookback dates added to the time grid so they are simulated, not
interpolated). Exposure after collateral:

`E(t) = max(V_net(t) - C(t - MPOR), 0)`

with `C = max(V - threshold, 0)` smoothed by MTA. Three cases always computed: no netting /
netted / netted + collateral.

### 4.4 EE, PFE, EPE, Effective-EPE

- `EE(t) = mean_paths max(V_net(t) - C, 0)`
- `PFE95(t) = quantile_0.95 of the same`
- `EE_disc(t) = EE(t) * D(t)` using stochastic discounting
- `EPE = (1/T) integral EE(s) ds`
- `Effective EE(t) = running max EE(s), s <= t`
- `Effective EPE = (1/T) integral Eff.EE(s) ds`
- Basel model EAD = `1.4 * Effective EPE` (CRE53)

### 4.5 CVA — three variants

**Independent CVA** (CRE32 / MAR50 reference form):
`CVA = LGD * sum_i EE_disc(t_i) * PD(t_{i-1}, t_i)` with `lambda = spread / LGD` flat, so
`S(t) = exp(-lambda t)`.

**β-dial WWR** (Hull 2012 stress dial):
`lambda_p(t) = c(t) * lambda * exp(beta * z_p(t))` with `z` the standardised rate across paths;
`c(t)` solved per date so `mean_p S_p(t) = exp(-lambda t)`. Not a calibrated model — a
sensitivity dial.

**CIR++ stochastic-intensity WWR** (Brigo-Mercurio 2006):
`lambda(t) = y(t) + phi(t)`, `dy = kappa (theta - y) dt + sigma_l sqrt(y) dW_l`,
`corr(dW_l, dW_r) = rho`. The shift `Phi(t) = integral phi = lam * t + ln P_CIR(0, t; y0)`
is chosen from the CIR closed-form survival so the model average survival matches the market
`exp(-lam t)` at every date. Full-truncation Euler keeps `y >= 0`; Brigo-Mercurio condition
`phi(t) >= 0` is checked on the grid (adjust `y0 <= lam` if it fails). CVA under common random
numbers with the rate paths:
`CVA = LGD * mean_p sum_i D_p(t_i) E_p(t_i) (S_p(t_{i-1}) - S_p(t_i))`.

### 4.6 Incremental CVA

For a new trade `t*` vs the existing netting set `NS`:
`CVA_incremental = CVA(NS ∪ {t*}) - CVA(NS)`

Allocation to each live trade uses the **marginal CVA allocation** (Euler): delete trade `j`
one at a time, compute `CVA(NS \ {j}) - CVA(NS)`, and allocate so the sum matches the netting-
set CVA. Reported as a rupees-per-year charge and a bp-of-notional spread.

### 4.7 SA-CCR (Basel CRE52)

`EAD = 1.4 * (RC + multiplier * AddOn)` with
- `RC = max(V_net - C, 0)` unmargined, floored at `TH + MTA - NICA` margined.
- `multiplier = min(1, Floor + (1 - Floor) * exp((V - C) / (2 (1 - Floor) * AddOn)))`,
  `Floor = 5 %`.
- IR add-on per bucket (`< 1y / 1-5y / > 5y`): supervisory duration `D_i`, aggregated with
  the 1.4 / 0.6 correlations (CRE52.56 / .60). Supervisory factor 0.5 %.
- FX add-on: 4 % of the sum of adjusted notionals in the USD/INR hedging set (CRE52.65).

Margined EAD is capped at the unmargined value.

### 4.8 BA-CVA & SA-CVA (MAR50)

**BA-CVA reduced** (standardised with no hedges, `MAR50.6`):
`K_reduced = sqrt((rho * sum_c SCVA_c)^2 + (1 - rho^2) sum_c SCVA_c^2)`
with `rho = 50 %`, `SCVA_c = alpha_bank * RW_c * (sum_i M_i * EAD_i * DF_i)`,
`alpha = 1 / (2.33 * sqrt(1.4)) * 1 / 1.4 ≈ 0.258` (`MAR50.11-13`).

**BA-CVA full** = `DS * K_reduced` with `DS = 0.65` (`MAR50.14`), to be used in this build.

**SA-CVA delta-only** (`MAR50.30-70`): only delta buckets are implemented (IR by tenor
bucket, FX by currency pair, CS by rating group IG / HY). Vega and curvature are omitted
(flagged in limitations). RWs and correlations use the 2020 revisions (`MAR50.44+`).

---

## 5. Calibration

- **HW `a`, `sigma`** are a **maximum-likelihood OU fit** on monthly changes of the India
  3-month interbank series. SE on `a` is wide (±0.20); kept as a limitation.
- **`r0`** is a manual override of the RBI 91-day T-bill cut-off (5.61 %), with a CSV
  fallback.
- **FX `sigma_fx`, `rho`**: daily log-returns of USD/INR vs daily changes of the short rate
  on overlapping dates; `rho` is small (-0.10), consistent with rupee-INR carry dynamics
  decoupled from short-rate moves.
- **CIR++ parameters**: **ILLUSTRATIVE** — `kappa = 0.5`, `theta = y0 = lambda_CP`,
  `sigma_l` by rating (AAA 0.06 → B 0.18). Real calibration would use a history of Indian
  corporate bond or CDS spreads and the standardised model innovations of the log-spread
  vs the short rate.
- **CP spreads**: by rating (AAA 50 bp → BBB 250 bp) typed into `data/book/counterparties.csv`
  from indicative Indian corporate bond spreads.

---

## 6. Testing

### 6.1 Unit & regression (pytest)

**208 tests** cover: pricing (ZCB / swap / FX forward), simulation (Vasicek / HW martingale,
MPOR invariance, grid refinement), revaluation, exposure (netting / collateral / three
cases), CVA (independent, β-dial WWR, CIR++ WWR — Feller, Brigo-Mercurio positivity,
ρ-ordering), hedge sizing, incremental CVA, SA-CCR (all CRE52 bucketing and margined cap),
BA-CVA / SA-CVA (RW tables, correlations, aggregation), backtesting (Kupiec and CvM),
multi-CP engine.

### 6.2 Martingale test

For HW, `E[exp(- integral r)] = P_HW(0, T)` holds within MC error on the first 10 maturities
(`tests/test_hull_white.py`). For the FX, `E[S(T)] = S(0) * exp((r_INR_avg - r_USD) T)`
matches within 0.3 % at 10 y, 10 000 paths.

### 6.3 Backtesting (Upgrade 4)

Rolling 1 / 3 / 6 / 12-month windows, per-window re-calibration (no look-ahead), Kupiec POF
and CvM p-values on realised PIT. See the **Model Validation** page in the app.

### 6.4 Sensitivity MC errors (3000 paths)

| CP | Base CVA (cr) | Jack-knife SE (cr) | SE / CVA |
|---|---|---|---|
| ABC Steel | 0.21 | 0.008 | 3.9 % |
| Zephyra Trading | 0.57 | 0.021 | 3.6 % |
| Vexora Finance | 0.47 | 0.018 | 3.9 % |

All sensitivities (CS01, IR delta per bucket, FX delta) use **common random numbers** — the
same simulated shocks before and after the bump — so the MC error on the sensitivity is
much smaller than on the levels themselves.

### 6.5 Multi-CP reconciliation

`portfolio.run_bank_book(book, cfg)` must satisfy: per-CP `V_today` sums to the portfolio
value under the stochastic discount; per-CP SA-CCR EADs sum to the book EAD when all CPs
share the same netting rules. Both are asserted in `tests/test_portfolio.py`.

### 6.6 Headline results — production run (`v2.0`)

Hull-White + calibrated params + `at_market` book + 3000 paths (`scripts/run_wwr_comparison.py`
output, 2026-12-16):

**CVA by WWR dial for ABC Steel and the top-5 CVA names (crore):**

| CP | Name | Rating | λ (%) | β=-1 | β=0 | β=+1 | ρ=-0.5 | ρ=0 | ρ=+0.5 |
|---|---|---|---|---|---|---|---|---|---|
| CP01 | ABC Steel | BBB | 4.17 | 0.078 | 0.214 | 0.399 | 0.177 | 0.216 | 0.256 |
| CP14 | Zephyra Trading | BBB | 4.17 | 0.265 | 0.564 | 0.999 | 0.482 | 0.571 | 0.664 |
| CP17 | Vexora Finance | A | 2.33 | 0.170 | 0.465 | 0.946 | 0.378 | 0.471 | 0.570 |
| CP20 | Brintax Textiles | BBB | 4.17 | 0.224 | 0.339 | 0.555 | 0.300 | 0.344 | 0.390 |
| CP16 | Trenbar Holdings | BBB | 4.17 | 0.254 | 0.272 | 0.309 | 0.262 | 0.273 | 0.284 |
| CP05 | Lyntra Paper (receive-fixed) | BBB | 4.17 | 0.532 | 0.221 | 0.051 | 0.281 | 0.222 | 0.169 |

Observations:
- `ρ = 0` ≈ `β = 0` (independent CVA) at every CP, within MC error. ✓
- Pay-fixed CPs (CP01, CP14, CP17, CP20, CP16): both dials monotone increasing. The CIR++
  span (ρ from -0.5 to +0.5) is **1.4-1.7×**; the β span (-1 to +1) is **2-6×**. The CIR++
  WWR is bounded by spread volatility (`sigma_l` ≈ 0.08-0.10).
- CP05 is receive-fixed — the only one where both dials monotonically **decrease**, confirming
  the sign structure.

**CIR parameters by rating** (satisfied Feller + Brigo-Mercurio positivity ∀ dates):

| Rating | n CPs | λ (%) | κ | θ | σ_l | Feller `2κθ − σ²` | min φ |
|---|---|---|---|---|---|---|---|
| AAA | 4 | 0.67 | 0.5 | 0.0067 | 0.06 | +0.0031 | 0.0 |
| AA | 6 | 1.33 | 0.5 | 0.0133 | 0.07 | +0.0084 | 0.0 |
| A | 3 | 2.33 | 0.5 | 0.0233 | 0.08 | +0.0169 | 0.0 |
| BBB | 7 | 4.17 | 0.5 | 0.0417 | 0.10 | +0.0317 | 0.0 |

---

## 7. Limitations

Each item is tracked in the test suite or the dashboard "Assumptions & limitations" expander.

1. **G-sec curve vs MIBOR OIS.** The input INR curve uses a G-sec / 3-month proxy for the
   OIS discount curve. The pipeline is the same once a MIBOR OIS feed is wired in; FBIL
   caps intraday use.
2. **Historical `a`, `sigma`.** Wide SE on `a` (±0.20); a bank would calibrate `sigma` to
   INR swaption vols (not freely available).
3. **Illustrative CP spreads.** By rating, not CDS-curve-calibrated per CP.
4. **CIR++ parameters illustrative.** `kappa`, `theta`, `sigma_l` by rating — see §5.
5. **Synthetic book.** 20 CPs, ~300 trades, seed = 7. Names and sectors are fictional.
6. **Monthly margining.** Daily margining would further reduce exposure.
7. **One counterparty, one netting set** at the single-CP view. The bank-book view
   aggregates across 20.
8. **No ratings migration, no DVA, no FVA / MVA / KVA.**
9. **SA-CVA delta-only.** Vega and curvature buckets are omitted; flagged in
   `MAR50_OPEN_QUESTIONS` in `src/cva_capital.py`.
10. **MAR50 points still to verify in the PDF text** (`MAR50_OPEN_QUESTIONS`): per-sector CS
    RW table (`.66-68`), across-CP γ (`.70`), effective-maturity `M` (`.8`).
11. **β-dial WWR is a stress, not a calibrated correlation.** CIR++ WWR is bounded by
    spread volatility — severe WWR (sovereign-financial loops, commodity-producer vs oil)
    needs **jump-diffusion intensity** or **copula** models; this is not yet implemented.
12. **ρ estimation for CIR++**: correlation of the **standardised model innovations** of
    the short rate and the log-intensity / log-spread, not regression residuals.

---

## 8. Future Improvements

| Area | Idea | Effort |
|---|---|---|
| Rates | Multi-factor HW (2F) and SABR for swaption vols | medium |
| Credit | Calibrate CIR++ on Indian corporate bond spread series | medium |
| WWR | Jump-diffusion or Gaussian-copula intensity for tail WWR | large |
| Capital | SA-CVA vega & curvature; MAR50 per-sector CS RWs | medium |
| CSA | Daily margining, VM vs IM split, SIMM IM | medium |
| Scale | Vectorised multi-netting-set, 50k+ paths on GPU (CuPy) | large |
| App | Per-page caching so the Model Validation page loads in < 3 s | small |

---

## 9. Basel references used

- **CRE32** — IMM Effective EPE, `1.4` multiplier.
- **CRE52** — SA-CCR: `.6` (framework), `.52-60` (IR aggregation), `.65` (FX add-on),
  `.69-74` (margined RC and cap).
- **MAR50** — CVA capital: `.6` reduced BA-CVA, `.11-13` SCVA formula / `alpha`, `.14`
  full BA-CVA (DS), `.30-70` SA-CVA (delta buckets, RWs, correlations), `.44+` 2020-revision
  RWs.

All implementation hits that reference the PDF's paragraph numbers are grouped under
`src/saccr.py` and `src/cva_capital.py`; the open items are in the module-level
`MAR50_OPEN_QUESTIONS` tuple.

---

*End of Model Document — v2.0 — 2026-12-16*
