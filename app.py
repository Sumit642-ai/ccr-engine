"""Streamlit dashboard for the CCR engine.

Run with:  streamlit run app.py   (from the project root, venv active)

The sidebar controls model parameters, the CSA (netting + collateral) and credit inputs. The main page
shows KPI tiles, four Plotly charts, two tables and a plain-English "How it works" box. Simulation is
cached: changing only credit inputs re-runs just the exposure/CVA/SA-CCR layer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.book import BOOK_DIR, csa_for, load_book, trades_dict_for
from src.config import CRORE, MPOR_YEARS, PLACEHOLDER, SimulationConfig
from src.backtest import multi_level_table, run_backtests, summary_table
from src.calibrate import find_csv, load_tbill, load_usdinr
from src.engine import WWR_GRID, _patched_trades, compute_metrics, run_simulation, run_simulation_for_trades
from src.incremental import (allocate_cva_marginal, cva_charge_bp, incremental_cva, standalone_cva)
from src.portfolio import by_rating, by_sector, run_bank_book, top_cva_contributors
from src.rate_model import build_rate_model
from src.simulate import simulate_all

# ---------------------------------------------------------------- page config
st.set_page_config(page_title="CCR Engine: ABC Steel", layout="wide",
                   initial_sidebar_state="expanded")
JSON_PATH = Path(__file__).parent / "data" / "calibrated_params.json"


# ---------------------------------------------------------------- book (optional)
@st.cache_data(show_spinner=False)
def _load_book_safe():
    """Return the committed synthetic book (counterparties / csas / trades), or None if missing."""
    try:
        return load_book(BOOK_DIR)
    except FileNotFoundError:
        return None


BOOK = _load_book_safe()


# ---------------------------------------------------------------- defaults
@st.cache_data(show_spinner=False)
def _default_params() -> dict[str, Any]:
    """Load calibrated params from data/calibrated_params.json; fall back to placeholders if absent."""
    if JSON_PATH.exists():
        payload = json.loads(JSON_PATH.read_text())
        params = {**payload["params"]}
        params.update({"se_" + k: v for k, v in (payload.get("standard_errors") or {}).items() if v is not None})
        params["source"] = "calibrated"
        for k in ("last_rate_date", "last_fx_date", "calibration_date", "data_sources"):
            params[k] = payload.get(k)
        return params
    return {**PLACEHOLDER, "source": "placeholder"}


DEFAULTS = _default_params()
R_USD_DEFAULT = PLACEHOLDER["r_usd"]


# ---------------------------------------------------------------- cached heavy path
@st.cache_data(show_spinner="Simulating paths ...")
def cached_simulation(scenario: str, r0: float, a: float, b: float, sigma: float, spot: float,
                      sigma_fx: float, r_usd: float, rho: float, n_paths: int, seed: int,
                      rate_model: str) -> dict:
    """Thin wrapper over src.engine.run_simulation for Streamlit's cache."""
    return run_simulation(scenario, r0, a, b, sigma, spot, sigma_fx, r_usd, rho, n_paths, seed,
                          rate_model=rate_model)


@st.cache_resource(show_spinner="Running the whole bank book ...")
def cached_bank_book(n_paths: int, seed: int, rate_model: str, beta: float) -> dict:
    """Run the full multi-CP engine once per (n_paths, seed, rate_model, beta); cached across sessions."""
    if BOOK is None:
        return None
    from dataclasses import replace
    cfg = replace(SimulationConfig(), rate_model=rate_model, n_paths=n_paths, seed=seed)
    return run_bank_book(BOOK, cfg, beta=beta, verbose=False)


@st.cache_resource(show_spinner="Simulating paths for the selected counterparty ...")
def cached_simulation_for_cp(cp_id: str, r0: float, a: float, b: float, sigma: float, spot: float,
                             sigma_fx: float, r_usd: float, rho: float, n_paths: int, seed: int,
                             rate_model: str) -> dict:
    """Simulate + revalue the trades of ONE counterparty from the book (not the config.TRADES set)."""
    trades = trades_dict_for(cp_id, BOOK["trades"])
    return run_simulation_for_trades(trades, r0, a, b, sigma, spot, sigma_fx, r_usd, rho,
                                     n_paths, seed, rate_model=rate_model)


@st.cache_data(show_spinner="Computing exposure, CVA and SA-CCR ...")
def cached_metrics(scenario: str, r0: float, a: float, b: float, sigma: float, spot: float,
                   sigma_fx: float, r_usd: float, rho: float, n_paths: int, seed: int,
                   rate_model: str, use_collateral: bool, threshold_cr: float, mta_cr: float,
                   mpor_bd: int, credit_bp: float, lgd: float, beta: float,
                   cp_id: str | None = None) -> dict:
    """Simulation (cached) + metrics (cheap). The sim is reused across credit-only changes.

    cp_id = None means the original single-CP ABC Steel pipeline (goes through build_trades).
    A specific cp_id uses that counterparty's trades from the book instead.
    """
    if cp_id is None:
        sim = cached_simulation(scenario, r0, a, b, sigma, spot, sigma_fx, r_usd, rho, n_paths, seed, rate_model)
    else:
        sim = cached_simulation_for_cp(cp_id, r0, a, b, sigma, spot, sigma_fx, r_usd, rho, n_paths, seed, rate_model)
    return compute_metrics(sim, use_collateral=use_collateral, threshold=threshold_cr * CRORE, mta=mta_cr * CRORE,
                           mpor_bd=mpor_bd, credit_spread=credit_bp / 1e4, lgd=lgd, beta=beta)


# ---------------------------------------------------------------- sidebar
def _reset_to_calibrated() -> None:
    """Reset every widget to its calibrated default by clearing its session_state key, then rerun."""
    for k in ("scenario", "rate_model", "use_collateral", "threshold_cr", "mta_cr", "mpor_bd", "credit_bp",
              "lgd", "beta", "wwr_model", "rho_cir", "sigma_mult", "sigma_fx_mult", "n_paths", "seed"):
        st.session_state.pop(k, None)
    st.rerun()


with st.sidebar:
    st.title("Inputs")
    st.caption(f"Defaults: **{DEFAULTS['source']}**"
               + (f" ({DEFAULTS.get('calibration_date', '?')})" if DEFAULTS["source"] == "calibrated" else ""))

    page = st.radio("Page", ["Overview", "Single counterparty", "Bank book", "Pre-deal pricing",
                              "Model validation", "CVA risk & capital"], key="page",
                    help="Overview: landing page with headline numbers and links to each view. "
                         "Single CP: drill into one counterparty's exposure and CVA. "
                         "Bank book: 20 CPs / ~300 trades in aggregate (SYNTHETIC book). "
                         "Pre-deal pricing: incremental CVA for a hypothetical new trade. "
                         "Model validation: rolling-window backtest of the risk factors. "
                         "CVA risk & capital: sensitivities ladder, BA-CVA and SA-CVA capital.")

    if BOOK is not None:
        cp_options = ["ABC Steel (original)"] + [
            f"{row['cp_id']} - {row['name']} ({row['sector']}, {row['rating']})"
            for _, row in BOOK["counterparties"].iterrows() if row["cp_id"] != "CP01"
        ]
    else:
        cp_options = ["ABC Steel (original)"]
    cp_pick = st.selectbox("Counterparty", cp_options, key="cp_pick",
                           help="Pick a counterparty from the synthetic book, or stick with the original "
                                "ABC Steel book that the engine shipped with.")
    cp_id_sel = None if cp_pick.startswith("ABC Steel (original)") else cp_pick.split(" - ")[0]

    st.subheader("Book scenario")
    scenario = st.radio("Scenario", ["at_market", "legacy_7pct_book"], key="scenario",
                        help="at_market: fixed rates = today's par rate + spread. legacy: original 7-7.3%. "
                             "Only used for the ABC Steel book; the synthetic book has its own rates.",
                        disabled=cp_id_sel is not None)

    st.subheader("Rate model")
    rate_model = st.radio("Short-rate model", ["hull_white", "vasicek"], index=0, key="rate_model",
                          help="hull_white (default): fitted exactly to today's CCIL INR zero curve. "
                               "vasicek: simple mean-reverting rate with a historical long-run level "
                               "(does NOT match the curve; shown for comparison).")

    st.subheader("CSA")
    # Preload the selected CP's CSA so the inputs auto-match the book.
    if cp_id_sel is not None and BOOK is not None:
        csa_book = csa_for(cp_id_sel, BOOK["csas"])
        csa_default = (csa_book["threshold"] / CRORE if np.isfinite(csa_book["threshold"] / CRORE) else 1e6,
                       csa_book["mta"] / CRORE if np.isfinite(csa_book["mta"] / CRORE) else 1e6,
                       int(csa_book["mpor_days"]))
        if "cp_pick_last" not in st.session_state or st.session_state["cp_pick_last"] != cp_pick:
            # The user just switched CP: reset CSA widgets to the new CP's CSA.
            for k, v in zip(("threshold_cr", "mta_cr", "mpor_bd"), csa_default):
                st.session_state[k] = min(v, 1000.0) if k != "mpor_bd" else v
            st.session_state["cp_pick_last"] = cp_pick
    use_collateral = st.checkbox("Collateral on", value=True, key="use_collateral")
    threshold_cr = st.number_input("Threshold (cr)", 0.0, 1000.0, 5.0, 0.5, key="threshold_cr")
    mta_cr = st.number_input("MTA (cr)", 0.0, 1000.0, 1.0, 0.25, key="mta_cr")
    mpor_bd = st.number_input("MPOR (business days)", 1, 60, 10, 1, key="mpor_bd")

    st.subheader("Credit")
    credit_bp = st.slider("Credit spread (bp)", 50, 1000, 250, 10, key="credit_bp")
    lgd = st.slider("LGD", 0.1, 0.9, 0.60, 0.05, key="lgd")
    wwr_model = st.radio("WWR model", ("beta dial", "CIR++"), index=0, key="wwr_model",
                          help="Beta dial: deterministic stress on the hazard rate. "
                               "CIR++: stochastic default intensity dy=k(theta-y)dt+sigma*sqrt(y)dW, "
                               "correlated to rates by rho; a proper joint credit-rate model.")
    beta = st.slider("Wrong-way beta", -1.0, 1.0, 0.0, 0.1, key="beta",
                     help="0 = independent. Positive = default likelier when rates are high. "
                          "Used by the 'beta dial' model only.",
                     disabled=(wwr_model == "CIR++"))
    rho_cir = st.slider("CIR++ rho (intensity-rate corr)", -0.5, 0.5, 0.0, 0.05, key="rho_cir",
                         help="Correlation between the stochastic intensity shock and the rate shock. "
                              "Positive => defaults cluster on high-rate paths (where a pay-fixed book "
                              "is in the money).",
                         disabled=(wwr_model == "beta dial"))

    st.subheader("Model volatility (x calibrated)")
    sigma_mult = st.slider("Rate vol multiplier", 0.5, 1.5, 1.0, 0.05, key="sigma_mult")
    sigma_fx_mult = st.slider("FX vol multiplier", 0.5, 1.5, 1.0, 0.05, key="sigma_fx_mult")

    st.subheader("Simulation")
    n_paths = st.select_slider("Number of paths", options=[1000, 2000, 5000, 10000], value=2000, key="n_paths",
                               help="Default 2,000 keeps each refresh ~1 s on Streamlit Cloud. 10,000 matches the headline.")
    seed = st.number_input("Seed", 0, 9999, 42, 1, key="seed")

    st.button("Reset to calibrated", on_click=_reset_to_calibrated)


# ---------------------------------------------------------------- compute
params = {k: DEFAULTS.get(k, PLACEHOLDER[k]) for k in ("r0", "a", "b", "sigma", "spot", "sigma_fx", "rho")}


# =========================================================================================
# PAGE: Overview  (landing page - what this is, 4 headline numbers, links to each page)
# =========================================================================================
if page == "Overview":
    st.title("CCR Engine")
    st.markdown(
        "**Monte-Carlo counterparty credit risk, CVA, and Basel capital for an INR swap + FX book.** "
        "20 counterparties, ~300 trades, 3,000-10,000 paths. Hull-White rates + GBM FX, CIR++ "
        "stochastic-intensity wrong-way risk, SA-CCR (CRE52), BA-CVA and SA-CVA (MAR50)."
    )
    st.caption(f"Params source: **{config.PARAM_SOURCE}** · "
               f"Data as of: **{DEFAULTS.get('calibration_date', '?')}** · "
               f"Last rate obs: {DEFAULTS.get('last_rate_date', '?')} · "
               f"Last FX obs: {DEFAULTS.get('last_fx_date', '?')}")

    with st.spinner("Loading headline numbers from the bank-book run ..."):
        headline_bank = cached_bank_book(int(n_paths), int(seed), rate_model, 0.0)

    if headline_bank is not None:
        tot = headline_bank["totals"]
        per_cp = headline_bank["per_cp"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Counterparties", f"{len(per_cp)}")
        k2.metric("Total CVA", f"{tot['cva_cr']:.2f} cr")
        k3.metric("Portfolio V today", f"{tot['v_today_cr']:.2f} cr")
        k4.metric("SA-CCR EAD (sum)", f"{tot['saccr_ead_cr']:.1f} cr")
        st.caption(f"model: **{rate_model}** · paths: {int(n_paths):,} · "
                   f"runtime: {headline_bank['sim_meta']['runtime_s']:.1f}s · "
                   f"peak RAM: {headline_bank['sim_meta']['peak_ram_mb']:.0f} MB")
    else:
        st.info("The synthetic book is not loaded; run `python -m scripts.generate_book --seed 7`.")

    st.subheader("Pages")
    st.markdown(
        "- **Single counterparty** - exposure, PFE, CVA (independent / beta-dial / CIR++), SA-CCR for one CP.\n"
        "- **Bank book** - aggregate CVA / EAD across all 20 CPs with rating and sector breakdowns.\n"
        "- **Pre-deal pricing** - incremental CVA and a bp-of-notional spread for a hypothetical new trade.\n"
        "- **Model validation** - rolling-window backtest of the risk factors (Kupiec and CvM, traffic lights).\n"
        "- **CVA risk & capital** - IR / FX / CS sensitivities ladder, BA-CVA vs SA-CVA capital, hedge views."
    )

    st.subheader("Resources")
    _sources = DEFAULTS.get("data_sources", {})
    md_lines = [
        "- [Model document (PDF)](docs/model_document.pdf) - 12-page methodology, testing and limitations.",
        "- [Repo on GitHub](https://github.com/Sumit642-ai/ccr-engine)",
    ]
    for kind, s in _sources.items():
        md_lines.append(f"- [{kind}]({s['url']}) - {s['source']}")
    st.markdown("\n".join(md_lines))

    st.divider()
    st.caption("Written as an interview portfolio project. Figures move slightly with path count; "
                "headline results use 10,000 paths.")
    st.stop()


# =========================================================================================
# PAGE: Model validation  (rolling-window backtest of the risk factors)
# =========================================================================================
@st.cache_resource(show_spinner="Running rolling backtest ...")
def _cached_backtest(start_iso: str, horizons: tuple[int, ...], include_portfolio: bool = False
                      ) -> dict:
    """One rolling backtest across every horizon, cached across sessions."""
    try:
        rate = load_tbill(find_csv("tbill"))
        _, fx_daily = load_usdinr(find_csv("usdinr"))
    except FileNotFoundError:
        return None
    res = run_backtests(rate, fx_daily, horizons=horizons, start=start_iso,
                        include_portfolio=include_portfolio, n_sims=400)
    return {"results": res, "summary": summary_table(res),
            "multi_level": multi_level_table(res)}


if page == "Model validation":
    st.title("CCR Engine: Model validation")
    st.markdown("Rolling-window backtest of the two risk factors driving the engine. At each "
                "monthly test date the model is **re-calibrated using only data up to that date** "
                "(no look-ahead), the Vasicek / GBM conditional distribution is formed at horizons "
                "of 1 / 3 / 6 / 12 months, and the PIT of the realised value is recorded.")

    run_l2 = st.sidebar.checkbox("Also run L2 (ABC Steel portfolio) backtest", value=False,
                                  key="bt_run_l2",
                                  help="~1-2 minutes extra; shows how the risk-factor misfits propagate "
                                       "into realised swap PnL. Flat-r Vasicek curve approximation.")
    backtest = _cached_backtest("2015-01-01", (1, 3, 6, 12), include_portfolio=bool(run_l2))
    if backtest is None:
        st.error("Market-data CSVs not found under `data/`. Run `python scripts/download_data.py`.")
        st.stop()

    summary = backtest["summary"]
    results = backtest["results"]
    multi = backtest["multi_level"]

    emoji = {"green": "🟢 green", "amber": "🟡 amber", "red": "🔴 red", "n/a": "—"}

    st.subheader("Primary breach-rate table (95 % PFE, non-overlap sample)")
    st.caption("Expected breach rate under a correct model: 5 %. Traffic light = Kupiec POF p-value "
               "(green >= 0.10, amber 0.01-0.10, red < 0.01). Verdict adds low-power tagging for n < 30 "
               "— at small n a green light means 'not rejected', not 'pass'.")
    disp = summary[["factor", "horizon_m", "n_non_overlap", "breach_rate_non_overlap",
                    "kupiec_p_non_overlap", "cvm_p_non_overlap", "traffic_light", "verdict"]].copy()
    disp.columns = ["Factor", "Horizon (m)", "n", "Breach rate", "Kupiec p", "CvM p", "Light", "Verdict"]
    disp["Light"] = disp["Light"].map(emoji)
    disp["Breach rate"] = disp["Breach rate"].map("{:.1%}".format)
    disp["Kupiec p"] = disp["Kupiec p"].map("{:.3f}".format)
    disp["CvM p"] = disp["CvM p"].map("{:.3f}".format)
    st.dataframe(disp, use_container_width=True)

    st.subheader("Basel ladder: breaches at 95 % / 97.5 % / 99 %")
    st.caption("Fat-tailed data typically TILTS this ladder: 95 % breaches fall below expected "
               "while 99 % breaches rise above expected. A correctly specified model has all three "
               "near their expected values (5 % / 2.5 % / 1 %).")
    mdisp = multi.copy()
    for a_tag, exp in [("95.0%", 0.05), ("97.5%", 0.025), ("99.0%", 0.01)]:
        mdisp[f"breach_{a_tag}"] = mdisp[f"breach_{a_tag}"].map("{:.2%}".format)
        mdisp[f"light_{a_tag}"] = mdisp[f"light_{a_tag}"].map(emoji)
    show_cols = ["factor", "horizon_m", "n",
                 "breach_95.0%", "light_95.0%",
                 "breach_97.5%", "light_97.5%",
                 "breach_99.0%", "light_99.0%"]
    mdisp = mdisp[show_cols]
    mdisp.columns = ["Factor", "Horizon (m)", "n",
                     "Br 95 %", "95 % light", "Br 97.5 %", "97.5 % light",
                     "Br 99 %", "99 % light"]
    st.dataframe(mdisp, use_container_width=True)

    st.subheader("PIT histograms (should look flat under a correct model)")
    l1_keys = [k for k in results if k.startswith(("rate_", "fx_"))]
    pit_cols = st.columns(len(l1_keys))
    for col, key in zip(pit_cols, l1_keys):
        r = results[key]
        fig = go.Figure(go.Histogram(x=r.pits, xbins=dict(start=0, end=1, size=0.1),
                                      marker_color="#2E86DE"))
        fig.add_hline(y=len(r.pits) / 10, line_dash="dash", line_color="#95A5A6",
                      annotation_text="uniform", annotation_position="top right")
        fig.update_layout(title=key, xaxis_title="PIT", yaxis_title="count", height=260,
                          margin=dict(l=30, r=10, t=30, b=30), showlegend=False)
        col.plotly_chart(fig, use_container_width=True)

    # Level 2 portfolio section (only if the run included it)
    l2_keys = [k for k in results if k.startswith("portfolio_")]
    if l2_keys:
        st.subheader("Level 2: ABC Steel static portfolio (flat-r Vasicek)")
        st.caption("Static copy of ABC Steel's 5 trades revalued at d and d+h. The simulated "
                   "distribution at d+h comes from MC-sampling terminal (r, S) from the calibrated "
                   "joint Vasicek + GBM model and pricing the portfolio on each sample under a "
                   "FLAT-rate Vasicek curve at that sample's r. The flat-curve approximation folds "
                   "term-structure error into the model residual — stated limitation.")
        l2_multi = multi.loc[l2_keys].copy()
        for a_tag in ("95.0%", "97.5%", "99.0%"):
            l2_multi[f"breach_{a_tag}"] = l2_multi[f"breach_{a_tag}"].map("{:.2%}".format)
            l2_multi[f"light_{a_tag}"] = l2_multi[f"light_{a_tag}"].map(emoji)
        l2_show = ["horizon_m", "n", "breach_95.0%", "light_95.0%",
                    "breach_97.5%", "light_97.5%", "breach_99.0%", "light_99.0%"]
        st.dataframe(l2_multi[l2_show].rename(columns={
            "horizon_m": "Horizon (m)", "n": "n",
            "breach_95.0%": "Br 95 %", "light_95.0%": "95 % light",
            "breach_97.5%": "Br 97.5 %", "light_97.5%": "97.5 % light",
            "breach_99.0%": "Br 99 %", "light_99.0%": "99 % light"}),
                     use_container_width=True)

    st.subheader("Realised vs PFE95 forecast band")
    factor_tabs = [("INR short rate", "rate", "%"), ("USD/INR", "fx", "INR/USD")]
    if l2_keys:
        factor_tabs.append(("ABC Steel portfolio (L2)", "portfolio", "rupees"))
    tabs = st.tabs([t[0] for t in factor_tabs])
    for tab, (_title, factor_prefix, y_unit) in zip(tabs, factor_tabs):
        with tab:
            horizon_pick = st.selectbox(f"Horizon ({factor_prefix})", [1, 3, 6, 12],
                                         index=2, key=f"bt_horizon_{factor_prefix}")
            key = f"{factor_prefix}_{horizon_pick}m"
            r = results[key]
            fig = go.Figure()
            scale = 100.0 if factor_prefix == "rate" else 1.0
            fig.add_trace(go.Scatter(x=r.dates, y=r.forecast_hi * scale, name="PFE95 upper",
                                      line=dict(color="#95A5A6", dash="dash", width=1)))
            fig.add_trace(go.Scatter(x=r.dates, y=r.forecast_lo * scale, name="PFE5 lower",
                                      line=dict(color="#95A5A6", dash="dash", width=1),
                                      fill="tonexty", fillcolor="rgba(149,165,166,0.1)"))
            fig.add_trace(go.Scatter(x=r.dates, y=r.forecast_mean * scale, name="forecast mean",
                                      line=dict(color="#2E86DE", width=1.2)))
            fig.add_trace(go.Scatter(x=r.dates, y=r.realised * scale, name="realised",
                                      line=dict(color="#E74C3C", width=1.8)))
            if r.breaches.any():
                fig.add_trace(go.Scatter(x=r.dates[r.breaches],
                                          y=(r.realised * scale)[r.breaches], mode="markers",
                                          name="breaches", marker=dict(color="#E74C3C", size=9,
                                                                        symbol="x", line=dict(width=2))))
            fig.update_layout(title=f"Realised vs PFE95 — {r.name}, {horizon_pick}m horizon",
                              xaxis_title="test date", yaxis_title=y_unit,
                              height=380, margin=dict(l=40, r=10, t=50, b=40),
                              legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Overlapping vs non-overlapping")
    st.caption("Monthly test dates with an h-month horizon share (h - 1) months of future data, so "
               "consecutive PITs are correlated. Overlap gives tight point estimates but biased "
               "p-values; non-overlap is honest but smaller.")
    overlap_disp = summary[["factor", "horizon_m", "n_overlap", "breach_rate_overlap",
                             "kupiec_p_overlap", "n_non_overlap", "breach_rate_non_overlap",
                             "kupiec_p_non_overlap"]].copy()
    overlap_disp.columns = ["Factor", "Horizon (m)", "n overlap", "Breach rate (overlap)",
                            "Kupiec p (overlap)", "n non-ovlap", "Breach rate (non-ovlap)",
                            "Kupiec p (non-ovlap)"]
    for c in ("Breach rate (overlap)", "Breach rate (non-ovlap)"):
        overlap_disp[c] = overlap_disp[c].map("{:.1%}".format)
    for c in ("Kupiec p (overlap)", "Kupiec p (non-ovlap)"):
        overlap_disp[c] = overlap_disp[c].map("{:.3f}".format)
    st.dataframe(overlap_disp, use_container_width=True)

    with st.expander("How this backtest works"):
        st.markdown("""
- At each monthly test date `d` from 2015 onwards we RE-CALIBRATE the risk-factor model using
  **only data with index <= d** (no look-ahead; enforced by a dedicated unit test).
- **INR short rate.** Vasicek `r(d+h) | r(d)` is Normal with closed-form mean and variance.
  PIT = `Phi((r_real - mean) / sd)`; breach = `r_real > mean + 1.645 sd` (one-sided upper 95 %).
- **USD/INR.** GBM `log S(d+h) | log S(d)` is Normal with drift `r_d - r_USD` and variance
  `sigma_fx^2 h`. Same PIT formula on log prices.
- **Kupiec POF.** Likelihood-ratio test under H_0 that the breach rate equals 5 %.
- **Cramer-von Mises.** Distribution test: PITs should be Uniform(0,1) under a correct model.
  More powerful than Kupiec for detecting fat tails, which can shift breaches to the OPPOSITE
  tail from the one tested.
- **Traffic light.** Three-zone verdict based on the Kupiec p-value (green/amber/red).
- **Overlap handling.** We report both samples; the primary traffic light uses NON-OVERLAP.
        """.strip())

    with st.expander("Validator-style read of these numbers"):
        st.markdown("""
- **Rate 1m amber at 95 %, green at 97.5 / 99 %.** Fitted sigma includes demonetisation
  (Nov 2016) and COVID (Mar 2020) outliers, so the 95 % band is too wide on average. CvM
  strongly rejects uniformity. Recommend **GARCH** vol or a **jump-diffusion** short rate.
- **FX 1-3m: not rejected across the ladder.** Realised breach rates cluster around each
  level's expected value. CvM is a touch weak at 1m, consistent with a small positive drift
  bias (realised USD/INR depreciates faster than CIP implies).
- **6m / 12m horizons: "not rejected (low power)".** n = 10-23 on the non-overlap sample;
  a validator would ask for pre-2011 data to raise the test's power.
- **On simulated Student-t(5) data** the backtest tilts the Basel ladder as theory predicts:
  95 % breaches drop below 5 %, 99 % breaches rise above 1 %. See the test
  `test_fat_tails_tilt_the_basel_ladder`.
        """.strip())

    with st.expander("Known limitations"):
        st.markdown("""
- **Vasicek, not Hull-White, is what gets backtested.** HW shares (a, sigma) with Vasicek
  but adds a time-dependent drift theta(t) fitted to today's CCIL curve. This backtest validates
  the model's DISPERSION; the curve-driven MEAN under HW is not covered (no historical CCIL
  zero curves archived in this repo).
- **FRED series is a monthly AVERAGE, not month-end.** `INDIR3TIB01STM` publishes the simple
  average of daily 3-month interbank rates within each month. We align to month-ends in the
  loop for convenience; the timing mismatch adds a few bp of noise at 1m, essentially none at
  6m / 12m.
- **FX drift under GBM is `r_INR - r_USD` (CIP).** Realised USD/INR has a modest INR-depreciation
  premium above CIP; PITs skew above 0.5.
- **L2 portfolio uses a flat-rate Vasicek curve** at the sampled short rate. Term-structure
  mis-specification folds into the model residual, so the L2 test under-states curve-shape errors.
  A proper test needs a multi-factor curve under HJM/LMM.
        """.strip())
    st.stop()


# =========================================================================================
# PAGE: CVA risk & capital  (sensitivities ladder + BA-CVA vs SA-CVA)
# =========================================================================================
if page == "CVA risk & capital":
    st.title("CCR Engine: CVA risk & capital")
    st.markdown("Bump-and-reprice CVA sensitivities (IR tenor ladder, FX, counterparty credit spread "
                "by tenor) and the two Basel CVA capital measures: **BA-CVA reduced** (MAR50.9) and "
                "**SA-CVA delta-only** (MAR50.17-72). Sensitivities use common random numbers for stability.")
    if BOOK is None:
        st.error("No book found at data/book/. Run `python -m scripts.generate_book --seed 7`.")
        st.stop()

    cfg_cap_n = st.sidebar.slider("Sensitivities: paths", 200, 2000, 600, 100,
                                   help="Fewer paths = faster ladder; CRN keeps noise low even at 600.")
    rate_model_pick = "hull_white"              # IR delta needs HW
    st.caption("Rate model: Hull-White (IR tenor-bucket bumps need the market zero curve).")

    with st.spinner("Running bank book + ladder sensitivities ..."):
        from dataclasses import replace
        from src.sensitivities import (cps_from_book, draw_common_shocks, ir_delta_per_tenor,
                                        fx_delta, credit_spread_delta_per_tenor)
        from src.cva_capital import (ba_cva_reduced, capital_summary, hedge_views,
                                      per_cp_hedge_table, sa_cva_capital,
                                      swap_notional_to_offset_delta, MAR50_OPEN_QUESTIONS)
        from src.rate_model import build_rate_model
        from src.portfolio import run_bank_book
        cfg_cap = replace(SimulationConfig(), rate_model=rate_model_pick, n_paths=cfg_cap_n, seed=7)
        book_result = run_bank_book(BOOK, cfg_cap, use_collateral=True, beta=0.0,
                                     keep_ee_profiles=False, verbose=False)
        per_cp = book_result["per_cp"]
        cps = cps_from_book(BOOK)
        draws = draw_common_shocks(cfg_cap)
        ir_df = ir_delta_per_tenor(cps, cfg_cap, draws)
        fx_s = fx_delta(cps, cfg_cap, draws)
        cs_df = credit_spread_delta_per_tenor(cps, cfg_cap, draws)

    # --- Sensitivity ladder (book-wide IR delta bar chart) --------------------------------
    st.subheader("IR delta ladder (book-wide, rupees per 1 bp)")
    import plotly.graph_objects as go
    tenor_cols = [c for c in ir_df.columns if c not in ("parallel", "sum_buckets")]
    ladder = ir_df[tenor_cols].sum(axis=0)
    fig_ir = go.Figure(go.Bar(x=tenor_cols, y=ladder.values / CRORE, text=[f"{v:+.4f}" for v in ladder.values / CRORE],
                               textposition="outside"))
    fig_ir.update_layout(yaxis_title="CVA delta per 1 bp (crore)", xaxis_title="Tenor bucket",
                         height=340, margin=dict(t=20, b=40, l=10, r=10))
    st.plotly_chart(fig_ir, use_container_width=True)
    with st.expander("IR delta per counterparty (crore / bp)"):
        st.dataframe((ir_df / CRORE).style.format("{:+.5f}"), use_container_width=True)

    # --- FX + credit ladders ---------------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("FX delta (per +1% USD/INR)")
        st.dataframe((fx_s / CRORE).to_frame("delta_cr").style.format("{:+.5f}"),
                     use_container_width=True, height=300)
        st.caption(f"Book total: {fx_s.sum() / CRORE:+.5f} cr per +1%")
    with c2:
        st.subheader("Credit-spread delta ladder (by tenor)")
        cs_book = cs_df.sum(axis=0)
        fig_cs = go.Figure(go.Bar(x=cs_book.index, y=cs_book.values / CRORE,
                                   text=[f"{v:+.5f}" for v in cs_book.values / CRORE], textposition="outside"))
        fig_cs.update_layout(yaxis_title="CVA delta per 1 bp (crore)", xaxis_title="Tenor",
                             height=300, margin=dict(t=20, b=40, l=10, r=10))
        st.plotly_chart(fig_cs, use_container_width=True)

    # --- BA-CVA vs SA-CVA ------------------------------------------------------------------
    st.subheader("Basel CVA capital: BA-CVA reduced vs SA-CVA delta-only")
    ns_by_cp = {cp: [{"M": None, "trades": per_cp.loc[cp, :].to_dict() if False else cps[cp]["trades"],
                       "EAD": float(per_cp.loc[cp, "saccr_ead_cr"]) * CRORE}]
                for cp in per_cp.index}
    ba = ba_cva_reduced(per_cp, ns_by_cp)
    sa = sa_cva_capital(ir_df, fx_s, cs_df, per_cp)
    st.dataframe(capital_summary(ba, sa).style.format({"crore": "{:,.4f}"}),
                 use_container_width=True)

    # --- SCVA per counterparty -------------------------------------------------------------
    st.subheader("BA-CVA: SCVA contribution by counterparty")
    scva = ba["scva"].copy()
    scva["share"] = scva["SCVA_cr"] / scva["SCVA_cr"].sum() if scva["SCVA_cr"].sum() > 0 else 0.0
    st.dataframe(scva.style.format({"RW": "{:.3%}", "sum_M_EAD_DF_cr": "{:,.3f}",
                                      "SCVA_cr": "{:,.4f}", "share": "{:.1%}"}),
                 use_container_width=True, height=360)

    # --- Hedge views: economic vs capital -----------------------------------------------
    st.subheader("Hedge views: economic vs capital")
    hv = hedge_views(per_cp, ba, ir_df, top_n=5)
    top_tenor = ladder.abs().idxmax() if len(ladder) else None
    top_cs_tenor = cs_book.abs().idxmax() if len(cs_book) else None
    c_eco, c_cap = st.columns(2)
    with c_eco:
        st.markdown("**Economic hedge (top 5 by CS01)**")
        st.caption("Reflects actual exposure profile and collateral - buy CDS on these names.")
        st.dataframe(hv["economic"].style.format({"cva_cr": "{:+.4f}", "cs01_rupees_per_bp": "{:+,.0f}",
                                                    "saccr_ead_cr": "{:.3f}"}),
                     use_container_width=True, height=240)
        # Hedge sizing for the top IR bucket
        model_hs = build_rate_model(cfg_cap)
        tenor_years = float(top_tenor.replace("y", "")) if top_tenor else 1.0
        freq_hs = 2
        import numpy as _np
        pay_times = (1 / freq_hs) * _np.arange(1, int(round(tenor_years * freq_hs)) + 1)
        dfs_hs = _np.array([float(model_hs.zcb(model_hs.r0, 0.0, t)) for t in pay_times])
        delta_top = float(ladder.loc[top_tenor]) if top_tenor else 0.0
        hs = swap_notional_to_offset_delta(delta_top,
                                             par_rate=model_hs.par_rate(tenor_years, freq_hs),
                                             maturity=tenor_years,
                                             discount_factors=dfs_hs, freq=freq_hs)
        st.markdown(f"**Top IR tenor by |delta|: {top_tenor}**  "
                    f"(the IR delta is positive, so CVA rises when rates rise and the hedge "
                    f"must GAIN when rates rise -> **pay-fixed** INR swap).")
        st.info(f"**Hedge sizing**: {hs['direction']} INR swap at {top_tenor} = "
                f"**{abs(hs['notional']) / CRORE:,.2f} cr notional**. "
                f"Annuity used (N=1): {hs['annuity_per_unit']:.4f}. "
                f"Formula: `|delta| / (1 bp x annuity)`.")
    with c_cap:
        st.markdown("**Capital hedge (top 5 by SCVA)**")
        st.caption("Reflects BA-CVA SA-CCR EAD and sector RW - what moves the capital charge most.")
        st.dataframe(hv["capital"].style.format({"RW": "{:.2%}", "sum_M_EAD_DF_cr": "{:.3f}",
                                                   "SCVA_cr": "{:.4f}"}),
                     use_container_width=True, height=240)

    # --- Full per-CP table ---------------------------------------------------------------
    st.subheader("Per-counterparty table (all 20 CPs)")
    full_table = per_cp_hedge_table(per_cp, ba, BOOK["csas"])
    st.dataframe(full_table.style.format({"cva_cr": "{:+.4f}", "cs01_rupees_per_bp": "{:+,.0f}",
                                            "CS01_over_CVA": "{:.5f}", "SCVA_cr": "{:+.3f}",
                                            "saccr_ead_cr": "{:.2f}"}),
                 use_container_width=True, height=380)
    st.caption("CS01 here uses the COLLATERALISED discounted EE (same EE as the CVA on each row), "
               "not SA-CCR EAD. CS01/CVA scales inversely with the credit spread "
               "(credit-triangle derivative), so AAA CPs can top CS01 even with modest CVA.")

    with st.expander("Why the two views differ"):
        st.markdown("""
- **CS01** is sensitive to the actual EE profile (and so to variation margin, which caps exposure).
- **SCVA** uses **SA-CCR EAD**, which in the unmargined case floors replacement cost at
  `threshold + MTA` and gives the full `1.4 * (RC + PFE)` multiplier. Margined SA-CCR EAD also
  tends to be larger than a well-calibrated model EE because SA-CCR's PFE is an additive formula
  from notionals and supervisory factors, not a simulation.
- **SCVA** also carries the **sector x rating RW** (5% financials IG, up to 12% for HY), which
  swings capital by 4x; CS01 does not see RW at all.
- Simple English: the counterparty that costs most **CVA today** is not necessarily the one that
  costs most **BA-CVA capital** - a high-rated, heavily collateralised CP with large notionals
  can top the capital table while a mid-grade CP with low collateral and smaller notionals tops
  the CS01 table.
- **BA-CVA vs SA-CVA**: BA-CVA is formulaic and ignores most offsets (only the simple intra-CP
  rho = 0.5); SA-CVA weights the ACTUAL sensitivities so IR/FX/credit offsets across trades
  show up. SA-CVA is usually lower on diversified books.
        """.strip())

    with st.expander("MAR50 points I was not 100% sure about"):
        for q in MAR50_OPEN_QUESTIONS:
            st.markdown(f"- {q}")
    st.stop()


# =========================================================================================
# PAGE: Pre-deal pricing  (incremental CVA for a hypothetical new trade)
# =========================================================================================
@st.cache_resource(show_spinner="Simulating paths for pre-deal pricing ...")
def _cached_full_sim(n_paths: int, seed: int, rate_model: str) -> dict:
    """One full simulation shared across every pre-deal quote in this session."""
    from dataclasses import replace
    cfg_pd = replace(SimulationConfig(), rate_model=rate_model, n_paths=n_paths, seed=seed)
    return {"sim": simulate_all(cfg_pd, mpor=MPOR_YEARS), "cfg": cfg_pd}


if page == "Pre-deal pricing":
    st.title("CCR Engine: Pre-deal pricing")
    st.markdown("Price the credit cost of a HYPOTHETICAL new trade against a counterparty's existing "
                "netting set. Incremental CVA uses the same simulated paths as the base book "
                "(common random numbers), so the number is stable at low path counts.")
    if BOOK is None:
        st.error("No book found at data/book/. Run `python -m scripts.generate_book --seed 7`.")
        st.stop()

    cp_list = BOOK["counterparties"]
    cp_pd = st.selectbox("Counterparty", [f"{r['cp_id']} - {r['name']} ({r['sector']}, {r['rating']})"
                                            for _, r in cp_list.iterrows()], key="cp_pd")
    cp_pd_id = cp_pd.split(" - ")[0]
    meta = cp_list.set_index("cp_id").loc[cp_pd_id]
    csa_pd = csa_for(cp_pd_id, BOOK["csas"])
    spread_pd = float(meta["credit_spread_bp"]) / 10_000.0
    lgd_pd = 1.0 - float(meta["recovery"])
    trades_pd = trades_dict_for(cp_pd_id, BOOK["trades"])
    st.caption(f"Existing netting set: **{len(trades_pd)} trades**, CSA = **{csa_pd['kind']}**, "
               f"credit spread = **{int(round(spread_pd * 1e4))} bp**, LGD = **{lgd_pd:.0%}**")

    st.subheader("New trade")
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        new_type = st.radio("Type", ["IRS", "FXFWD"], horizontal=True, key="pd_new_type")
    with tcol2:
        maturity_pd = st.number_input("Maturity (years)", 0.08, 15.0, 5.0, 0.5, key="pd_mat")

    if new_type == "IRS":
        c1, c2, c3 = st.columns(3)
        with c1:
            notional_cr = st.number_input("Notional (crore)", 1.0, 1000.0, 50.0, 5.0, key="pd_not_cr")
        with c2:
            side_pay_fixed = st.radio("Side", ["pay fixed", "receive fixed"], horizontal=True,
                                       key="pd_side") == "pay fixed"
        with c3:
            # Default = today's par at that maturity
            from dataclasses import replace
            _cfg_q = replace(SimulationConfig(), rate_model=rate_model)
            _par = build_rate_model(_cfg_q).par_rate(maturity_pd, freq=2) * 100
            fixed_rate_pct = st.number_input("Fixed rate (%)", 0.0, 20.0, float(round(_par, 4)), 0.05,
                                              key="pd_rate")
        new_trade = {"type": "IRS", "notional": notional_cr * CRORE, "fixed_rate": fixed_rate_pct / 100.0,
                     "maturity": float(maturity_pd), "pay_fixed": bool(side_pay_fixed), "freq": 2}
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            notional_usd_mn = st.number_input("Notional (USD mn)", 0.5, 500.0, 10.0, 1.0, key="pd_usd_mn")
        with c2:
            side_buy_usd = st.radio("Side", ["buy USD", "sell USD"], horizontal=True,
                                     key="pd_fx_side") == "buy USD"
        with c3:
            import math as _m
            from dataclasses import replace
            _cfg_q = replace(SimulationConfig(), rate_model=rate_model)
            _mdl = build_rate_model(_cfg_q)
            _pinr = float(_mdl.zcb(_mdl.r0, 0.0, maturity_pd))
            _fair = _cfg_q.spot * _m.exp(-_cfg_q.r_usd * maturity_pd) / _pinr
            strike_pd = st.number_input("Strike (INR per USD)", 50.0, 200.0, float(round(_fair, 2)),
                                         0.1, key="pd_strike")
        new_trade = {"type": "FXFWD", "notional_usd": notional_usd_mn * 1e6, "strike": float(strike_pd),
                     "maturity": float(maturity_pd), "buy_usd": bool(side_buy_usd)}

    # Run the quote
    bundle = _cached_full_sim(int(n_paths), int(seed), rate_model)
    sim_pd, cfg_pd = bundle["sim"], bundle["cfg"]
    with st.spinner("Pricing CVA ..."):
        quote = cva_charge_bp(trades_pd, new_trade, sim_pd, cfg_pd, csa_pd, spread_pd, lgd_pd)
        alloc_base = allocate_cva_marginal(trades_pd, sim_pd, cfg_pd, csa_pd, spread_pd, lgd_pd)

    # KPI tiles
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Standalone CVA", f"{quote['standalone'] / CRORE:.4f} cr",
              help="What the new trade would cost if the CP had nothing else with us.")
    k2.metric("Incremental CVA", f"{quote['incremental'] / CRORE:.4f} cr",
              help="CVA(book + new) - CVA(book), same paths (common random numbers).")
    k3.metric("Netting benefit", f"{quote['netting_benefit'] / CRORE:.4f} cr",
              help="Standalone - incremental. Positive = the new trade is partly offset by the book.")
    unit = "bp/yr running" if quote["charge_bp_kind"] == "running" else "bp upfront"
    k4.metric("CVA charge", f"{quote['charge_bp']:+.2f} {unit}",
              help="For an IRS: incremental CVA / annuity. For FX: incremental CVA / (N_usd x S0 x exp(-r_usd T)).")

    st.caption(f"Base netting-set CVA = **{quote['base'] / CRORE:.4f} cr**. "
               f"With-new CVA = **{quote['with_new'] / CRORE:.4f} cr**.")

    st.subheader(f"Trade-level CVA allocation ({meta['name']}, existing book)")
    st.caption("Euler-style marginal allocation of the netting-set CVA. The pieces sum exactly to the "
               "base CVA shown above; a negative allocation means that trade hedges the book.")
    import pandas as _pd
    rows = []
    total_alloc = sum(alloc_base.values())
    for tid, c in sorted(alloc_base.items(), key=lambda x: -x[1]):
        rows.append({"Trade": tid, "CVA (cr)": c / CRORE,
                      "Share": c / total_alloc if total_alloc != 0 else 0.0})
    df_alloc = _pd.DataFrame(rows).set_index("Trade")
    df_alloc["Share"] = df_alloc["Share"].map("{:+.1%}".format)
    st.dataframe(df_alloc.style.format({"CVA (cr)": "{:+.5f}"}), use_container_width=True)

    with st.expander("How this is priced"):
        st.markdown("""
- **Common random numbers**. We run ONE market simulation and use it for both CVA(book) and
  CVA(book + new). The difference is a path-by-path cancellation, so the incremental number is
  stable at low path counts (far smaller Monte Carlo noise than either CVA on its own).
- **Standalone CVA**. The new trade, alone, on the same paths and CSA.
- **Netting benefit**. Standalone - incremental. Positive = the trade offsets what we already hold.
- **Charge in bp/yr**. For an IRS: incremental CVA / (notional x annuity), i.e. the running spread
  (in basis points) the bank must add to or take off the swap rate to pay for the extra credit risk.
  For an FX forward: a one-off charge quoted in bp of (N_usd x S0 x exp(-r_usd T)).
- **Trade-level allocation**. Euler split of the existing netting-set CVA: on exposed dates each
  trade gets its own value minus an equal share of posted collateral. The pieces sum EXACTLY to the
  netting-set CVA shown above.
        """.strip())
    st.stop()


# =========================================================================================
# PAGE: Bank book  (multi-counterparty aggregate)
# =========================================================================================
if page == "Bank book":
    st.title("CCR Engine: Bank book (synthetic)")
    st.markdown("Aggregate exposure and CVA across **20 counterparties / ~300 trades**. "
                "Everything shown here is derived from the SYNTHETIC book in `data/book/` "
                "(generated by `scripts/generate_book.py`); counterparty names, ratings and trade "
                "economics are illustrative.")
    if BOOK is None:
        st.error("No book found at data/book/. Run `python -m scripts.generate_book --seed 7`.")
        st.stop()

    with st.spinner("Running the bank book ..."):
        bank = cached_bank_book(int(n_paths), int(seed), rate_model, float(beta))
    per_cp, totals = bank["per_cp"], bank["totals"]

    st.caption(f"model: **{rate_model}** | paths: {int(n_paths):,} | seed: {int(seed)} | "
               f"runtime: {bank['sim_meta']['runtime_s']:.1f}s | peak RAM: {bank['sim_meta']['peak_ram_mb']:.0f} MB")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total CVA", f"{totals['cva_cr']:.2f} cr")
    k2.metric("Portfolio V today", f"{totals['v_today_cr']:.2f} cr")
    k3.metric("SA-CCR EAD (sum)", f"{totals['saccr_ead_cr']:.1f} cr")
    k4.metric("Model EAD = 1.4 x EEPE (sum)", f"{totals['model_ead_cr']:.1f} cr")

    # CVA by counterparty
    cva_sorted = per_cp.sort_values("cva_cr", ascending=False)
    fig_cva = go.Figure(go.Bar(
        x=cva_sorted["name"], y=cva_sorted["cva_cr"],
        marker_color=["#E74C3C" if k == "none" else ("#F39C12" if k == "threshold" else "#27AE60")
                      for k in cva_sorted["csa_kind"]],
        hovertext=[f"{n}<br>{s}, {r}<br>CSA: {k}" for n, s, r, k in
                   zip(cva_sorted["name"], cva_sorted["sector"], cva_sorted["rating"], cva_sorted["csa_kind"])],
    ))
    fig_cva.update_layout(title="CVA by counterparty (red = no CSA, orange = threshold, green = zero-threshold VM)",
                          xaxis_title="counterparty", yaxis_title="CVA (crore)", height=400,
                          margin=dict(l=40, r=20, t=50, b=120))
    st.plotly_chart(fig_cva, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("By rating")
        st.dataframe(by_rating(per_cp).round(3), use_container_width=True)
    with c2:
        st.subheader("By sector")
        st.dataframe(by_sector(per_cp).round(3), use_container_width=True)

    st.subheader("Top 5 CVA contributors")
    top5 = top_cva_contributors(per_cp, n=5).round(3)
    top5["share_of_cva"] = top5["share_of_cva"].map("{:.1%}".format)
    st.dataframe(top5, use_container_width=True)

    st.subheader("Per-counterparty metrics")
    st.dataframe(per_cp.round(3), use_container_width=True)

    st.caption(f"Params source: **{config.PARAM_SOURCE}** (data/calibrated_params.json + CCIL ZCYC curve)  "
               f"| SYNTHETIC book: 20 CPs, 300 trades generated by scripts/generate_book.py --seed 7")
    st.stop()


# =========================================================================================
# PAGE: Single counterparty  (the original single-CP view, with CP selector)
# =========================================================================================
metrics = cached_metrics(scenario=scenario, r0=params["r0"], a=params["a"], b=params["b"],
                         sigma=params["sigma"] * sigma_mult, spot=params["spot"],
                         sigma_fx=params["sigma_fx"] * sigma_fx_mult, r_usd=R_USD_DEFAULT, rho=params["rho"],
                         n_paths=int(n_paths), seed=int(seed), rate_model=rate_model,
                         use_collateral=use_collateral,
                         threshold_cr=float(threshold_cr), mta_cr=float(mta_cr), mpor_bd=int(mpor_bd),
                         credit_bp=float(credit_bp), lgd=float(lgd), beta=float(beta),
                         cp_id=cp_id_sel)


# ---------------------------------------------------------------- header + KPI tiles
_display_name = "ABC Steel" if cp_id_sel is None else cp_pick.split(" - ", 1)[1].split(" (")[0]
st.title(f"CCR Engine: {_display_name}")
st.markdown("Monte Carlo counterparty credit risk, CVA and Basel SA-CCR for an INR swap + FX book.")
st.caption("About: source on [github.com/Sumit642-ai/ccr-engine]"
           "(https://github.com/Sumit642-ai/ccr-engine).")
st.caption(f"Counterparty: **{_display_name}** | scenario: **{scenario}** | model: **{rate_model}** | "
           f"main case: **{metrics['main_case']}** | paths: {int(n_paths):,} | seed: {int(seed)}")

cva_main = metrics["cva"][metrics["main_case"]]
saccr_ead = metrics["saccr_ead_margined"] if use_collateral else metrics["saccr_ead_unmargined"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("V today", f"{metrics['v_today'] / CRORE:.2f} cr")
k2.metric("Peak EE", f"{metrics['peak_ee'][metrics['main_case']] / CRORE:.2f} cr")
k3.metric("Peak PFE 95%", f"{metrics['peak_pfe95'][metrics['main_case']] / CRORE:.2f} cr")
k4.metric("EPE", f"{metrics['epe'][metrics['main_case']] / CRORE:.2f} cr")

k5, k6, k7, k8 = st.columns(4)
k5.metric("CVA", f"{cva_main / CRORE:.2f} cr", help=f"= {cva_main / 1e5:.2f} lakh")
k6.metric("CS01", f"Rs {metrics['cs01']:,.0f}/bp",
          help="CVA change for a +1 bp move in the credit spread.")
k7.metric("SA-CCR EAD", f"{saccr_ead / CRORE:.2f} cr")
k8.metric("1.4 x Eff. EPE", f"{metrics['imm_eepe'] / CRORE:.2f} cr")

st.caption(f"Monte Carlo with {int(n_paths):,} paths; figures move slightly with path count. "
           f"Headline results use 10,000 paths.")


# ---------------------------------------------------------------- charts
def _plot_ee_pfe(profile_df: pd.DataFrame, title: str) -> go.Figure:
    """Chart 1: EE and 5/95% PFE band over time for the main case."""
    t = profile_df["time"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=profile_df["PFE95"] / CRORE, name="PFE 95%",
                             line=dict(color="#2E86DE", width=2.4)))
    fig.add_trace(go.Scatter(x=t, y=profile_df["EE"] / CRORE, name="EE",
                             line=dict(color="#E74C3C", width=2.4)))
    fig.update_layout(title=title, xaxis_title="years", yaxis_title="crore", height=350,
                      margin=dict(l=40, r=20, t=50, b=40), legend=dict(orientation="h", y=1.1))
    return fig


def _plot_ee_three_cases(profiles: dict, main: str) -> go.Figure:
    """Chart 2: EE for no netting, netted, netted+collateral; the sidebar's selected main case is thicker."""
    colours = {"No netting": "#95A5A6", "Netted": "#F39C12", "Netted + collateral": "#E74C3C"}
    fig = go.Figure()
    for name, p in profiles.items():
        fig.add_trace(go.Scatter(x=p["time"], y=p["EE"] / CRORE, name=name,
                                 line=dict(color=colours[name], width=3.0 if name == main else 1.8)))
    fig.update_layout(title="EE by case", xaxis_title="years", yaxis_title="crore",
                      height=350, margin=dict(l=40, r=20, t=50, b=40), legend=dict(orientation="h", y=1.1))
    return fig


def _plot_cva_by_year(by_year: pd.DataFrame) -> go.Figure:
    """Chart 3: CVA contribution per year for the main case."""
    fig = go.Figure(go.Bar(x=by_year["year"], y=by_year["cva"] / CRORE,
                           text=[f"{s:.0%}" for s in by_year["share"]], textposition="outside",
                           marker_color="#2E86DE"))
    fig.update_layout(title="CVA by year", xaxis_title="year", yaxis_title="crore",
                      height=350, margin=dict(l=40, r=20, t=50, b=40))
    return fig


def _plot_wwr_curve(wwr_curve: dict, selected_beta: float, selected_cva: float,
                    cir_curve: dict | None = None, selected_rho: float | None = None,
                    model: str = "beta dial") -> go.Figure:
    """Chart 4: CVA vs the WWR dial. Shows the beta curve and, when available, the CIR++ rho curve
    on a secondary x-axis. The red X marks whichever model is active in the sidebar."""
    betas = list(wwr_curve)
    fig = go.Figure(go.Scatter(x=betas, y=[v / CRORE for v in wwr_curve.values()], mode="lines+markers",
                               name="beta dial", line=dict(color="#8E44AD", width=2.4),
                               marker=dict(size=9), xaxis="x"))
    if cir_curve:
        rhos = list(cir_curve)
        fig.add_trace(go.Scatter(x=rhos, y=[v / CRORE for v in cir_curve.values()], mode="lines+markers",
                                 name="CIR++ (rho)", line=dict(color="#16A085", width=2.4, dash="dash"),
                                 marker=dict(size=9), xaxis="x2"))
    if model == "CIR++" and selected_rho is not None:
        fig.add_trace(go.Scatter(x=[selected_rho], y=[selected_cva / CRORE], mode="markers",
                                 name=f"selected rho = {selected_rho:+.2f}",
                                 marker=dict(size=14, color="#E74C3C", symbol="x", line=dict(width=2)),
                                 xaxis="x2"))
    else:
        fig.add_trace(go.Scatter(x=[selected_beta], y=[selected_cva / CRORE], mode="markers",
                                 name=f"selected beta = {selected_beta:+.1f}",
                                 marker=dict(size=14, color="#E74C3C", symbol="x", line=dict(width=2)),
                                 xaxis="x"))
    fig.update_layout(title="CVA vs WWR dial (beta dial vs CIR++ rho)",
                      xaxis=dict(title="beta (dial)", range=[-1.05, 1.05]),
                      xaxis2=dict(title="rho (CIR++)", overlaying="x", side="top",
                                  range=[-0.55, 0.55]),
                      yaxis_title="crore", height=380, margin=dict(l=40, r=20, t=70, b=40),
                      legend=dict(orientation="h", y=1.18))
    return fig


col_a, col_b = st.columns(2)
col_a.plotly_chart(_plot_ee_pfe(metrics["profiles"][metrics["main_case"]], "EE & PFE95 over time"),
                   use_container_width=True)
col_b.plotly_chart(_plot_ee_three_cases(metrics["profiles"], metrics["main_case"]),
                   use_container_width=True)

col_c, col_d = st.columns(2)
col_c.plotly_chart(_plot_cva_by_year(metrics["by_year"]), use_container_width=True)
_wwr_selected_val = (metrics["cir_curve"].get(float(rho_cir)) if wwr_model == "CIR++"
                     else metrics["wwr_selected"])
col_d.plotly_chart(_plot_wwr_curve(metrics["wwr_curve"], float(beta), _wwr_selected_val,
                                    cir_curve=metrics["cir_curve"],
                                    selected_rho=float(rho_cir), model=wwr_model),
                   use_container_width=True)
_feller = metrics["cir_feller"]
st.caption(f"CIR++ params: kappa={_feller['params']['kappa']}, theta={_feller['params']['theta']:.4f}, "
           f"sigma_l={_feller['params']['sigma_l']}, y0={_feller['params']['y0']:.4f}; "
           f"Feller 2*k*theta - sigma_l^2 = {_feller['slack']:+.4f} "
           f"({'satisfied (y>0 strictly)' if _feller['satisfied'] else 'VIOLATED - full-truncation clamp used'}).")


# ---------------------------------------------------------------- tables
st.subheader("SA-CCR breakdown")
st.caption("All amounts in crore, except the multiplier.")
st.dataframe(metrics["saccr_breakdown"].round(4), use_container_width=True)

st.subheader("Trades (today)")
# Em-dash in the TOTAL row for the columns that do not apply to a portfolio-level entry.
_trades_fmt = {"Notional (cr)": "{:.4f}", "Key rate (%)": "{:.4f}", "Maturity (y)": "{:.1f}",
               "V today (cr)": "{:.4f}"}
st.dataframe(metrics["trades_table"].style.format(_trades_fmt, na_rep="—"), use_container_width=True)


# ---------------------------------------------------------------- expanders
with st.expander("How it works"):
    st.markdown("""
- **Simulation.** INR short rate follows the Vasicek model (`dr = a (b - r) dt + sigma dW`); USD/INR
  follows GBM with drift equal to `r_INR - r_USD` and FX vol `sigma_fx`. The two shocks are correlated
  by `rho`. The grid is monthly with a lookback date added `MPOR` business days before each monthly
  date, so collateral based on `V(t - MPOR)` is simulated, not interpolated.
- **Revaluation.** Every trade is priced on every path and date using the Vasicek closed-form bond
  price. Swaps are valued just before each coupon so the coupon due that day is still in the value.
  FX forwards use their standard formula.
- **Exposure.** `EE(t) = mean over paths of max(V, 0)`; `PFE95(t)` = 95th percentile of the same. Three
  cases: no netting (sum of positives per trade), netted (positive part of the net value), netted +
  collateral (positive part of net minus collateral held, using the lookback value).
- **CVA.** `CVA = LGD * sum of EE_disc(t_i) * PD(t_{i-1}, t_i)`, with `PD = S(t_{i-1}) - S(t_i)` from
  the flat hazard `lambda = spread / LGD`. Wrong-way risk ties the path-wise hazard to the rate on
  that path, and `c(t)` is solved date by date so the AVERAGE survival still matches `exp(-lambda t)`.
- **CIR++ wrong-way risk.** A stochastic default intensity
  `lambda(t) = y(t) + phi(t)` with
  `dy = kappa (theta - y) dt + sigma_l sqrt(y) dW_lambda` and
  `corr(dW_lambda, dW_rate) = rho`. The Brigo-Mercurio shift `phi(t) = lam t + ln P_CIR(0, t)`
  pins the average survival to `exp(-lam t)`; `rho` is the dial. This is a *model*, not a stress
  dial: `rho = 0` recovers the independent CVA within MC error.
- **SA-CCR.** Basel CRE52: `EAD = 1.4 (RC + multiplier x AddOn)`. IR add-on uses supervisory duration
  per bucket and the 1.4/0.6 correlations; FX add-on is 4% of the sum of adjusted notionals (one
  USD/INR hedging set). Margined RC has a floor of `TH + MTA - NICA`; margined EAD is capped at the
  unmargined EAD.
    """.strip())

with st.expander("Assumptions & limitations"):
    st.markdown("""
- **Vasicek fitted to one series, not the whole curve.** `a`, `b`, `sigma` come from the OECD India
  3-month interbank rate (FRED series INDIR3TIB01STM) as a short-rate proxy. We discount every trade
  with the Vasicek bond price at `r0`; a multi-factor or SABR fit would price the curve better.
- **Historical calibration.** Standard errors are large on 15 years of monthly data, especially for
  `a` (plus/minus ~0.2). The real `a` is likely lower; results do not change direction.
- **Flat credit curve.** A single spread, flat in time, with 60% LGD. No ratings migration.
- **`beta` is a stress dial, not a calibrated correlation.** Raising `beta` shows the sensitivity of
  CVA to wrong-way risk; a positive `beta` would need a credit-rate joint model to calibrate.
- **CIR++ is a proper joint model but still uses illustrative parameters.** `kappa`, `theta`, `sigma_l`
  and `rho` are set by eye (spread vol ~40-60%/y, widening with rating from AAA to B). Real
  calibration would use a history of Indian corporate bond or CDS spreads by rating. `rho` is then
  the **correlation of the standardised model innovations** of the short rate and the log-intensity
  (or log-spread) — the innovation of an AR(1) / CIR fit on each series, standardised to unit
  variance — **not** regression residuals. `sigma_l` comes from the vol of those spread innovations,
  `kappa` from the mean-reversion speed of the spread series. The model beats the beta dial because
  `rho = 0` returns the independent CVA (unlike `beta = 0` which only approximately matches),
  intensity stays non-negative by construction (Feller + Brigo-Mercurio phi >= 0), and the stress
  has a time-series interpretation.
- **Why CIR++ WWR is milder than the beta dial.** In any intensity model with a lognormal-like spread
  process, WWR is bounded by the **spread volatility**: the hazard rate cannot deviate from its
  deterministic mean by more than a few times `sigma_l * sqrt(dt)` per step, so CVA uplift
  saturates even at `rho = +1`. The beta dial has no such bound — it multiplicatively scales the
  hazard by `exp(beta * z_rate)` with no cap. For severe WWR in practice (sovereign-financial
  linkages, commodity-producer <-> oil-price), **jump-diffusion intensity or copula models** are
  needed; CIR++ captures the direction and the first-order size but under-reports tail WWR.
- **Monthly margining.** The CSA is applied on the monthly grid with a `MPOR`-shifted value. Real
  daily margining would reduce exposure further.
- **One counterparty, one netting set.** No CCP, no multi-counterparty aggregation.
- **R_USD is a flat input** (0.045 by default); not calibrated here.
    """.strip())


# ---------------------------------------------------------------- footer
st.divider()
sources = DEFAULTS.get("data_sources", {})
footer = [f"Params source: **{config.PARAM_SOURCE}** (data/calibrated_params.json + CCIL ZCYC curve)"]
if DEFAULTS["source"] == "calibrated":
    footer.append(f"Data as of: **{DEFAULTS.get('calibration_date', '?')}**")
    footer.append(f"last rate: {DEFAULTS.get('last_rate_date', '?')}")
    footer.append(f"last FX: {DEFAULTS.get('last_fx_date', '?')}")
for kind, s in sources.items():
    footer.append(f"[{kind}]({s['url']}) - {s['source']}")
st.caption(" | ".join(footer))
