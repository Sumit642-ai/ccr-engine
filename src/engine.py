"""Computation core used by the Streamlit app and tests (no Streamlit dependency).

Two stages so the UI can cache each separately:
    run_simulation     : slow (seconds) - simulate rates + FX, revalue every trade on every path and date.
    compute_metrics    : fast (tens of ms) given the sim - exposure, CVA, SA-CCR, trade and SA-CCR tables.

Credit-only changes (spread, LGD, beta) and CSA changes (collateral on/off, threshold, MTA) do NOT need
a re-simulation; only compute_metrics re-runs. All amounts in rupees.
"""
from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.credit_model import CIRParams, cva_cir, feller_condition, pathwise_survival_cir
from src.cva import (cs01, cva_by_bucket, cva_independent, cva_wrong_way, hazard_rate, total_notional)
from src.exposure import (effective_ee, effective_epe, epe, exposure_cases, profile,
                          values_on_main_and_lookback)
from src.revalue import (build_trades, price_portfolio_vasicek, revalue_portfolio, stochastic_discount)
from src.saccr import (ALPHA, imm_style_ead, saccr_ead, saccr_netting_set, saccr_trade_table)
from src.simulate import simulate_all


WWR_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)
RHO_GRID = (-0.5, -0.25, 0.0, 0.25, 0.5)   # CIR++ correlation grid for the stochastic-intensity WWR model


@contextlib.contextmanager
def _patched_trades(trades: dict[str, dict]):
    """Swap config.TRADES in place so functions that read it (price_portfolio_vasicek, saccr_trade_table) see the right book."""
    original = config.TRADES
    config.TRADES = trades
    try:
        yield
    finally:
        config.TRADES = original


def run_simulation(scenario: str, r0: float, a: float, b: float, sigma: float, spot: float,
                   sigma_fx: float, r_usd: float, rho: float, n_paths: int, seed: int,
                   rate_model: str | None = None) -> dict[str, Any]:
    """Build the trades for the scenario, simulate (with the MPOR lookback grid) and revalue every trade.

    `rate_model` picks the short-rate model ("vasicek" or "hull_white"); if None, we use the module-level
    config.RATE_MODEL default. Returns a self-contained dict with every numpy array the metrics step
    needs: monthly main-date values, lookback-date values, the time grid, discount factors, simulated
    rates, trade ids, the trade dict, and today's portfolio value under the chosen model (in rupees).
    """
    cfg = SimulationConfig(r0=r0, a=a, b=b, sigma=sigma, spot=spot, sigma_fx=sigma_fx, r_usd=r_usd, rho=rho,
                           n_paths=n_paths, seed=seed,
                           rate_model=rate_model if rate_model is not None else config.RATE_MODEL)
    trades = build_trades(scenario, cfg)
    with _patched_trades(trades):
        v_today = float(price_portfolio_vasicek(cfg).iloc[-1]["vasicek_cr"]) * CRORE
        sim = simulate_all(cfg, mpor=MPOR_YEARS)
        values, ids = revalue_portfolio(sim, cfg)
    v_main, v_look = values_on_main_and_lookback(values, sim)
    times_main = sim["time"][sim["main_idx"]]
    disc_main = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    rates_main = sim["rates"][:, sim["main_idx"]]
    return {"v_main": v_main, "v_look": v_look, "times": times_main, "disc": disc_main, "rates": rates_main,
            "ids": ids, "trades": trades, "v_today": v_today, "values_all": values[:, 0, :],
            "scenario": scenario, "rate_model": cfg.rate_model,
            "z_rate": sim["z_rate"], "sim_time": sim["time"],
            "cfg_params": {"spot": spot, "r_usd": r_usd}}


def run_simulation_for_trades(trades: dict[str, dict], r0: float, a: float, b: float, sigma: float,
                               spot: float, sigma_fx: float, r_usd: float, rho: float, n_paths: int,
                               seed: int, rate_model: str | None = None) -> dict[str, Any]:
    """Like run_simulation, but with a pre-built `trades` dict (skips build_trades).

    Used by the app's single-CP drill-down so it can price any counterparty's book from
    data/book/ without going through the at_market / legacy_7pct_book machinery.
    """
    cfg = SimulationConfig(r0=r0, a=a, b=b, sigma=sigma, spot=spot, sigma_fx=sigma_fx, r_usd=r_usd, rho=rho,
                           n_paths=n_paths, seed=seed,
                           rate_model=rate_model if rate_model is not None else config.RATE_MODEL)
    with _patched_trades(trades):
        v_today = float(price_portfolio_vasicek(cfg).iloc[-1]["vasicek_cr"]) * CRORE
        sim = simulate_all(cfg, mpor=MPOR_YEARS)
        values, ids = revalue_portfolio(sim, cfg)
    v_main, v_look = values_on_main_and_lookback(values, sim)
    times_main = sim["time"][sim["main_idx"]]
    disc_main = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    rates_main = sim["rates"][:, sim["main_idx"]]
    return {"v_main": v_main, "v_look": v_look, "times": times_main, "disc": disc_main, "rates": rates_main,
            "ids": ids, "trades": trades, "v_today": v_today, "values_all": values[:, 0, :],
            "scenario": "custom", "rate_model": cfg.rate_model,
            "z_rate": sim["z_rate"], "sim_time": sim["time"],
            "cfg_params": {"spot": spot, "r_usd": r_usd}}


def _cir_curve(sim: dict[str, Any], E_main: np.ndarray, D_main: np.ndarray,
               times_main: np.ndarray, lam: float, lgd: float,
               cir: CIRParams) -> tuple[dict[float, float], dict[str, Any]]:
    """Evaluate the CIR++ CVA for each rho in RHO_GRID (shared rate paths, CRN).

    The CIR process is simulated on the FULL (possibly uneven) grid that drove the rates, using the
    stored z_rate shocks so corr(dW_lambda, dW_rate) = rho is exact; survivals are then read on the
    monthly main dates. Returns (rho -> CVA in rupees, feller-condition info).
    """
    t_full, z_rate = sim["sim_time"], sim["z_rate"]
    main_idx = np.searchsorted(t_full, times_main)                       # main dates inside the full grid
    kappa, theta = cir.kappa, (lam if cir.theta is None else cir.theta)
    ok, value = feller_condition(kappa, theta, cir.sigma_l)
    feller = {"satisfied": bool(ok), "slack": float(value),
              "params": {"kappa": kappa, "theta": theta, "sigma_l": cir.sigma_l,
                         "y0": (lam if cir.y0 is None else cir.y0)}}
    curve: dict[float, float] = {}
    for rho_ in RHO_GRID:
        cir_rho = CIRParams(kappa=cir.kappa, theta=cir.theta, sigma_l=cir.sigma_l, y0=cir.y0, rho=rho_)
        S_full, _ = pathwise_survival_cir(t_full, z_rate, cir_rho, lam)
        S_main = S_full[:, main_idx]
        curve[rho_] = cva_cir(E_main, D_main, times_main, S_main, lgd)
    return curve, feller


def compute_metrics(sim: dict[str, Any], use_collateral: bool, threshold: float, mta: float, mpor_bd: int,
                    credit_spread: float, lgd: float, beta: float,
                    cir: CIRParams | None = None) -> dict[str, Any]:
    """Exposure profiles, CVA (independent and wrong-way), CS01, SA-CCR, and the dashboard tables.

    Collateral off means the main case is "Netted" (threshold used for the collateralised case is left
    as given; the main case just skips it). All three cases (no netting / netted / netted + collateral)
    are always computed for the comparison chart. The SA-CCR add-on and multiplier do not depend on
    credit inputs, so the SA-CCR number is sensitive only to V today and the CSA inputs.
    """
    v_main, v_look = sim["v_main"], sim["v_look"]
    times, disc, rates = sim["times"], sim["disc"], sim["rates"]
    trades, V = sim["trades"], sim["v_today"]
    main_case = "Netted + collateral" if use_collateral else "Netted"
    cases = exposure_cases(v_main, v_look, threshold, mta)
    profiles = {k: profile(e, times, disc) for k, e in cases.items()}
    lam = hazard_rate(credit_spread, lgd)
    ee_main = profiles[main_case]["EE"].to_numpy()
    ee_disc_main = profiles[main_case]["EE_disc"].to_numpy()
    cva = {k: cva_independent(profiles[k]["EE_disc"].to_numpy(), times, lam, lgd) for k in profiles}
    by_year = cva_by_bucket(ee_disc_main, times, lam, lgd)
    wwr_curve = {b_: cva_wrong_way(cases[main_case], disc, rates, times, lam, lgd, b_) for b_ in WWR_GRID}
    wwr_selected = (wwr_curve[beta] if beta in wwr_curve
                    else cva_wrong_way(cases[main_case], disc, rates, times, lam, lgd, beta))
    # ---- CIR++ stochastic-intensity WWR: a rho-grid of CVA using the same rate paths (CRN).
    cir_params = cir if cir is not None else CIRParams()
    cir_curve, cir_feller = _cir_curve(sim, cases[main_case], disc, times, lam, lgd, cir_params)
    saccr_kwargs = dict(trades=trades, V=V, C=0.0, nica=0.0, threshold=threshold, mta=mta,
                        mpor_bd=mpor_bd, spot=sim["cfg_params"]["spot"])
    sac_u = saccr_netting_set(margined=False, **saccr_kwargs)
    sac_m = saccr_netting_set(margined=True, **saccr_kwargs)
    saccr_final_m = saccr_ead(margined=True, **saccr_kwargs)
    return {
        "main_case": main_case, "profiles": profiles, "cases": cases, "times": times, "trades": trades,
        "v_today": V,
        # scalars for the KPI tiles (rupees)
        "peak_ee": {k: p["EE"].max() for k, p in profiles.items()},
        "peak_pfe95": {k: p["PFE95"].max() for k, p in profiles.items()},
        "epe": {k: epe(p["EE"].to_numpy(), times) for k, p in profiles.items()},
        "eepe": {k: effective_epe(p["EE"].to_numpy(), times) for k, p in profiles.items()},
        "effective_ee": {k: effective_ee(p["EE"].to_numpy()) for k, p in profiles.items()},
        "cva": cva, "wwr_curve": wwr_curve, "wwr_selected": wwr_selected,
        "cir_curve": cir_curve, "cir_feller": cir_feller, "cir_params": cir_params,
        "cs01": cs01(ee_disc_main, times, credit_spread, lgd),
        "by_year": by_year,
        # SA-CCR
        "saccr_unmargined": sac_u, "saccr_margined": sac_m,
        "saccr_ead_unmargined": sac_u["ead"], "saccr_ead_margined": saccr_final_m,
        "imm_eepe": ALPHA * effective_epe(profiles[main_case]["EE"].to_numpy(), times),
        # tables
        "saccr_breakdown": saccr_breakdown_table(sac_u, sac_m, saccr_final_m, V),
        "trades_table": trades_today_table(sim),
        "notional_total": total_notional(sim["cfg_params"]["spot"]),
    }


def saccr_breakdown_table(sac_u: dict, sac_m: dict, final_margined: float, V: float) -> pd.DataFrame:
    """One-page SA-CCR breakdown: IR bucket D's, FX, add-ons, RC, multiplier, PFE, EAD; crore throughout."""
    rows = {
        "IR bucket 2 (1-5y) D2": (sac_u["D2"] / CRORE, sac_m["D2"] / CRORE),
        "IR bucket 3 (>5y) D3": (sac_u["D3"] / CRORE, sac_m["D3"] / CRORE),
        "IR effective notional EN": (sac_u["EN"] / CRORE, sac_m["EN"] / CRORE),
        "Add-on IR (0.5% x EN)": (sac_u["addon_ir"] / CRORE, sac_m["addon_ir"] / CRORE),
        "FX net notional": (sac_u["fx_sum"] / CRORE, sac_m["fx_sum"] / CRORE),
        "Add-on FX (4% x |sum D|)": (sac_u["addon_fx"] / CRORE, sac_m["addon_fx"] / CRORE),
        "Aggregate add-on": (sac_u["addon"] / CRORE, sac_m["addon"] / CRORE),
        "V today (netted)": (V / CRORE, V / CRORE),
        "RC": (sac_u["rc"] / CRORE, sac_m["rc"] / CRORE),
        "Multiplier": (sac_u["multiplier"], sac_m["multiplier"]),
        "PFE": (sac_u["pfe"] / CRORE, sac_m["pfe"] / CRORE),
        "EAD before cap = 1.4 x (RC + PFE)": (sac_u["ead"] / CRORE, sac_m["ead"] / CRORE),
        "EAD (margined capped at unmargined)": (sac_u["ead"] / CRORE, final_margined / CRORE),
    }
    return pd.DataFrame(rows, index=["Unmargined", "Margined"]).T


def trades_today_table(sim: dict) -> pd.DataFrame:
    """Per-trade view: notional/strike, side, maturity, V today in crore. Includes a netted-total row."""
    rows = []
    v = sim["values_all"][0] / CRORE
    for j, tid in enumerate(sim["ids"]):
        t = sim["trades"][tid]
        if t["type"] == "IRS":
            rows.append({"Trade": tid, "Type": "IRS", "Notional (cr)": t["notional"] / CRORE,
                         "Key rate (%)": t["fixed_rate"] * 100, "Maturity (y)": t["maturity"],
                         "Side": "pay fixed" if t["pay_fixed"] else "receive fixed", "V today (cr)": v[j]})
        else:
            rows.append({"Trade": tid, "Type": "FXFWD", "Notional (cr)": t["notional_usd"] * sim["cfg_params"]["spot"] / CRORE,
                         "Key rate (%)": t["strike"], "Maturity (y)": t["maturity"],
                         "Side": "buy USD" if t["buy_usd"] else "sell USD", "V today (cr)": v[j]})
    rows.append({"Trade": "TOTAL (netted)", "Type": "", "Notional (cr)": np.nan, "Key rate (%)": np.nan,
                 "Maturity (y)": np.nan, "Side": "", "V today (cr)": v.sum()})
    return pd.DataFrame(rows).set_index("Trade")
