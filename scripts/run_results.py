"""Produce the single results table for Week 7: placeholder vs calibrated inputs.

Run with:
    PYTHONPATH=. venv/Scripts/python.exe scripts/run_results.py

Run scripts/download_data.py first to populate data/india_3m_rate.csv and data/usdinr_daily.csv.
Synthetic demo files live in data/demo/ and are ignored by the loader.
so the run is reproducible later.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.calibrate import calibrate_all, calibration_report
from src.config import (CRORE, CREDIT_SPREAD, LGD, MPOR_YEARS, PLACEHOLDER, SimulationConfig, fair_forward)
from src.cva import (cs01, cva_by_bucket, cva_independent, cva_wrong_way, hazard_rate)
from src.exposure import (effective_epe, epe, exposure_cases, profile, values_on_main_and_lookback)
from src.revalue import (build_trades, par_rate_vasicek, price_portfolio_vasicek, revalue_portfolio,
                         stochastic_discount)
from src.saccr import imm_style_ead, saccr_ead
from src.simulate import simulate_all


def _simulation_config(params: dict) -> SimulationConfig:
    """SimulationConfig where every model input matches params (r0, a, b, sigma, spot, sigma_fx, rho)."""
    return SimulationConfig(r0=params["r0"], a=params["a"], b=params["b"], sigma=params["sigma"],
                            spot=params["spot"], sigma_fx=params["sigma_fx"], rho=params["rho"])


def _patched_trades(trades):
    """Context manager: swap config.TRADES in place for price_portfolio_vasicek and saccr_ead to see them."""
    import contextlib
    @contextlib.contextmanager
    def ctx():
        original = config.TRADES
        config.TRADES = trades
        try:
            yield
        finally:
            config.TRADES = original
    return ctx()


def _one_run(name: str, params: dict, scenario: str) -> tuple[dict[str, float], pd.DataFrame]:
    """Run the full pipeline for one parameter set + book scenario; return (scalars, CVA-by-year)."""
    cfg = _simulation_config(params)
    trades = build_trades(scenario, cfg)
    with _patched_trades(trades):
        v_today_df = price_portfolio_vasicek(cfg)
        sim = simulate_all(cfg, mpor=MPOR_YEARS)
        values, _ = revalue_portfolio(sim, cfg)
        v_main, v_look = values_on_main_and_lookback(values, sim)
        t = sim["time"][sim["main_idx"]]
        disc = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
        rates = sim["rates"][:, sim["main_idx"]]
        cases = exposure_cases(v_main, v_look, config.CSA["threshold"], config.CSA["mta"])
        profiles = {k: profile(cases[k], t, disc) for k in cases}
        lam = hazard_rate(CREDIT_SPREAD, LGD)
        V_today = v_today_df.iloc[-1]["vasicek_cr"] * CRORE
        main = "Netted + collateral"
        ee = profiles[main]["EE"].to_numpy()
        ee_disc = profiles[main]["EE_disc"].to_numpy()
        out = {
            "Portfolio V today (cr)": V_today / CRORE,
            "Peak EE no netting (cr)": profiles["No netting"]["EE"].max() / CRORE,
            "Peak EE netted (cr)": profiles["Netted"]["EE"].max() / CRORE,
            "Peak EE netted+collat (cr)": ee.max() / CRORE,
            "Peak PFE95 netted+collat (cr)": profiles[main]["PFE95"].max() / CRORE,
            "EPE netted+collat (cr)": epe(ee, t) / CRORE,
            "Effective EPE 1y, netted (cr)": effective_epe(profiles["Netted"]["EE"].to_numpy(), t) / CRORE,
            "Effective EPE 1y, netted+collat (cr)": effective_epe(ee, t) / CRORE,
            "CVA no netting (cr)": cva_independent(profiles["No netting"]["EE_disc"].to_numpy(), t, lam, LGD) / CRORE,
            "CVA netted (cr)": cva_independent(profiles["Netted"]["EE_disc"].to_numpy(), t, lam, LGD) / CRORE,
            "CVA netted+collat (cr)": cva_independent(ee_disc, t, lam, LGD) / CRORE,
            "CS01 netted+collat (cr / bp)": cs01(ee_disc, t, CREDIT_SPREAD, LGD) / CRORE,
            "CVA beta=0.5 netted+collat (cr)": cva_wrong_way(cases[main], disc, rates, t, lam, LGD, 0.5) / CRORE,
            "CVA beta=1.0 netted+collat (cr)": cva_wrong_way(cases[main], disc, rates, t, lam, LGD, 1.0) / CRORE,
            "SA-CCR unmargined EAD (cr)": saccr_ead(trades, V_today, False, threshold=config.CSA["threshold"],
                                                   mta=config.CSA["mta"], mpor_bd=config.CSA["mpor_days"],
                                                   spot=params["spot"]) / CRORE,
            "SA-CCR margined EAD (cr)": saccr_ead(trades, V_today, True, threshold=config.CSA["threshold"],
                                                 mta=config.CSA["mta"], mpor_bd=config.CSA["mpor_days"],
                                                 spot=params["spot"]) / CRORE,
            "1.4 x Eff. EPE, netted (cr)": imm_style_ead(effective_epe(profiles["Netted"]["EE"].to_numpy(), t)) / CRORE,
            "1.4 x Eff. EPE, netted+collat (cr)": imm_style_ead(effective_epe(ee, t)) / CRORE,
        }
        by_year = cva_by_bucket(ee_disc, t, lam, LGD)
        by_year["cva_cr"] = by_year["cva"] / CRORE
        return out, by_year[["year", "cva_cr", "share"]]


def _par_rate_table(cfg: SimulationConfig, at_market_trades: dict, legacy_trades: dict) -> pd.DataFrame:
    """Today's Vasicek par rates for T1/T2/T3 and the fixed rate each swap uses in both scenarios."""
    side = {"T1": "bank pays", "T2": "bank receives", "T3": "bank pays"}
    rows = []
    for tid in ("T1", "T2", "T3"):
        m = at_market_trades[tid]["maturity"]
        rows.append({"Trade": tid, "Maturity (y)": m, "Side": side[tid],
                     "Today's par (%)": par_rate_vasicek(m, cfg) * 100,
                     "Spread (bp)": config.SPREAD_OVER_PAR[tid] * 1e4,
                     "at_market fixed (%)": at_market_trades[tid]["fixed_rate"] * 100,
                     "legacy fixed (%)": legacy_trades[tid]["fixed_rate"] * 100})
    return pd.DataFrame(rows).set_index("Trade")


def main(data_dir: Path | None = None) -> None:
    data_dir = data_dir or config.DATA_DIR
    print(f"Params source: {config.PARAM_SOURCE} (data/calibrated_params.json + CCIL ZCYC curve)")
    calibrated = calibrate_all(r0_override=config.R0_OVERRIDE)
    placeholder = {**PLACEHOLDER}
    runs = [("Placeholder", placeholder, "legacy_7pct_book"),
            ("Real + at_market", calibrated, "at_market"),
            ("Real + legacy", calibrated, "legacy_7pct_book")]
    scalars = {}
    year_tables = {}
    for name, params, scenario in runs:
        scalars[name], year_tables[name] = _one_run(name, params, scenario)
    rows = pd.DataFrame(scalars)
    cva_year = pd.DataFrame({name: year_tables[name]["cva_cr"].to_numpy() for name in year_tables},
                            index=year_tables["Placeholder"]["year"].to_numpy())
    cva_year.index.name = "year"
    cva_year.loc["Total"] = cva_year.sum(numeric_only=True)

    cfg_calib = _simulation_config(calibrated)
    trades_at_market = build_trades("at_market", cfg_calib)
    trades_legacy = build_trades("legacy_7pct_book", cfg_calib)

    print("\n== Calibration report (standard error for every parameter) ==")
    print(calibration_report(calibrated).round(6).to_string())
    print("\n== Today's Vasicek par rates and the swap fixed rates (both scenarios) ==")
    print(_par_rate_table(cfg_calib, trades_at_market, trades_legacy).round(4).to_string())
    print(f"\n== SA-CCR multiplier check for the calibrated legacy book ==")
    saccr_legacy = _saccr_detail(calibrated, "legacy_7pct_book")
    for k, v in saccr_legacy.items():
        print(f"  {k}: {v}")
    print("\n== Results: 3 scenarios ==")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:,.4f}".format):
        print(rows.to_string())
    print("\n== CVA by year, netted + collateral (crore) ==")
    with pd.option_context("display.float_format", "{:,.4f}".format):
        print(cva_year.to_string())


def _saccr_detail(params: dict, scenario: str) -> dict[str, str]:
    """Pull V, AddOn, multiplier, PFE and EAD out of the SA-CCR calc for one scenario."""
    cfg = _simulation_config(params)
    trades = build_trades(scenario, cfg)
    with _patched_trades(trades):
        V = float(price_portfolio_vasicek(cfg).iloc[-1]["vasicek_cr"]) * CRORE
    from src.saccr import saccr_netting_set
    res = saccr_netting_set(trades, V, margined=False, threshold=config.CSA["threshold"],
                            mta=config.CSA["mta"], mpor_bd=config.CSA["mpor_days"], spot=params["spot"])
    return {"V today (cr)": f"{V / CRORE:.4f}", "AddOn (cr)": f"{res['addon'] / CRORE:.4f}",
            "multiplier": f"{res['multiplier']:.4f}", "PFE (cr)": f"{res['pfe'] / CRORE:.4f}",
            "EAD (cr)": f"{res['ead'] / CRORE:.4f}"}


if __name__ == "__main__":
    main()
