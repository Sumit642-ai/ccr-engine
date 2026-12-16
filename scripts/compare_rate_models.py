"""Side-by-side table: Vasicek vs Hull-White for the current INR curve.

Reports per trade: today's value, plus portfolio-level 10y yield vs market, peak EE, PFE95,
EPE, CVA (independent, main case) and SA-CCR EAD. Run with:
    python -m scripts.compare_rate_models
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE, LGD, MPOR_YEARS, SPREAD_OVER_PAR, SimulationConfig
from src.curve import default_curve, describe_curve
from src.engine import compute_metrics, run_simulation
from src.rate_model import build_rate_model
from src.revalue import build_trades


SCENARIO = "at_market"
N_PATHS = 4000


def _run(model_name: str) -> dict:
    sim_cfg = SimulationConfig(n_paths=N_PATHS, rate_model=model_name)
    sim = run_simulation(SCENARIO, r0=sim_cfg.r0, a=sim_cfg.a, b=sim_cfg.b, sigma=sim_cfg.sigma,
                         spot=sim_cfg.spot, sigma_fx=sim_cfg.sigma_fx, r_usd=sim_cfg.r_usd,
                         rho=sim_cfg.rho, n_paths=N_PATHS, seed=sim_cfg.seed, rate_model=model_name)
    metrics = compute_metrics(sim, use_collateral=True,
                              threshold=config.CSA["threshold"], mta=config.CSA["mta"],
                              mpor_bd=config.CSA["mpor_days"], credit_spread=config.CREDIT_SPREAD,
                              lgd=LGD, beta=0.0)
    return {"sim": sim, "metrics": metrics}


def _reconcile_swaps() -> pd.DataFrame:
    """Per-swap reconciliation under each model: par rate, actual rate, spread, side, PV in crore.

    This is the diagnostic that pinned the FX-strike bug: for swaps the PV at t=0 is exactly
    N * A * sign * spread, so if the numbers line up here but the portfolio total doesn't, the bug
    must be on the FX side.
    """
    rows = []
    for model_name in ("vasicek", "hull_white"):
        cfg = SimulationConfig(n_paths=1, rate_model=model_name)
        trades = build_trades("at_market", cfg)
        model = build_rate_model(cfg)
        for tid, spread in SPREAD_OVER_PAR.items():
            t = trades[tid]
            tau = 1.0 / int(t["freq"])
            n = int(round(t["maturity"] / tau))
            pay_times = tau * np.arange(1, n + 1)
            dfs = np.array([float(model.zcb(model.r0, 0.0, tp)) for tp in pay_times])
            annuity = tau * dfs.sum()
            sign = 1.0 if not t["pay_fixed"] else -1.0
            pv_cr = t["notional"] * sign * spread * annuity / CRORE
            rows.append({"Model": model_name, "Trade": tid,
                         "Par rate (%)": model.par_rate(t["maturity"]) * 100,
                         "Fixed rate (%)": t["fixed_rate"] * 100,
                         "Spread (bp)": spread * 1e4,
                         "Side": "pay fixed" if t["pay_fixed"] else "receive fixed",
                         "PV (cr)": pv_cr})
    return pd.DataFrame(rows)


def _curve_banner(curve, data_dir: Path) -> None:
    """Report which file the curve was loaded from, its method, and zero rates at standard tenors."""
    import json
    ccil = sorted(data_dir.glob("ccil_nss_[0-9]*.json"))
    yc = sorted(data_dir.glob("inr_curve_[0-9]*.csv"))
    if ccil:
        payload = json.loads(ccil[-1].read_text())
        src = f"CCIL ZCYC NSS parameters: {ccil[-1].name} (date = {payload.get('date', '?')})"
    elif yc:
        src = f"Typed yield points: {yc[-1].name}"
    else:
        src = "DEMO data/demo/ccil_nss_sample.json (not real CCIL data; add data/ccil_nss_YYYYMMDD.json)"
    print(f"Curve source: {src}")
    print(f"Method = {curve.method}; max fit error = {curve.max_error_bp():.2f} bp "
          "(0 when loaded directly from CCIL NSS params)")
    if curve.method == "nss" and len(curve.residuals_bp):
        for t, r in zip(curve.tenors, curve.residuals_bp):
            print(f"  T = {t:5.2f}y  residual = {r:+.2f} bp")
    print()
    print("Zero curve at standard tenors (sanity-check vs CCIL ZCYC Rates page):")
    print(describe_curve(curve))
    print()


def main() -> None:
    from src import config as _cfg
    # No implicit demo fallback: default_curve() refuses demo files unless CCR_ALLOW_DEMO_CURVE=1.
    # Run this script after dropping in data/ccil_nss_YYYYMMDD.json, or set that env var for a dev run.
    curve = default_curve()
    y10_market = float(curve.yield_at(10.0)) * 100
    _curve_banner(curve, _cfg.DATA_DIR)
    print("Per-swap reconciliation (at_market, PV = N * A * spread_sign):")
    print(_reconcile_swaps().round(4).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    results = {name: _run(name) for name in ("vasicek", "hull_white")}

    # Per-trade V today
    per_trade = {}
    for name, r in results.items():
        tbl = r["metrics"]["trades_table"]
        per_trade[name] = tbl["V today (cr)"].to_dict()
    df_trades = pd.DataFrame(per_trade).round(4)
    df_trades.index.name = "Trade"

    # Portfolio-level
    def row(key, fmt=lambda x: f"{x / CRORE:.3f} cr"):
        return {name: fmt(r["metrics"][key][r["metrics"]["main_case"]] if isinstance(r["metrics"][key], dict)
                          else r["metrics"][key]) for name, r in results.items()}
    saccr_ead = {name: r["metrics"]["saccr_ead_margined"] / CRORE for name, r in results.items()}

    portfolio = pd.DataFrame({
        "V today (cr)":   {name: df_trades[name].sum() for name in results},
        "Peak EE (cr)":   {name: r["metrics"]["peak_ee"][r["metrics"]["main_case"]] / CRORE for name, r in results.items()},
        "Peak PFE95 (cr)":{name: r["metrics"]["peak_pfe95"][r["metrics"]["main_case"]] / CRORE for name, r in results.items()},
        "EPE (cr)":       {name: r["metrics"]["epe"][r["metrics"]["main_case"]] / CRORE for name, r in results.items()},
        "CVA (cr)":       {name: r["metrics"]["cva"][r["metrics"]["main_case"]] / CRORE for name, r in results.items()},
        "SA-CCR EAD (cr)":saccr_ead,
    }).T

    # 10y: HW matches market by construction; Vasicek is yielded via its P(0, 10)
    from src.rate_model import build_rate_model
    sim_cfg_v = SimulationConfig(n_paths=1, rate_model="vasicek")
    v_model = build_rate_model(sim_cfg_v)
    # RateModel.zcb takes (rates_at_t, t, T): r(t), then start and end dates.
    y10_vasicek = -np.log(v_model.zcb(sim_cfg_v.r0, 0.0, 10.0)) / 10.0 * 100
    sim_cfg_h = SimulationConfig(n_paths=1, rate_model="hull_white")
    h_model = build_rate_model(sim_cfg_h)
    y10_hw = -np.log(float(h_model.zcb(h_model.r0, 0.0, 10.0))) / 10.0 * 100

    print(f"Market 10y zero yield (curve):  {y10_market:.3f}%")
    print(f"Vasicek model-implied 10y yield: {y10_vasicek:.3f}%")
    print(f"Hull-White model-implied 10y yield: {y10_hw:.3f}%  (matches market exactly by fit)\n")

    print("Per-trade value today (crore, bank's view):")
    print(df_trades.to_string(float_format=lambda x: f"{x:.4f}"))
    print()
    print("Portfolio metrics (at_market book, collateralised, beta = 0):")
    print(portfolio.round(4).to_string(float_format=lambda x: f"{x:.4f}"))

    print(
        "\nReading this: Hull-White reprices today's yield curve exactly, so the at-market book is "
        "worth ~0 at t=0 and the model-implied 10y yield equals the FBIL/CCIL curve. Vasicek reverts "
        "r0 towards a historical mean b, so its 10y yield drifts a few bp from the market, leaving a "
        "small residual value on the at-par swaps. Exposure and CVA are not very different because "
        "both models have similar sigma, but HW is the correct starting point before adding smile or "
        "second-factor features in later upgrades."
    )


if __name__ == "__main__":
    main()
