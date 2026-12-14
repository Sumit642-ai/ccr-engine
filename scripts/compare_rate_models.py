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
from src.config import CRORE, LGD, MPOR_YEARS, SimulationConfig
from src.curve import default_curve
from src.engine import compute_metrics, run_simulation


SCENARIO = "at_market"
N_PATHS = 4000


def _run(model_name: str) -> dict:
    cfg = config  # noqa  (keep the alias for readability)
    sim_cfg = SimulationConfig(n_paths=N_PATHS, rate_model=model_name)
    sim = run_simulation(SCENARIO, r0=sim_cfg.r0, a=sim_cfg.a, b=sim_cfg.b, sigma=sim_cfg.sigma,
                         spot=sim_cfg.spot, sigma_fx=sim_cfg.sigma_fx, r_usd=sim_cfg.r_usd,
                         rho=sim_cfg.rho, n_paths=N_PATHS, seed=sim_cfg.seed, rate_model=model_name)
    metrics = compute_metrics(sim, use_collateral=True,
                              threshold=config.CSA["threshold"], mta=config.CSA["mta"],
                              mpor_bd=config.CSA["mpor_days"], credit_spread=config.CREDIT_SPREAD,
                              lgd=LGD, beta=0.0)
    return {"sim": sim, "metrics": metrics}


def main() -> None:
    curve = default_curve()
    y10_market = float(curve.yield_at(10.0)) * 100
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
