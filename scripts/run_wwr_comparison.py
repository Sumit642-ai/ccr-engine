"""Upgrade 6 production run: beta dial vs CIR++ rho for ABC Steel and the top-5 CVA names.

Setup: Hull-White + calibrated params + at_market + the multi-CP book, 3000 paths. Prints:
  1. CIR parameters per rating class (kappa, theta, sigma_l, Feller, min phi).
  2. For ABC Steel and the top-5 CVA counterparties, CVA at rho in {-0.5..+0.5} alongside the
     beta grid {-1..+1}, in crore.

Run with:  python -m scripts.run_wwr_comparison
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src import config
from src.book import BOOK_DIR, csa_for, load_book, trades_dict_for
from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.credit_model import CIRParams, cir_params_for_rating
from src.cva import cva_wrong_way, hazard_rate
from src.exposure import exposure_collateralised, collateral_balance
from src.portfolio import cir_curve_for_cp, cir_rating_class_summary, run_bank_book
from src.rate_model import build_rate_model
from src.revalue import fx_forward_values_on_grid, stochastic_discount, swap_values_on_grid
from src.simulate import simulate_all


BETA_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)
RHO_GRID = (-0.5, -0.25, 0.0, 0.25, 0.5)


def _netted_values(trades, sim, cfg, model):
    """Sum of trade values across a counterparty's netting set on the full sim grid."""
    times, rates, fx = sim["time"], sim["rates"], sim["fx"]
    v_net = np.zeros(rates.shape, dtype=np.float64)
    for trade in trades.values():
        if trade["type"] == "IRS":
            v_net += swap_values_on_grid(trade, times, rates, model=model)
        else:
            v_net += fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd, model=model)
    return v_net


def wwr_table_for(cp_id: str, book, sim, cfg, model) -> pd.Series:
    """CVA (crore) under beta_dial and CIR++ rho for one counterparty, on the collateralised exposure.

    Returns a Series indexed like 'beta=-1.0', 'beta=-0.5', ..., 'rho=-0.5', ..., 'rho=+0.5'.
    """
    cps = book["counterparties"].set_index("cp_id")
    row = cps.loc[cp_id]
    lam = float(row["credit_spread_bp"]) / 10_000.0 / (1.0 - float(row["recovery"]))
    lgd = 1.0 - float(row["recovery"])
    csa = csa_for(cp_id, book["csas"])
    trades = trades_dict_for(cp_id, book["trades"])
    v_net = _netted_values(trades, sim, cfg, model)
    v_net_main = v_net[:, sim["main_idx"]]
    v_net_look = v_net[:, sim["lookback_idx"]]
    coll = collateral_balance(v_net_look, csa["threshold"], csa["mta"])
    E = exposure_collateralised(v_net_main, coll)
    times_main = sim["time"][sim["main_idx"]]
    disc_main = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    rates_main = sim["rates"][:, sim["main_idx"]]
    cir_base = cir_params_for_rating(row["rating"], lam)
    out: dict[str, float] = {"name": row["name"], "rating": row["rating"], "lambda_pct": lam * 100}
    for b in BETA_GRID:
        out[f"beta={b:+.2f}"] = cva_wrong_way(E, disc_main, rates_main, times_main, lam, lgd, b) / CRORE
    rho_curve = cir_curve_for_cp(sim, E, disc_main, times_main, lam, lgd, RHO_GRID, cir_base=cir_base)
    for r_, v_ in rho_curve.items():
        out[f"rho={r_:+.2f}"] = v_ / CRORE
    return pd.Series(out)


def main() -> None:
    book = load_book(BOOK_DIR)
    cfg = replace(SimulationConfig(), rate_model=config.RATE_MODEL, n_paths=3000, seed=42)
    print(f"Rate model: {cfg.rate_model} | n_paths = {cfg.n_paths} | params source: {config.PARAM_SOURCE}")

    bank = run_bank_book(book, cfg, use_collateral=True, beta=0.0, keep_ee_profiles=False,
                         verbose=True)
    per_cp = bank["per_cp"]

    # 1. CIR parameters per rating class
    sim = simulate_all(cfg, mpor=MPOR_YEARS)
    model = build_rate_model(cfg)
    times_main = sim["time"][sim["main_idx"]]
    print("\n=== CIR parameters by rating class (illustrative) ===")
    print(cir_rating_class_summary(book["counterparties"], times_main).round(4).to_string())

    # 2. ABC Steel + top-5 CVA contributors: CVA across the beta and rho grids
    cp_ids = ["CP01"] + list(per_cp.sort_values("cva_cr", ascending=False).head(5).index)
    cp_ids = list(dict.fromkeys(cp_ids))                   # keep first occurrence, dedupe
    rows = [wwr_table_for(cp_id, book, sim, cfg, model) for cp_id in cp_ids]
    table = pd.DataFrame(rows, index=cp_ids)
    print("\n=== CVA (crore) under beta dial and CIR++ rho ===")
    cols = ["name", "rating", "lambda_pct"] + [f"beta={b:+.2f}" for b in BETA_GRID] + \
           [f"rho={r_:+.2f}" for r_ in RHO_GRID]
    print(table[cols].round(4).to_string())


if __name__ == "__main__":
    main()
