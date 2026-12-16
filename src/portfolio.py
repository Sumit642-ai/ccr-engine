"""Multi-counterparty bank book engine.

One simulation drives every netting set:
  - simulate rates and FX ONCE with the active rate model (Hull-White + CCIL by default).
  - for each counterparty, revalue only its trades, apply its CSA, compute EE/PFE95/EPE/CVA/CS01
    and SA-CCR, keep only the summaries (scalars + one EE profile for the chart), free the arrays.
  - the simulation arrays are stored in float32 to keep memory down; revaluation is done in float64
    per counterparty and the exposure profile is cast down again.

Public API:
  run_bank_book(book, cfg, use_collateral=True, beta=0.0) -> {per_cp: DataFrame, totals, sim_meta}

Numbers returned are in rupees (print in crore). The engine is pure Python/NumPy; no I/O.
"""
from __future__ import annotations

import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.credit_model import (CIRParams, brigo_mercurio_positivity, cir_params_for_rating, cva_cir,
                                feller_condition, pathwise_survival_cir)
from src.cva import cs01, cva_independent, cva_wrong_way, hazard_rate
from src.exposure import (collateral_balance, effective_epe, epe, exposure_collateralised, profile)
from src.revalue import (fx_forward_values_on_grid, stochastic_discount, swap_values_on_grid)
from src.rate_model import build_rate_model
from src.saccr import saccr_ead
from src.simulate import simulate_all


# ---------------------------------------------------------------- revalue one netting set
def _netted_values_for(trades: dict[str, dict[str, Any]], sim: dict[str, np.ndarray],
                       cfg: SimulationConfig, model) -> tuple[np.ndarray, np.ndarray]:
    """Return (v_net, v_today_per_trade) for a counterparty, netting trade by trade as we go.

      v_net:               (n_paths, n_times) sum of trade values across the netting set
      v_today_per_trade:   (n_trades,) each trade's value at t = 0 (for V today in crore)

    This never materialises the (n_paths, n_times, n_trades) cube that `revalue_portfolio` returns,
    which is the dominant RAM cost at 5000 paths x 240 times x 40 trades. We only ever need the
    netted value for the "Netted + collateral" case, so netting on the fly is lossless here.
    """
    times, rates, fx = sim["time"], sim["rates"], sim["fx"]
    v_net = np.zeros(rates.shape, dtype=np.float64)
    v_today = np.zeros(len(trades))
    for j, trade in enumerate(trades.values()):
        if trade["type"] == "IRS":
            v = swap_values_on_grid(trade, times, rates, model=model)
        else:
            v = fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd, model=model)
        v_net += v
        v_today[j] = float(v[0, 0])
        del v
    return v_net, v_today


# ---------------------------------------------------------------- one counterparty's row
def _summary_for_cp(cp_id: str, meta: dict, csa: dict, trades: dict, sim: dict, cfg: SimulationConfig,
                    model, times_main: np.ndarray, disc_main: np.ndarray, rates_main: np.ndarray,
                    *, use_collateral: bool, beta: float, keep_ee_profile: bool
                    ) -> tuple[dict[str, float], np.ndarray | None]:
    """Compute the full metrics row for one counterparty. Frees arrays before returning."""
    v_net, v_today_per_trade = _netted_values_for(trades, sim, cfg, model)   # (n_paths, n_times)
    v_today = float(v_today_per_trade.sum())
    v_net_main = v_net[:, sim["main_idx"]]
    v_net_look = v_net[:, sim["lookback_idx"]]
    del v_net

    threshold, mta = csa["threshold"], csa["mta"]
    if use_collateral:
        coll = collateral_balance(v_net_look, threshold, mta)                # (n_paths, n_dates)
        E = exposure_collateralised(v_net_main, coll)
        del coll
    else:
        E = np.maximum(v_net_main, 0.0)
    del v_net_look

    prof = profile(E, times_main, disc_main)
    ee = prof["EE"].to_numpy()
    ee_disc = prof["EE_disc"].to_numpy()
    lam = hazard_rate(meta["credit_spread"], 1.0 - meta["recovery"])
    lgd = 1.0 - meta["recovery"]
    cva_val = cva_independent(ee_disc, times_main, lam, lgd)
    if beta != 0.0:
        cva_val_beta = cva_wrong_way(E, disc_main, rates_main, times_main, lam, lgd, beta)
    else:
        cva_val_beta = cva_val
    del E, v_net_main

    sac_ead = saccr_ead(trades=trades, V=v_today, margined=(csa["kind"] != "none"),
                        threshold=threshold, mta=mta, mpor_bd=int(csa["mpor_days"]), spot=cfg.spot)

    row = {
        "cp_id": cp_id, "name": meta["name"], "sector": meta["sector"], "rating": meta["rating"],
        "csa_kind": csa["kind"], "n_trades": len(trades),
        "v_today_cr": v_today / CRORE,
        "peak_ee_cr": float(ee.max()) / CRORE,
        "peak_pfe95_cr": float(prof["PFE95"].max()) / CRORE,
        "epe_cr": float(epe(ee, times_main)) / CRORE,
        "effective_epe_cr": float(effective_epe(ee, times_main)) / CRORE,
        "cva_cr": cva_val / CRORE,
        "cva_wwr_cr": cva_val_beta / CRORE,
        "cs01_rupees_per_bp": float(cs01(ee_disc, times_main, meta["credit_spread"], lgd)),
        "saccr_ead_cr": sac_ead / CRORE,
        "model_ead_cr": 1.4 * float(effective_epe(ee, times_main)) / CRORE,     # 1.4 x Effective EPE
    }
    ee_profile = ee.astype(np.float32) if keep_ee_profile else None
    return row, ee_profile


# ------------------------------------------------------------------- top-level API
def cir_curve_for_cp(sim: dict, E_main: np.ndarray, D_main: np.ndarray, times_main: np.ndarray,
                     lam: float, lgd: float, rhos: tuple[float, ...],
                     cir_base: CIRParams | None = None) -> dict[float, float]:
    """Evaluate the CIR++ CVA for one counterparty on a grid of rho values. Shared rate paths."""
    t_full, z_rate = sim["time"], sim["z_rate"]
    main_idx = np.searchsorted(t_full, times_main)
    base = cir_base or CIRParams()
    out: dict[float, float] = {}
    for rho_ in rhos:
        cir_rho = CIRParams(kappa=base.kappa, theta=base.theta, sigma_l=base.sigma_l,
                            y0=base.y0, rho=rho_)
        S_full, _ = pathwise_survival_cir(t_full, z_rate, cir_rho, lam)
        out[rho_] = cva_cir(E_main, D_main, times_main, S_full[:, main_idx], lgd)
    return out


def cir_params_table(counterparties: pd.DataFrame, times: np.ndarray) -> pd.DataFrame:
    """Report (kappa, theta, sigma_l, y0, Feller 2*k*theta - sigma_l^2, min phi over the grid)
    per counterparty, using the rating-class defaults. Shows what the engine is actually using."""
    rows = []
    for _, row in counterparties.iterrows():
        lam_i = float(row["credit_spread_bp"]) / 10_000.0 / (1.0 - float(row["recovery"]))
        cir = cir_params_for_rating(row["rating"], lam_i)
        feller_ok, feller_val = feller_condition(cir.kappa, cir.theta, cir.sigma_l)
        bm_ok, min_phi, _ = brigo_mercurio_positivity(times, cir.y0, cir.kappa, cir.theta,
                                                       cir.sigma_l, lam_i)
        rows.append({"cp_id": row["cp_id"], "name": row["name"], "rating": row["rating"],
                     "lambda": lam_i, "kappa": cir.kappa, "theta": cir.theta,
                     "sigma_l": cir.sigma_l, "y0": cir.y0,
                     "feller_value": feller_val, "feller_ok": feller_ok,
                     "min_phi": min_phi, "bm_positivity_ok": bm_ok})
    return pd.DataFrame(rows).set_index("cp_id")


def cir_rating_class_summary(counterparties: pd.DataFrame, times: np.ndarray) -> pd.DataFrame:
    """One row per rating (AAA..B..): the shared CIR params plus Feller and the worst min phi."""
    full = cir_params_table(counterparties, times)
    agg = full.groupby("rating").agg(
        n_cps=("name", "count"),
        lambda_min=("lambda", "min"), lambda_max=("lambda", "max"),
        kappa=("kappa", "first"), theta_min=("theta", "min"), theta_max=("theta", "max"),
        sigma_l=("sigma_l", "first"),
        feller_value_min=("feller_value", "min"),
        feller_ok=("feller_ok", "all"),
        min_phi=("min_phi", "min"), bm_positivity_ok=("bm_positivity_ok", "all"),
    )
    return agg.sort_index()


def run_bank_book(book: dict[str, pd.DataFrame], cfg: SimulationConfig, *,
                  use_collateral: bool = True, beta: float = 0.0,
                  keep_ee_profiles: bool = True, verbose: bool = True
                  ) -> dict[str, Any]:
    """Run the whole bank book through the CCR engine with ONE market simulation.

    Returns a dict with:
      - 'per_cp'          : DataFrame, one row per counterparty with every metric
      - 'totals'          : Series, sum of the scalar metrics across counterparties
      - 'ee_profiles'     : dict[cp_id, ndarray] of EE(t) in rupees (if keep_ee_profiles)
      - 'times'           : ndarray of the monthly main dates
      - 'sim_meta'        : dict of runtime, peak memory, n_paths, rate_model
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    # 1. One simulation for the whole book.
    sim = simulate_all(cfg, mpor=MPOR_YEARS)

    # 2. Discount and rate arrays on the monthly grid (used by every CP, so build once).
    times_main = sim["time"][sim["main_idx"]]
    disc_main = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    rates_main = sim["rates"][:, sim["main_idx"]]

    model = build_rate_model(cfg)

    # Index the book
    cps = book["counterparties"].set_index("cp_id")
    csas = book["csas"].set_index("cp_id")
    trades_df = book["trades"]

    # 3. Per-counterparty summaries.
    from src.book import csa_for, trades_dict_for
    rows: list[dict] = []
    ee_profiles: dict[str, np.ndarray] = {}
    for cp_id in cps.index:
        meta_row = cps.loc[cp_id]
        meta = {"name": meta_row["name"], "sector": meta_row["sector"], "rating": meta_row["rating"],
                "credit_spread": float(meta_row["credit_spread_bp"]) / 10_000.0,
                "recovery": float(meta_row["recovery"])}
        csa = csa_for(cp_id, book["csas"])
        trades = trades_dict_for(cp_id, trades_df)
        row, ee = _summary_for_cp(cp_id, meta, csa, trades, sim, cfg, model,
                                  times_main, disc_main, rates_main,
                                  use_collateral=use_collateral, beta=beta,
                                  keep_ee_profile=keep_ee_profiles)
        rows.append(row)
        if ee is not None:
            ee_profiles[cp_id] = ee

    per_cp = pd.DataFrame(rows).set_index("cp_id")
    scalar_cols = ["v_today_cr", "peak_ee_cr", "peak_pfe95_cr", "epe_cr", "effective_epe_cr",
                   "cva_cr", "cva_wwr_cr", "cs01_rupees_per_bp", "saccr_ead_cr", "model_ead_cr",
                   "n_trades"]
    totals = per_cp[scalar_cols].sum()

    runtime = time.perf_counter() - t0
    peak_mb = tracemalloc.get_traced_memory()[1] / 1024 ** 2
    tracemalloc.stop()
    if verbose:
        print(f"[portfolio] {len(per_cp)} counterparties, {int(totals['n_trades'])} trades, "
              f"{cfg.n_paths:,} paths, model = {cfg.rate_model}, runtime = {runtime:.2f}s, "
              f"peak RAM = {peak_mb:,.1f} MB")

    return {"per_cp": per_cp, "totals": totals, "ee_profiles": ee_profiles,
            "times": times_main,
            "sim_meta": {"runtime_s": runtime, "peak_ram_mb": peak_mb,
                         "n_paths": cfg.n_paths, "rate_model": cfg.rate_model}}


# -------------------------------------------- summary tables for the dashboard
def by_rating(per_cp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scalars by credit rating."""
    cols = ["n_trades", "v_today_cr", "peak_ee_cr", "epe_cr", "cva_cr", "saccr_ead_cr"]
    return per_cp.groupby("rating")[cols].sum().sort_index()


def by_sector(per_cp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scalars by sector."""
    cols = ["n_trades", "v_today_cr", "peak_ee_cr", "epe_cr", "cva_cr", "saccr_ead_cr"]
    return per_cp.groupby("sector")[cols].sum().sort_index()


def top_cva_contributors(per_cp: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Top n counterparties by CVA, with each one's share of total CVA."""
    total = per_cp["cva_cr"].sum()
    out = per_cp.nlargest(n, "cva_cr")[["name", "sector", "rating", "csa_kind",
                                        "v_today_cr", "cva_cr"]].copy()
    out["share_of_cva"] = out["cva_cr"] / total if total else 0.0
    return out
