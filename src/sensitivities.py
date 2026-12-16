"""CVA sensitivities by bump-and-reprice, with common random numbers for stability.

What the CVA desk hedges with is a set of DELTAS: how much CVA moves for a 1 bp shift of the
INR zero curve at each tenor (to buy an IR swap at the right point on the curve), for a 1%
move in USD/INR (to buy an FX forward or option), and for a 1 bp shift of each counterparty's
credit spread at each tenor (to buy CDS protection).

Method: bump-and-reprice with COMMON RANDOM NUMBERS.
  - We draw the Brownian shocks once from the base seed.
  - For an IR bump: build a BumpedCurve = base curve + 1bp * tent(tenor), rebuild Hull-White,
    simulate rates on the SAME shocks, reprice every trade and recompute CVA. The bump is
    local to a tenor bucket, so the delta reads like a hedging ladder.
  - For an FX bump: scale the simulated FX paths by (1 + bump). IRS values are unaffected.
  - For a credit-spread bump: bump the piecewise-flat hazard rates between tenor nodes
    (default node times 0.5, 1, 3, 5, 10y). No simulation needed - exposure does not change.

CRN means the Monte Carlo noise in the base and bumped CVA cancels path by path, so the delta
converges much faster than the base CVA itself. We use trades + CSAs from a `book` dict, so
the same function covers one counterparty or the whole book.

Amounts are in rupees (the IR, FX, credit deltas are rupees per 1 bp or per 1% bump).
Only works for the Hull-White rate model (the IR tenor-bucket bump needs a market curve).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.curve import MarketCurve
from src.cva import cva_independent, default_prob_buckets, hazard_rate
from src.exposure import collateral_balance, exposure_collateralised, profile
from src.hull_white import HullWhite
from src.rate_model import HullWhiteModel, RateModel, VasicekModel, build_rate_model
from src.revalue import (fx_forward_values_on_grid, stochastic_discount, swap_values_on_grid)
from src.simulate import build_time_grid, correlated_normals, simulate_fx_gbm


# Standard tenor buckets the regulator and desks think in.
IR_TENORS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)        # years; +30y if your book has it
CREDIT_TENORS: tuple[float, ...] = (0.5, 1.0, 3.0, 5.0, 10.0)
IR_BUMP_BP: float = 1.0                                     # 1 bp
FX_BUMP_PCT: float = 1.0                                    # 1%
CREDIT_BUMP_BP: float = 1.0                                 # 1 bp


# ------------------------------------------------------------------- bumped curve
class BumpedCurve(MarketCurve):
    """A MarketCurve whose zero yield is the base plus a tent-shaped shift at one tenor.

    The tent at tenor T0 is 1 between T0's left and right neighbours in the tenor grid and
    tapers linearly to 0 at the neighbours; the bump at tenors outside the grid is 0. This
    keeps the curve smooth and gives a clean per-bucket delta. P(T) and forward(t) are
    rebuilt from the perturbed yield analytically (yield-based, not refitting NSS).
    """
    def __init__(self, base: MarketCurve, tenor: float, bump: float,
                 grid: tuple[float, ...] = IR_TENORS) -> None:
        # Mimic MarketCurve __init__ without triggering the NSS fit path.
        self.tenors = base.tenors
        self.yields = base.yields
        self.method = base.method
        self.nss_params = base.nss_params
        self._spline = base._spline
        self.residuals_bp = base.residuals_bp
        self._base = base
        self._tenor = float(tenor)
        self._bump = float(bump)
        self._grid = tuple(sorted(grid))

    def _tent(self, T: np.ndarray | float) -> np.ndarray | float:
        """Triangular bump of height 1 at self._tenor, 0 at its neighbours in self._grid."""
        T = np.asarray(T, dtype=float)
        g = self._grid
        i = g.index(self._tenor)
        left = g[i - 1] if i > 0 else 0.0
        right = g[i + 1] if i + 1 < len(g) else g[-1] + (g[-1] - g[i - 1] if i > 0 else g[-1])
        t = self._tenor
        up = np.clip((T - left) / max(t - left, 1e-9), 0.0, 1.0)
        down = np.clip((right - T) / max(right - t, 1e-9), 0.0, 1.0)
        return np.minimum(up, down)

    def yield_at(self, T):
        return self._base.yield_at(T) + self._bump * self._tent(T)

    def P(self, T):
        T = np.asarray(T, dtype=float)
        return np.exp(-self.yield_at(T) * T)

    def forward(self, t):
        # f = y + t * y'. y' comes from the base plus the derivative of the tent (numerical).
        t = np.asarray(t, dtype=float)
        h = 1e-4
        y_up = self.yield_at(t + h)
        y_dn = self.yield_at(np.maximum(t - h, 0.0))
        dy = (y_up - y_dn) / (2 * h)
        return self.yield_at(t) + t * dy


# ------------------------------------------------------------------- draw Brownian once
@dataclass
class CrnDraws:
    """Common-random-number container: the Brownian shocks and the time grid.

    Everything the bump-and-reprice loop needs to re-simulate on the SAME noise.
    """
    time: np.ndarray
    main_idx: np.ndarray
    lookback_idx: np.ndarray
    z_rate: np.ndarray
    z_fx: np.ndarray


def draw_common_shocks(cfg: SimulationConfig, mpor: float = MPOR_YEARS) -> CrnDraws:
    """Draw the Brownian shocks once; every bumped run reuses them (CRN)."""
    time, main_idx, lookback_idx = build_time_grid(cfg.horizon, cfg.dt, mpor)
    z_rate, z_fx = correlated_normals(cfg.n_paths, len(time) - 1, cfg.rho, cfg.seed)
    return CrnDraws(time, main_idx, lookback_idx, z_rate, z_fx)


# ------------------------------------------------------------------- simulate on given draws
def _simulate_on(draws: CrnDraws, model: RateModel, cfg: SimulationConfig,
                 spot_override: float | None = None) -> dict[str, np.ndarray]:
    """Simulate rates and FX on fixed Brownian draws with a (possibly bumped) rate model or spot."""
    rates = model.simulate(model.r0, draws.time, draws.z_rate)
    dts = np.diff(draws.time)
    spot = cfg.spot if spot_override is None else spot_override
    fx = simulate_fx_gbm(spot, rates, cfg.r_usd, cfg.sigma_fx, dts, draws.z_fx)
    return {"time": draws.time, "rates": rates, "fx": fx,
            "main_idx": draws.main_idx, "lookback_idx": draws.lookback_idx}


# ------------------------------------------------------------------- CVA of one netting set on given sim
def _cva_of_netting_set(trades: dict[str, dict[str, Any]], sim: dict[str, np.ndarray],
                        cfg: SimulationConfig, model: RateModel, csa: dict[str, float],
                        spread: float, lgd: float) -> float:
    """CVA (rupees) for one netting set, given a simulation dict and a RateModel."""
    rates, fx, times = sim["rates"], sim["fx"], sim["time"]
    v_net = np.zeros(rates.shape, dtype=np.float64)
    for trade in trades.values():
        if trade["type"] == "IRS":
            v_net += swap_values_on_grid(trade, times, rates, model=model)
        else:
            v_net += fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd, model=model)
    times_main = times[sim["main_idx"]]
    disc_main = stochastic_discount(rates, times)[:, sim["main_idx"]]
    v_main = v_net[:, sim["main_idx"]]
    v_look = v_net[:, sim["lookback_idx"]]
    coll = collateral_balance(v_look, csa["threshold"], csa["mta"])
    E = exposure_collateralised(v_main, coll)
    prof = profile(E, times_main, disc_main)
    ee_disc = prof["EE_disc"].to_numpy()
    return float(cva_independent(ee_disc, times_main, hazard_rate(spread, lgd), lgd))


# ------------------------------------------------------------------- IR delta per tenor bucket
def ir_delta_per_tenor(cps: dict[str, dict], cfg: SimulationConfig, draws: CrnDraws,
                       bump_bp: float = IR_BUMP_BP, tenors: tuple[float, ...] = IR_TENORS
                       ) -> pd.DataFrame:
    """IR delta of CVA per tenor bucket for every counterparty (rupees per `bump_bp` bp).

    `cps[cp_id] = {"trades": {...}, "csa": {...}, "spread": decimal, "lgd": decimal}`.
    For each tenor we build a 1bp tent shift of the market yield curve, rebuild Hull-White on
    the bumped curve, simulate rates on the SAME shocks (CRN), reprice every trade, and
    take delta = CVA_bumped - CVA_base.

    Returns a DataFrame (one row per CP, one column per tenor) plus 'parallel' and 'sum_buckets'
    columns so you can see how closely the ladder sums to a 1bp parallel shift.
    """
    if cfg.rate_model != "hull_white":
        raise ValueError("IR delta needs the Hull-White model (bumps the market zero curve).")

    base_model = build_rate_model(cfg)
    assert isinstance(base_model, HullWhiteModel), "IR delta needs HullWhiteModel"
    base_curve = base_model.hw.curve
    sim_base = _simulate_on(draws, base_model, cfg)
    base_cva = {cp: _cva_of_netting_set(d["trades"], sim_base, cfg, base_model, d["csa"], d["spread"],
                                        d["lgd"]) for cp, d in cps.items()}

    out: dict[str, dict[str, float]] = {cp: {} for cp in cps}
    bump = bump_bp * 1e-4
    for T in tenors:
        bumped = BumpedCurve(base_curve, tenor=T, bump=bump, grid=tenors)
        hw = HullWhite(a=cfg.a, sigma=cfg.sigma, curve=bumped)
        r0_bumped = float(bumped.forward(0.0))
        bumped_model = HullWhiteModel(hw=hw, r0=r0_bumped)
        sim_bump = _simulate_on(draws, bumped_model, cfg)
        for cp, d in cps.items():
            cva_bumped = _cva_of_netting_set(d["trades"], sim_bump, cfg, bumped_model,
                                             d["csa"], d["spread"], d["lgd"])
            out[cp][f"{int(T)}y"] = cva_bumped - base_cva[cp]

    # Parallel shift: bump all tenors (equivalent to a flat shift of the yield curve).
    parallel_curve = _parallel_shifted(base_curve, bump)
    hw_par = HullWhite(a=cfg.a, sigma=cfg.sigma, curve=parallel_curve)
    par_model = HullWhiteModel(hw=hw_par, r0=float(parallel_curve.forward(0.0)))
    sim_par = _simulate_on(draws, par_model, cfg)
    for cp, d in cps.items():
        out[cp]["parallel"] = _cva_of_netting_set(d["trades"], sim_par, cfg, par_model,
                                                  d["csa"], d["spread"], d["lgd"]) - base_cva[cp]
        out[cp]["sum_buckets"] = sum(out[cp][f"{int(T)}y"] for T in tenors)

    df = pd.DataFrame(out).T
    df.index.name = "cp_id"
    return df


class _ParallelShift(MarketCurve):
    """Base curve plus a constant shift applied to the zero yield."""
    def __init__(self, base: MarketCurve, shift: float) -> None:
        self.tenors, self.yields, self.method = base.tenors, base.yields, base.method
        self.nss_params, self._spline = base.nss_params, base._spline
        self.residuals_bp = base.residuals_bp
        self._base, self._shift = base, float(shift)

    def yield_at(self, T):
        return self._base.yield_at(T) + self._shift

    def P(self, T):
        T = np.asarray(T, dtype=float)
        return np.exp(-self.yield_at(T) * T)

    def forward(self, t):
        return self._base.forward(t) + self._shift      # d/dt (y + c) * t = y' * t + y + c = f_base + c


def _parallel_shifted(base: MarketCurve, shift: float) -> MarketCurve:
    return _ParallelShift(base, shift)


# ------------------------------------------------------------------- FX delta
def fx_delta(cps: dict[str, dict], cfg: SimulationConfig, draws: CrnDraws,
             bump_pct: float = FX_BUMP_PCT) -> pd.Series:
    """CVA change (rupees) for a `bump_pct`% rise in USD/INR, per counterparty.

    We scale SPOT by (1 + bump_pct/100) and re-simulate FX on the SAME shocks. Rates and IRS
    values are unaffected because the swap curve has not moved; only FX forwards reprice.
    """
    model = build_rate_model(cfg)
    sim_base = _simulate_on(draws, model, cfg)
    bumped_spot = cfg.spot * (1.0 + bump_pct / 100.0)
    sim_bump = _simulate_on(draws, model, cfg, spot_override=bumped_spot)
    from dataclasses import replace
    cfg_bump = replace(cfg, spot=bumped_spot)
    rows = {}
    for cp, d in cps.items():
        c0 = _cva_of_netting_set(d["trades"], sim_base, cfg, model, d["csa"], d["spread"], d["lgd"])
        c1 = _cva_of_netting_set(d["trades"], sim_bump, cfg_bump, model, d["csa"], d["spread"], d["lgd"])
        rows[cp] = c1 - c0
    return pd.Series(rows, name=f"FX_delta_per_{bump_pct}pct")


# ------------------------------------------------------------------- credit spread delta per tenor
def _piecewise_hazard_cva(ee_disc: np.ndarray, times: np.ndarray, hazards: np.ndarray,
                          node_times: np.ndarray, lgd: float) -> float:
    """CVA when the hazard rate is piecewise constant between `node_times`.

    Between nodes, the hazard is linearly interpolated so adjacent bumps overlap cleanly.
    Survival S(t) = exp(-integral_0^t lambda(s) ds), PDs = S[t-1] - S[t].
    """
    # Build lambda on the integration grid by linear interpolation (flat outside nodes).
    lam_t = np.interp(times, node_times, hazards, left=hazards[0], right=hazards[-1])
    dts = np.diff(times)
    # Trapezoid integral of lambda across each step gives S cumulatively.
    integral = np.concatenate(([0.0], np.cumsum(0.5 * (lam_t[:-1] + lam_t[1:]) * dts)))
    surv = np.exp(-integral)
    pd_buckets = surv[:-1] - surv[1:]
    return float(lgd * np.sum(np.asarray(ee_disc)[1:] * pd_buckets))


def credit_spread_delta_per_tenor(cps: dict[str, dict], cfg: SimulationConfig, draws: CrnDraws,
                                  bump_bp: float = CREDIT_BUMP_BP,
                                  tenors: tuple[float, ...] = CREDIT_TENORS) -> pd.DataFrame:
    """CP credit-spread delta of CVA at each tenor (rupees per `bump_bp` bp), per counterparty.

    The flat spread is converted to a flat hazard, then we add `bump_bp` bp to the hazard
    locally around each tenor (triangular tent, same shape as the IR bump), and recompute
    CVA. Exposure does not depend on the spread, so we reuse EE_disc from the base run.
    """
    model = build_rate_model(cfg)
    sim_base = _simulate_on(draws, model, cfg)
    node_times = np.asarray(tenors, dtype=float)
    out: dict[str, dict[str, float]] = {cp: {} for cp in cps}

    for cp, d in cps.items():
        trades, csa = d["trades"], d["csa"]
        spread, lgd = d["spread"], d["lgd"]
        # Build EE_disc path for this CP once (uses the base sim).
        rates, fx, times = sim_base["rates"], sim_base["fx"], sim_base["time"]
        v_net = np.zeros(rates.shape, dtype=np.float64)
        for trade in trades.values():
            if trade["type"] == "IRS":
                v_net += swap_values_on_grid(trade, times, rates, model=model)
            else:
                v_net += fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd, model=model)
        times_main = times[sim_base["main_idx"]]
        disc_main = stochastic_discount(rates, times)[:, sim_base["main_idx"]]
        v_main = v_net[:, sim_base["main_idx"]]
        v_look = v_net[:, sim_base["lookback_idx"]]
        coll = collateral_balance(v_look, csa["threshold"], csa["mta"])
        E = exposure_collateralised(v_main, coll)
        ee_disc = profile(E, times_main, disc_main)["EE_disc"].to_numpy()

        lam0 = hazard_rate(spread, lgd)
        bump_lam = bump_bp * 1e-4 / lgd                  # a 1 bp bump of spread => bump of lambda = 1bp/LGD
        base_haz = np.full(len(node_times), lam0)
        base_cva = _piecewise_hazard_cva(ee_disc, times_main, base_haz, node_times, lgd)
        for i, T in enumerate(node_times):
            haz = base_haz.copy()
            haz[i] += bump_lam
            out[cp][f"{T:g}y"] = _piecewise_hazard_cva(ee_disc, times_main, haz, node_times, lgd) - base_cva

    df = pd.DataFrame(out).T
    df.index.name = "cp_id"
    return df


# ------------------------------------------------------------------- aggregator
def book_sensitivities(cps: dict[str, dict], cfg: SimulationConfig, draws: CrnDraws | None = None
                       ) -> dict[str, pd.DataFrame | pd.Series]:
    """Run all three sensitivities on one set of draws. Keys: 'ir', 'fx', 'credit'."""
    draws = draws or draw_common_shocks(cfg)
    return {
        "ir": ir_delta_per_tenor(cps, cfg, draws),
        "fx": fx_delta(cps, cfg, draws),
        "credit": credit_spread_delta_per_tenor(cps, cfg, draws),
    }


# ------------------------------------------------------------------- build the cps dict from a book
def cps_from_book(book: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Turn the on-disk book (counterparties.csv + csas.csv + trades.csv) into the `cps` dict."""
    from src.book import csa_for, trades_dict_for
    cps_df = book["counterparties"].set_index("cp_id")
    out: dict[str, dict] = {}
    for cp_id in cps_df.index:
        row = cps_df.loc[cp_id]
        rec = float(row["recovery"])
        spread = float(row["credit_spread_bp"]) / 10_000.0
        out[cp_id] = {
            "name": str(row["name"]), "sector": str(row["sector"]), "rating": str(row["rating"]),
            "trades": trades_dict_for(cp_id, book["trades"]),
            "csa": csa_for(cp_id, book["csas"]),
            "spread": spread, "lgd": 1.0 - rec, "recovery": rec,
        }
    return out
