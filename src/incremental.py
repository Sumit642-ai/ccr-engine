"""Incremental CVA, pre-deal pricing and trade-level CVA allocation.

The bank's sales desk wants to know what a new trade will cost BEFORE it is booked:
  - Standalone CVA: what the trade would cost if the counterparty had nothing else with us.
  - Incremental CVA: CVA(netting set + new trade) - CVA(netting set), on the SAME simulated
    paths (common random numbers). This is what the trade actually ADDS to the book.
  - Netting benefit: standalone - incremental. Positive = the new trade is partly offset by
    what we already hold.
  - Charge in bp/yr: incremental CVA divided by (notional * annuity), the running spread the
    bank must add to (or take off) the swap rate to pay for the extra credit risk.

The marginal (Euler-style) CVA allocation splits the netting-set CVA across the existing
trades by exposure contribution, so the pieces sum exactly to the netting-set CVA. On a path
where the net value is positive, each trade's share is its own value on that path (positive
or negative); on paths where the net value is zero, nothing is allocated.

All amounts in rupees; functions take a pre-computed `sim` dict so the paths are reused across
every quote (pre-deal pricing in under a second on cached paths).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.config import CRORE, SimulationConfig
from src.cva import cva_independent, hazard_rate
from src.exposure import (collateral_balance, exposure_collateralised, profile)
from src.rate_model import RateModel, build_rate_model
from src.revalue import (fx_forward_values_on_grid, stochastic_discount, swap_values_on_grid)
from src.simulate import simulate_all


# -------------------------------------------------------------- helpers
def _price_trade_on_grid(trade: dict[str, Any], sim: dict[str, np.ndarray],
                         cfg: SimulationConfig, model: RateModel) -> np.ndarray:
    """Price one trade on every simulated path and grid date. Returns (n_paths, n_times) in rupees."""
    times, rates, fx = sim["time"], sim["rates"], sim["fx"]
    if trade["type"] == "IRS":
        return swap_values_on_grid(trade, times, rates, model=model)
    return fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd, model=model)


def _netted_values(trades: dict[str, dict[str, Any]], sim: dict[str, np.ndarray],
                   cfg: SimulationConfig, model: RateModel) -> np.ndarray:
    """Sum of trade values across the netting set on the FULL grid. Shape (n_paths, n_times)."""
    rates = sim["rates"]
    v_net = np.zeros(rates.shape, dtype=np.float64)
    for trade in trades.values():
        v_net += _price_trade_on_grid(trade, sim, cfg, model)
    return v_net


def _cached_sim(cfg: SimulationConfig, mpor: float) -> dict[str, np.ndarray]:
    """One-shot simulation (no external cache here; the caller should reuse the dict)."""
    return simulate_all(cfg, mpor=mpor)


def _grid_slices(sim: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monthly main-grid (times, discount, rates), derived from the full-grid simulation once."""
    times_main = sim["time"][sim["main_idx"]]
    disc_main = stochastic_discount(sim["rates"].astype(np.float64), sim["time"])[:, sim["main_idx"]]
    rates_main = sim["rates"][:, sim["main_idx"]]
    return times_main, disc_main, rates_main


def _cva_from_net(v_net_full: np.ndarray, sim: dict[str, np.ndarray], csa: dict[str, float],
                  spread: float, lgd: float) -> tuple[float, np.ndarray, np.ndarray]:
    """CVA for a netting set given the net-value cube on the full grid.

    Returns (cva_rupees, EE_array, EE_disc_array) on the monthly dates. Applies the CSA from `csa`
    (`threshold`, `mta` in rupees). lgd is in decimal (1 - recovery).
    """
    times_main, disc_main, _ = _grid_slices(sim)
    v_main = v_net_full[:, sim["main_idx"]]
    v_look = v_net_full[:, sim["lookback_idx"]]
    coll = collateral_balance(v_look, csa["threshold"], csa["mta"])
    E = exposure_collateralised(v_main, coll)
    prof = profile(E, times_main, disc_main)
    ee = prof["EE"].to_numpy()
    ee_disc = prof["EE_disc"].to_numpy()
    cva = cva_independent(ee_disc, times_main, hazard_rate(spread, lgd), lgd)
    return float(cva), ee, ee_disc


# -------------------------------------------------------------- public API
def standalone_cva(new_trade: dict[str, Any], sim: dict[str, np.ndarray], cfg: SimulationConfig,
                   csa: dict[str, float], spread: float, lgd: float,
                   model: RateModel | None = None) -> float:
    """CVA of the new trade alone, as if the counterparty had no other trade with us.

    Same simulation paths as the netting-set CVA, so the two numbers are directly comparable.
    """
    model = model or build_rate_model(cfg)
    v_single = _price_trade_on_grid(new_trade, sim, cfg, model)
    cva, _, _ = _cva_from_net(v_single, sim, csa, spread, lgd)
    return cva


def incremental_cva(existing_trades: dict[str, dict[str, Any]], new_trade: dict[str, Any],
                    sim: dict[str, np.ndarray], cfg: SimulationConfig, csa: dict[str, float],
                    spread: float, lgd: float,
                    model: RateModel | None = None) -> dict[str, float]:
    """CVA(netting set + new trade) - CVA(netting set), using the SAME simulated paths.

    Common random numbers makes the difference a path-by-path cancellation, so Monte Carlo noise
    on the increment is far smaller than on either CVA on its own. If the existing set is empty,
    the increment equals the standalone CVA.

    Returns a dict:
        standalone      : CVA of the new trade alone (same sim)
        base            : CVA of the existing netting set
        with_new        : CVA of the netting set WITH the new trade
        incremental     : with_new - base
        netting_benefit : standalone - incremental (>=0 when the trade partly offsets the book)
    """
    model = model or build_rate_model(cfg)
    v_existing = _netted_values(existing_trades, sim, cfg, model) if existing_trades else \
                 np.zeros(sim["rates"].shape, dtype=np.float64)
    v_new = _price_trade_on_grid(new_trade, sim, cfg, model)
    base, _, _ = _cva_from_net(v_existing, sim, csa, spread, lgd)
    with_new, _, _ = _cva_from_net(v_existing + v_new, sim, csa, spread, lgd)
    stand, _, _ = _cva_from_net(v_new, sim, csa, spread, lgd)
    inc = with_new - base
    return {
        "standalone": stand,
        "base": base,
        "with_new": with_new,
        "incremental": inc,
        "netting_benefit": stand - inc,
    }


def swap_annuity(notional: float, maturity: float, freq: int, sim: dict[str, np.ndarray],
                 model: RateModel) -> float:
    """PV01-style annuity for a new swap: N * tau * sum over coupon dates of P(0, t_i), in rupees.

    This is what you divide a one-off CVA by to get it as a running spread (bp/yr) on the swap,
    i.e. the rupee value of 1 unit of running fixed rate over the swap's life. P(0, t) is read
    off the active rate model; for Hull-White that is today's market curve.
    """
    tau = 1.0 / freq
    n_pay = int(round(maturity * freq))
    pay_times = tau * np.arange(1, n_pay + 1)
    # Vector of P(0, t_i) at today's short rate.
    dfs = np.array([float(model.zcb(model.r0, 0.0, t)) for t in pay_times])
    return float(notional * tau * dfs.sum())


def cva_charge_bp(existing_trades: dict[str, dict[str, Any]], new_trade: dict[str, Any],
                  sim: dict[str, np.ndarray], cfg: SimulationConfig, csa: dict[str, float],
                  spread: float, lgd: float, model: RateModel | None = None) -> dict[str, float]:
    """CVA charge to add to (or subtract from) the swap's fixed rate so the trade covers its credit cost.

    For an IRS: charge_bp = incremental_CVA / annuity, in basis points of running spread per year.
    For an FX forward: the "annuity" is just N_usd * S0 * exp(-r_usd * T) (no stream of coupons),
    so the charge is quoted as an upfront in bp of notional rather than a running rate.
    Returns the quote dict plus the breakdown dict from incremental_cva().
    """
    model = model or build_rate_model(cfg)
    quote = incremental_cva(existing_trades, new_trade, sim, cfg, csa, spread, lgd, model=model)
    if new_trade["type"] == "IRS":
        ann = swap_annuity(new_trade["notional"], new_trade["maturity"],
                           int(new_trade.get("freq", 2)), sim, model)
        bp = 1e4 * quote["incremental"] / ann if ann > 0 else float("nan")
        quote.update(annuity=ann, charge_bp=bp, charge_bp_kind="running")
    else:
        import math
        upfront_base = (new_trade["notional_usd"] * cfg.spot
                        * math.exp(-cfg.r_usd * new_trade["maturity"]))
        bp = 1e4 * quote["incremental"] / upfront_base if upfront_base > 0 else float("nan")
        quote.update(annuity=upfront_base, charge_bp=bp, charge_bp_kind="upfront")
    return quote


# -------------------------------------------------------------- allocation
def allocate_cva_marginal(trades: dict[str, dict[str, Any]], sim: dict[str, np.ndarray],
                          cfg: SimulationConfig, csa: dict[str, float], spread: float, lgd: float,
                          model: RateModel | None = None) -> dict[str, float]:
    """Euler-style marginal CVA allocation: split the netting-set CVA across the existing trades.

    Finance: on each date and path where the netting set has POSITIVE value, the exposure is the
    net value V+; otherwise exposure is 0 (or the collateralised net value when a CSA is in place).
    Each trade's share of that date's exposure is its own value on that path. Summing these shares
    through time (discounted) and across paths, weighted by the default intensity, gives a trade-level
    CVA that adds up EXACTLY to the netting-set CVA. Trades that often make the net value negative
    get a NEGATIVE allocation (hedges earn back their cost).

    Returns a dict {trade_id: cva_in_rupees}. The sum equals cva_independent(..., netting set).
    """
    model = model or build_rate_model(cfg)
    rates_shape = sim["rates"].shape
    times_main, disc_main, _ = _grid_slices(sim)

    # Per-trade values on the full grid, kept as a (n_trades, n_paths, n_times_full) list.
    tids = list(trades.keys())
    v_each_full = [_price_trade_on_grid(trades[t], sim, cfg, model) for t in tids]
    v_net_full = np.sum(v_each_full, axis=0) if v_each_full else np.zeros(rates_shape)

    # Collateral balance from the lookback net value.
    v_look = v_net_full[:, sim["lookback_idx"]]
    coll = collateral_balance(v_look, csa["threshold"], csa["mta"])
    v_net_main = v_net_full[:, sim["main_idx"]]
    E_net = exposure_collateralised(v_net_main, coll)                    # shape (n_paths, n_dates)

    # Euler allocation: E_net = max(V_net - C, 0). On every path/date where E_net > 0, trade j is
    # credited with v_j minus an equal share (-C / N) of the collateral: these pieces sum EXACTLY to
    # V_net - C = E_net, no matter the sign of V_net or C. On paths where E_net = 0 (collateral
    # covers everything, or the net is below the collateral posted) nothing is allocated. Because C
    # does not depend on an individual trade, splitting it evenly is the natural convention; the only
    # path-wise asymmetry is in v_j itself, so a trade that is persistently negative on exposed paths
    # still earns a negative allocation (it hedges the book).
    v_main_each = np.stack([v[:, sim["main_idx"]] for v in v_each_full], axis=0)  # (n_trades, n_paths, n_dates)
    n_tr = len(tids)
    E_net = np.maximum(v_net_main - coll, 0.0)
    active = (E_net > 0.0)
    E_trade = (v_main_each - (coll / n_tr)[np.newaxis, :, :]) * active[np.newaxis, :, :]

    # Standard CVA integral per trade: LGD * sum_i mean_paths(D * E_trade) * PD_i.
    from src.cva import default_prob_buckets
    lam = hazard_rate(spread, lgd)
    pd_buckets = default_prob_buckets(times_main, lam)                   # (n_dates - 1,)
    ee_disc_per_trade = (disc_main[np.newaxis, :, :] * E_trade).mean(axis=1)   # (n_trades, n_dates)
    contrib = lgd * np.sum(ee_disc_per_trade[:, 1:] * pd_buckets, axis=1)      # (n_trades,)

    return {tid: float(c) for tid, c in zip(tids, contrib)}


# -------------------------------------------------------------- top-level convenience
def pre_deal_quote(existing_trades: dict[str, dict[str, Any]], new_trade: dict[str, Any],
                   sim: dict[str, np.ndarray], cfg: SimulationConfig, csa: dict[str, float],
                   spread: float, lgd: float, model: RateModel | None = None) -> dict[str, float]:
    """One-shot pre-deal quote: standalone, incremental, netting benefit and bp/yr charge (rupees).

    Numbers are returned in rupees (not crore) so downstream code can scale consistently; the app
    converts to crore and bp/yr for display.
    """
    return cva_charge_bp(existing_trades, new_trade, sim, cfg, csa, spread, lgd, model=model)
