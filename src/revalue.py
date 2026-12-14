"""Revalue every trade on every simulated path and date (bank's point of view, amounts in rupees).

Everything is priced off the Vasicek curve (simulate.vasicek_zcb), including today (t=0), so the
simulated values are consistent with the model that generated the paths. Output arrays have shape
(n_paths, n_times) per trade, or (n_paths, n_times, n_trades) for the portfolio. Vectorised over
paths; we only loop over trades and payment dates.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE, SimulationConfig
from src.pricing import price_portfolio
from src.rate_model import RateModel, VasicekModel, build_rate_model
from src.simulate import vasicek_zcb


def _as_model(a: float | None, b: float | None, sigma: float | None,
              model: RateModel | None) -> RateModel:
    """Promote positional (a, b, sigma) Vasicek args or a `model=` kwarg to a RateModel."""
    if model is not None:
        return model
    if a is None or sigma is None:
        raise TypeError("pass either `model=` or all three of a, b, sigma for Vasicek pricing")
    return VasicekModel(a=a, b=b if b is not None else 0.0, sigma=sigma, r0=0.0)


def stochastic_discount(rates: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Path-by-path discount factor D(0,t) = exp(-integral of the short rate from 0 to t).

    A rupee at time t is worth less today the higher the rates were along the way, so each path
    has its own discount factor. The integral is approximated by the trapezoid rule (average of
    the rate at the start and end of each step, times the step length).
    Returns shape (n_paths, n_times); the first column is 1.
    """
    area = 0.5 * (rates[:, :-1] + rates[:, 1:]) * np.diff(times)
    integral = np.concatenate([np.zeros((rates.shape[0], 1)), np.cumsum(area, axis=1)], axis=1)
    return np.exp(-integral)


def _index_of(times: np.ndarray, targets: np.ndarray | float) -> np.ndarray:
    """Positions of the given dates inside the (sorted) time grid; error if a date is not on the grid."""
    targets = np.asarray(targets, dtype=float)
    idx = np.searchsorted(times, targets - 1e-9)
    if np.any(idx >= len(times)) or not np.allclose(times[np.minimum(idx, len(times) - 1)], targets, atol=1e-9):
        raise ValueError("payment and reset dates must lie on the simulation grid")
    return idx


def swap_values_on_grid(trade: dict[str, Any], times: np.ndarray, rates: np.ndarray,
                        a: float | None = None, b: float | None = None, sigma: float | None = None,
                        *, model: RateModel | None = None) -> np.ndarray:
    """Value of an interest rate swap for the bank on every path and every grid date. Shape (n_paths, n_times).

    Fixed leg: the coupons still to be paid after t, each discounted with the Vasicek bond price P(t, t_i).
    Floating leg: the next floating coupon was already fixed at the last reset date (simple rate
    L = (1/P(t_reset, t_reset + tau) - 1) / tau), so it pays N*(1 + L*tau) at t_next (coupon plus the
    notional it is "re-lent"); after that the leg is a par floater. Floating leg value:
        N*(1 + L*tau)*P(t, t_next) - N*P(t, T_n)
    (the second term strips out the notional that would be repaid at maturity).
    Bank paying fixed gains when floating > fixed (sign flips for receive-fixed).

    Convention: on EVERY payment date (interior and final) the swap is valued just BEFORE the coupon is
    paid, so the coupon due that day is still in the value; on the final date that is the final net coupon,
    N*tau*(L - K) for pay-fixed. After maturity the value is 0. The grid may be uneven (lookback dates
    between the monthly dates); payment dates, being on the monthly grid, are looked up by value.

    Pass either (a, b, sigma) positionally for Vasicek, OR `model=` for any RateModel.
    """
    model = _as_model(a, b, sigma, model)
    n_paths, n_times = rates.shape
    freq = int(trade.get("freq", 2))
    tau = 1.0 / freq
    n_pay = int(round(trade["maturity"] * freq))
    pay_times = tau * np.arange(1, n_pay + 1)
    if pay_times[-1] > times[-1] + 1e-9:
        raise ValueError("simulation horizon is shorter than the swap maturity")
    pay_idx = _index_of(times, pay_times)
    end = int(pay_idx[-1])                               # grid position of maturity
    n_live = end + 1                                     # dates up to and including maturity
    t_live, r_live = times[:n_live], rates[:, :n_live]
    notional, fixed_rate = trade["notional"], trade["fixed_rate"]

    # Fixed leg: coupon j is still to come on every date up to and including its own payment date
    fixed_pv = np.zeros((n_paths, n_live))
    for j in pay_idx:
        fixed_pv[:, :j + 1] += notional * fixed_rate * tau * model.zcb(rates[:, :j + 1], times[:j + 1], times[j])

    # Floating leg: L was fixed at the reset date that starts the period containing t; on a payment date that
    # period is the one ending today, so its coupon is still unpaid (reset = t - tau, next payment = t)
    n_reset = np.clip(np.ceil(t_live / tau - 1e-9).astype(int) - 1, 0, n_pay - 1)
    reset_t = n_reset * tau
    next_t = reset_t + tau
    p_reset = model.zcb(rates[:, _index_of(times, reset_t)], reset_t, next_t)
    libor = (1.0 / p_reset - 1.0) / tau
    p_next = model.zcb(r_live, t_live, next_t)
    p_end = model.zcb(r_live, t_live, times[end])
    float_pv = notional * ((1.0 + libor * tau) * p_next - p_end)

    values = np.zeros((n_paths, n_times))
    values[:, :n_live] = (float_pv - fixed_pv) if trade["pay_fixed"] else (fixed_pv - float_pv)
    return values


def fx_forward_values_on_grid(trade: dict[str, Any], times: np.ndarray, rates: np.ndarray,
                              fx: np.ndarray, r_usd: float,
                              a: float | None = None, b: float | None = None, sigma: float | None = None,
                              *, model: RateModel | None = None) -> np.ndarray:
    """Value of a USD/INR forward for the bank on every path and date. Shape (n_paths, n_times).

    Buying USD forward: we will receive N dollars (worth N * S_t today, discounted at the USD rate)
    and pay N * K rupees (discounted with the simulated INR bond price P(t, T)):
        value = N * (S_t * exp(-r_usd * (T - t)) - K * P_inr(t, T)),  sign flipped if selling.
    On the maturity date the value is the final payoff N * (S_T - K), just before settlement; after
    maturity the trade has settled and its value is 0.
    """
    model = _as_model(a, b, sigma, model)
    n_paths, n_times = rates.shape
    maturity = trade["maturity"]
    alive = times <= maturity + 1e-9
    t = times[alive]
    p_inr = model.zcb(rates[:, alive], t, maturity)
    value = trade["notional_usd"] * (fx[:, alive] * np.exp(-r_usd * (maturity - t)) - trade["strike"] * p_inr)
    values = np.zeros((n_paths, n_times))
    values[:, alive] = value if trade["buy_usd"] else -value
    return values


def revalue_portfolio(sim: dict[str, np.ndarray], cfg: SimulationConfig) -> tuple[np.ndarray, list[str]]:
    """Value the whole portfolio on every path and date.

    Returns (values, trade_ids) where values has shape (n_paths, n_times, n_trades), in rupees,
    from the bank's point of view. Netting later is just a sum over the last axis.
    """
    times, rates, fx = sim["time"], sim["rates"], sim["fx"]
    model = build_rate_model(cfg)
    columns = []
    for trade in config.TRADES.values():
        if trade["type"] == "IRS":
            columns.append(swap_values_on_grid(trade, times, rates, model=model))
        else:
            columns.append(fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd, model=model))
    return np.stack(columns, axis=2), list(config.TRADES.keys())


def price_portfolio_vasicek(cfg: SimulationConfig) -> pd.DataFrame:
    """Today's portfolio value under cfg.rate_model, compared with the Week 1 flat curve.

    The column is still named `vasicek_cr` for backward compatibility (the old function and its
    callers used that name); the values come from whichever model cfg.rate_model selects.

    The simulation prices bonds with that model, so today's values must use it too, or the simulated
    values would jump at t=0. For Hull-White the t=0 short rate is f_M(0, 0) (not cfg.r0), so we
    read it from the model rather than cfg.
    """
    model = build_rate_model(cfg)
    n_steps = cfg.n_steps
    times = np.arange(n_steps + 1) * cfg.dt
    sim = {"time": times, "rates": np.full((1, n_steps + 1), model.r0),
           "fx": np.full((1, n_steps + 1), cfg.spot)}
    values, ids = revalue_portfolio(sim, cfg)
    today = values[0, 0, :] / CRORE
    flat = price_portfolio()
    out = pd.DataFrame({"trade_id": ids, "type": flat["type"].iloc[:-1].to_numpy(),
                        "vasicek_cr": today, "flat_cr": flat["value_cr"].iloc[:-1].to_numpy()})
    total = pd.DataFrame([{"trade_id": "TOTAL (netted)", "type": "",
                           "vasicek_cr": out["vasicek_cr"].sum(), "flat_cr": out["flat_cr"].sum()}])
    out = pd.concat([out, total], ignore_index=True)
    out["diff_cr"] = out["vasicek_cr"] - out["flat_cr"]
    return out


if __name__ == "__main__":
    print(price_portfolio_vasicek(SimulationConfig()).to_string(index=False, float_format=lambda x: f"{x:,.4f}"))


def par_rate_vasicek(maturity: float, cfg: SimulationConfig, freq: int = 2) -> float:
    """Today's Vasicek par swap rate for the given maturity: the fixed rate that makes a new swap worth zero.

    Par = (1 - P(0, T_n)) / (tau * sum of P(0, t_i) over coupon dates); P(0, t) uses the Vasicek bond price
    at r0. Flat-curve 7% gives about 7.12%, because continuous 7% is 7.1239% in semi-annual terms; Vasicek
    adds a small convexity adjustment, so today's calibrated numbers come out a few basis points apart.
    """
    tau = 1.0 / freq
    n = int(round(maturity * freq))
    times = tau * np.arange(1, n + 1)
    dfs = vasicek_zcb(cfg.r0, 0.0, times, cfg.a, cfg.b, cfg.sigma)
    return float((1.0 - dfs[-1]) / (tau * dfs.sum()))


def build_trades(scenario: str, cfg: SimulationConfig) -> dict[str, dict[str, Any]]:
    """Return the trade dict for a named book scenario, using cfg.rate_model's par rates.

    "at_market":        each swap's fixed rate = model par rate + SPREAD_OVER_PAR; FX strikes
                        = fair forward at today's spot. This is what a desk would write TODAY.
    "legacy_7pct_book": the original 7.0% / 7.2% / 7.3% fixed rates in config.TRADES; FX strikes still
                        reset to fair forward at today's spot (FX forwards are short-dated and roll).
    Under Hull-White the par rate comes from the market curve, so at-par swaps cost exactly 0.
    """
    if scenario not in ("at_market", "legacy_7pct_book"):
        raise ValueError(f"Unknown book scenario {scenario!r}: pick 'at_market' or 'legacy_7pct_book'")
    model = build_rate_model(cfg)
    trades = {k: dict(v) for k, v in config.TRADES.items()}
    if scenario == "at_market":
        for tid, spread in config.SPREAD_OVER_PAR.items():
            trades[tid]["fixed_rate"] = round(model.par_rate(trades[tid]["maturity"]) + spread, 6)
    # No-arbitrage FX forward: K = S * P_usd(0, T) / P_inr(0, T). The INR bond price comes from the
    # active rate model, so under Vasicek this is Vasicek's P(0, T) and under Hull-White it matches
    # today's market curve exactly. Without this fix, HW used a flat INR rate (f_M(0, 0)) and left a
    # residual value on T4 / T5 at t = 0.
    import math
    for tid, T in (("T4", 1.0), ("T5", 2.0)):
        p_inr = float(model.zcb(model.r0, 0.0, T))
        trades[tid]["strike"] = round(cfg.spot * math.exp(-cfg.r_usd * T) / p_inr, 2)
    return trades
