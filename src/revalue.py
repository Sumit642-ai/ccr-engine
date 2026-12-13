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
from src.simulate import vasicek_zcb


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
                        a: float, b: float, sigma: float) -> np.ndarray:
    """Value of an interest rate swap for the bank on every path and every grid date. Shape (n_paths, n_times).

    Fixed leg: the coupons still to be paid after t, each discounted with the Vasicek bond price P(t, t_i).
    Floating leg: the next floating coupon was already fixed at the last reset date (simple rate
    L = (1/P(t_reset, t_reset + tau) - 1) / tau), so it pays N*(1 + L*tau) at t_next (coupon plus the
    notional it is "re-lent"); after that the leg is a par floater. Floating leg value:
        N*(1 + L*tau)*P(t, t_next) - N*P(t, T_n)
    (the second term strips out the notional that would be repaid at maturity).
    Bank paying fixed gains when floating > fixed (sign flips for receive-fixed).

    Conventions: on an interior payment date the value is measured just AFTER that payment. On the
    final (maturity) date the value is the final net coupon, N*tau*(L - K) for pay-fixed, i.e. just
    BEFORE it settles. After maturity the value is 0. The grid may be uneven (lookback dates between
    the monthly dates); the payment dates, being on the monthly grid, are looked up by value.
    """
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

    # Fixed leg: coupon j is still to come on every date strictly before it (and on the final date itself)
    fixed_pv = np.zeros((n_paths, n_live))
    for j in pay_idx:
        upto = j + 1 if j == end else j
        fixed_pv[:, :upto] += notional * fixed_rate * tau * vasicek_zcb(rates[:, :upto], times[:upto], times[j], a, b, sigma)

    # Floating leg: L was fixed at the last reset date = latest payment date <= t (T - tau on the final date)
    n_reset = np.minimum(np.floor(t_live / tau + 1e-9).astype(int), n_pay - 1)
    reset_t = n_reset * tau
    next_t = reset_t + tau
    p_reset = vasicek_zcb(rates[:, _index_of(times, reset_t)], reset_t, next_t, a, b, sigma)
    libor = (1.0 / p_reset - 1.0) / tau
    p_next = vasicek_zcb(r_live, t_live, next_t, a, b, sigma)
    p_end = vasicek_zcb(r_live, t_live, times[end], a, b, sigma)
    float_pv = notional * ((1.0 + libor * tau) * p_next - p_end)

    values = np.zeros((n_paths, n_times))
    values[:, :n_live] = (float_pv - fixed_pv) if trade["pay_fixed"] else (fixed_pv - float_pv)
    return values


def fx_forward_values_on_grid(trade: dict[str, Any], times: np.ndarray, rates: np.ndarray,
                              fx: np.ndarray, r_usd: float, a: float, b: float,
                              sigma: float) -> np.ndarray:
    """Value of a USD/INR forward for the bank on every path and date. Shape (n_paths, n_times).

    Buying USD forward: we will receive N dollars (worth N * S_t today, discounted at the USD rate)
    and pay N * K rupees (discounted with the simulated INR bond price P(t, T)):
        value = N * (S_t * exp(-r_usd * (T - t)) - K * P_inr(t, T)),  sign flipped if selling.
    On the maturity date the value is the final payoff N * (S_T - K), just before settlement; after
    maturity the trade has settled and its value is 0.
    """
    n_paths, n_times = rates.shape
    maturity = trade["maturity"]
    alive = times <= maturity + 1e-9
    t = times[alive]
    p_inr = vasicek_zcb(rates[:, alive], t, maturity, a, b, sigma)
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
    columns = []
    for trade in config.TRADES.values():
        if trade["type"] == "IRS":
            columns.append(swap_values_on_grid(trade, times, rates, cfg.a, cfg.b, cfg.sigma))
        else:
            columns.append(fx_forward_values_on_grid(trade, times, rates, fx, cfg.r_usd,
                                                     cfg.a, cfg.b, cfg.sigma))
    return np.stack(columns, axis=2), list(config.TRADES.keys())


def price_portfolio_vasicek(cfg: SimulationConfig) -> pd.DataFrame:
    """Today's portfolio value on the Vasicek curve at r0, compared with the Week 1 flat curve.

    The simulation prices bonds with the Vasicek formula, so today's values must use it too, or
    the simulated values would jump at t=0. Columns: value in crore on each curve and the difference.
    Uses the same grid functions as the simulation, fed with a single path that sits at r0 and spot.
    """
    n_steps = cfg.n_steps
    times = np.arange(n_steps + 1) * cfg.dt
    sim = {"time": times, "rates": np.full((1, n_steps + 1), cfg.r0),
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
