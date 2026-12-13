"""Counterparty exposure: netting, collateral (CSA), and the EE / PFE95 / EPE profiles.

Exposure is what the bank would LOSE if the counterparty defaulted at that date, before any
recovery: only positive portfolio value counts, because if we owe them money we still have to pay.
Trade values V are from the bank's point of view, in rupees, with shape (n_paths, n_times, n_trades)
(or (n_paths, n_times) for a netted portfolio). Profiles are returned in rupees; summary() prints crore.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CRORE


def values_on_main_and_lookback(values: np.ndarray, sim: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pick out, from values on the union grid, the monthly exposure dates and their lookback dates (t - MPOR).

    Returns (V_main, V_lookback), both of shape (n_paths, n_months + 1, n_trades): V_lookback[:, k]
    is the portfolio value one margin period before date k, which sets the collateral held at date k.
    """
    return values[:, sim["main_idx"], :], values[:, sim["lookback_idx"], :]


def exposure_no_netting(V: np.ndarray) -> np.ndarray:
    """Exposure if every trade stands alone: sum over trades of max(V_j, 0).

    Without a netting agreement, on default we must pay what we owe on losing trades but can only
    claim recovery on the winning ones, so gains and losses do not offset. Shape (n_paths, n_times).
    """
    return np.maximum(V, 0.0).sum(axis=-1)


def exposure_netted(V: np.ndarray) -> np.ndarray:
    """Exposure with a netting agreement: max(sum over trades of V_j, 0).

    Netting lets us add up all trades first, so losses on some trades offset gains on others and
    only the net positive amount is at risk. Always <= exposure_no_netting. Shape (n_paths, n_times).
    """
    return np.maximum(V.sum(axis=-1), 0.0)


def collateral_balance(V_net_lookback: np.ndarray, threshold: float, mta: float) -> np.ndarray:
    """Collateral the bank holds on each path and date under a two-way CSA (negative = bank has posted).

    V_net_lookback is the NET portfolio value one margin period (MPOR) before each date, because
    margin calls are based on a value that is already 10 business days old when the collateral arrives.
      - Required collateral: ABC must post V - H when V > H (threshold H); the bank must post
        |V| - H when V < -H (shown as a negative balance); nothing is posted inside [-H, H].
      - Minimum transfer amount (MTA): collateral only moves if the required change is at least MTA,
        otherwise the old balance stays. This is applied path by path through time (balance starts at 0).
    Collateral the bank posted counts as negative: it can be lost if ABC defaults, so it adds exposure.
    Shape (n_paths, n_dates).
    """
    required = np.maximum(V_net_lookback - threshold, 0.0) - np.maximum(-V_net_lookback - threshold, 0.0)
    balance = np.zeros_like(required)
    previous = np.zeros(required.shape[0])
    for k in range(required.shape[1]):                   # loop over dates (balance depends on yesterday's), not paths
        moves = np.abs(required[:, k] - previous) >= mta
        previous = np.where(moves, required[:, k], previous)
        balance[:, k] = previous
    return balance


def exposure_collateralised(V_net: np.ndarray, collateral: np.ndarray) -> np.ndarray:
    """Exposure after collateral: max(V_net - C, 0).

    What we are owed (V_net) less the collateral we hold (C). If the bank has posted collateral
    (C < 0), that adds to the amount at risk. Shape (n_paths, n_dates).
    """
    return np.maximum(V_net - collateral, 0.0)


def exposure_cases(V_main: np.ndarray, V_lookback: np.ndarray, threshold: float,
                   mta: float) -> dict[str, np.ndarray]:
    """The three standard exposure cases, each of shape (n_paths, n_dates): no netting, netted, netted + collateral."""
    collateral = collateral_balance(V_lookback.sum(axis=-1), threshold, mta)
    return {"No netting": exposure_no_netting(V_main),
            "Netted": exposure_netted(V_main),
            "Netted + collateral": exposure_collateralised(V_main.sum(axis=-1), collateral)}


def profile(E: np.ndarray, times: np.ndarray, D: np.ndarray | None = None) -> pd.DataFrame:
    """Exposure profile over time: expected exposure, 95% potential future exposure, discounted EE.

    EE(t)   = average of exposure over all paths (the expected loss-given-default amount at t).
    PFE95(t) = 95th percentile: exposure we exceed only in 1 scenario out of 20 (a "bad case").
    EE_disc(t) = average of D(0,t) * exposure, the version used for CVA (needs D, shape like E).
    Amounts in rupees.
    """
    out = pd.DataFrame({"time": times, "EE": E.mean(axis=0), "PFE95": np.percentile(E, 95, axis=0)})
    if D is not None:
        out["EE_disc"] = (D * E).mean(axis=0)
    return out


def epe(ee: np.ndarray, times: np.ndarray) -> float:
    """Expected positive exposure: the time-average of EE over the whole horizon (trapezoid rule)."""
    return float(np.trapezoid(ee, times) / (times[-1] - times[0]))


def effective_ee(ee: np.ndarray) -> np.ndarray:
    """Effective EE: the running maximum of EE, so it never falls.

    Basel does not let a bank's capital drop just because the EE profile temporarily dips
    (for example when short trades mature but will be rolled), so EE is not allowed to decrease.
    """
    return np.maximum.accumulate(ee)


def effective_epe(ee: np.ndarray, times: np.ndarray, horizon: float = 1.0) -> float:
    """Effective EPE: the time-average of Effective EE over the first year (the Basel capital measure)."""
    keep = times <= horizon + 1e-9
    return float(np.trapezoid(effective_ee(ee)[keep], times[keep]) / (times[keep][-1] - times[keep][0]))


def summary(profiles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per case: peak EE, peak PFE95, EPE (full horizon), Effective EPE (first year), all in crore."""
    rows = {}
    for name, p in profiles.items():
        rows[name] = {"Peak EE": p["EE"].max() / CRORE,
                      "Peak PFE95": p["PFE95"].max() / CRORE,
                      "EPE (full horizon)": epe(p["EE"].to_numpy(), p["time"].to_numpy()) / CRORE,
                      "Effective EPE (1y)": effective_epe(p["EE"].to_numpy(), p["time"].to_numpy()) / CRORE}
    return pd.DataFrame(rows).T
