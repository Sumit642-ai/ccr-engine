"""Credit valuation adjustment (CVA): the price of the counterparty's possible default.

CVA is the expected loss from ABC defaulting before the trades mature:
    CVA = LGD * sum over dates t_i of  [discounted EE(t_i)] * [probability ABC defaults in (t_{i-1}, t_i)]
Exposure profiles come from src/exposure.py (rupees); the credit curve is a flat hazard rate backed
out of the CDS spread. Amounts are rupees internally; print in crore.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src import config


def hazard_rate(spread: float, lgd: float) -> float:
    """Default intensity implied by a credit spread: lambda = spread / LGD (the "credit triangle").

    A bond/CDS spread pays for the expected yearly loss, which is (default probability per year) x (loss
    given default). So the yearly default probability is the spread divided by LGD. Flat in time.
    """
    return spread / lgd


def survival(times: np.ndarray, lam: float) -> np.ndarray:
    """Probability that the counterparty has NOT defaulted by each date: S(t) = exp(-lambda * t)."""
    return np.exp(-lam * np.asarray(times, dtype=float))


def default_prob_buckets(times: np.ndarray, lam: float) -> np.ndarray:
    """Probability of defaulting inside each interval: PD(t_{i-1}, t_i) = S(t_{i-1}) - S(t_i).

    Returns an array one shorter than times (one entry per interval); it sums to 1 - S(T).
    """
    s = survival(times, lam)
    return s[:-1] - s[1:]


def cva_independent(EE_disc: np.ndarray, times: np.ndarray, lam: float, lgd: float) -> float:
    """CVA assuming exposure and default are independent.

    CVA = LGD * sum_i EE_disc(t_i) * PD(t_{i-1}, t_i). EE_disc is the expected exposure already
    multiplied by the discount factor (column "EE_disc" from exposure.profile). In each month we
    ask: what would we lose if ABC defaulted then (exposure x LGD, in today's money), and how likely
    is a default in that month? Dates are the monthly main dates; the first entry (t=0) gets no weight.
    """
    return float(lgd * np.sum(np.asarray(EE_disc)[1:] * default_prob_buckets(times, lam)))


def cva_by_bucket(EE_disc: np.ndarray, times: np.ndarray, lam: float, lgd: float) -> pd.DataFrame:
    """CVA contribution per year (year k = dates in (k-1, k]) and each year's share of the total.

    Shows where in time the credit risk sits. Contributions add up to cva_independent.
    """
    contrib = lgd * np.asarray(EE_disc)[1:] * default_prob_buckets(times, lam)
    year = np.ceil(np.asarray(times)[1:] - 1e-9).astype(int)          # date t_i belongs to year ceil(t_i)
    years = np.arange(1, year.max() + 1)
    cva = np.array([contrib[year == y].sum() for y in years])
    return pd.DataFrame({"year": years, "cva": cva, "share": cva / cva.sum() if cva.sum() > 0 else 0.0})


def cs01(EE_disc: np.ndarray, times: np.ndarray, spread: float, lgd: float, bump: float = 1e-4) -> float:
    """CS01: change in CVA (rupees) if the credit spread rises by 1 basis point (bump and reprice).

    Tells a CVA desk how much a 1 bp move in ABC's spread costs, i.e. how much CDS protection to hold.
    LGD is held fixed, so the hazard rate rises by bump / LGD.
    """
    base = cva_independent(EE_disc, times, hazard_rate(spread, lgd), lgd)
    bumped = cva_independent(EE_disc, times, hazard_rate(spread + bump, lgd), lgd)
    return bumped - base


def total_notional(spot: float = config.SPOT_USDINR) -> float:
    """Sum of trade notionals in rupees (USD forwards converted at spot); the base for quoting CVA in bp."""
    total = 0.0
    for t in config.TRADES.values():
        total += t["notional"] if t["type"] == "IRS" else t["notional_usd"] * spot
    return total


def pathwise_survival(rates: np.ndarray, times: np.ndarray, lam: float,
                      beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Path-by-path survival probabilities when the default intensity depends on the INR rate.

    Wrong-way risk: when rates are high on a path the hazard is higher there:
        lambda_p(t) = c(t) * lam * exp(beta * z_p(t)),   z_p(t) = (r_p(t) - mean_t) / std_t
    (z is the standardised rate across paths; beta sets how strong the link is). The factor c(t) is
    chosen date by date so that the AVERAGE survival over paths equals the market survival exp(-lam t),
    so the link changes who defaults where, not the overall default probability. The hazard over
    (t_{i-1}, t_i] is held constant at its value at the start of the interval, so
        S_p(t_i) = S_p(t_{i-1}) * exp(-lambda_p(t_{i-1}) * dt).
    rates has shape (n_paths, n_dates). Returns (survival with the same shape, c of length n_dates).
    """
    n_paths, n_dates = rates.shape
    surv = np.ones((n_paths, n_dates))
    c = np.ones(n_dates)
    if lam == 0:
        return surv, c
    std = rates.std(axis=0)
    z = np.where(std > 0, (rates - rates.mean(axis=0)) / np.where(std > 0, std, 1.0), 0.0)
    shape = np.exp(beta * z)
    for i in range(1, n_dates):                           # loop over dates (survival builds up), not paths
        dt = times[i] - times[i - 1]
        prev, exponent = surv[:, i - 1], lam * dt * shape[:, i - 1]
        target = np.exp(-lam * times[i])

        def gap(x: float) -> float:
            """Average survival at t_i minus the market survival, as a function of c."""
            return float(np.mean(prev * np.exp(-x * exponent)) - target)

        hi = 1.0
        while gap(hi) > 0:                                # find a c big enough to push average survival below target
            hi *= 2.0
        c[i] = brentq(gap, 0.0, hi, xtol=1e-14, rtol=1e-13)
        surv[:, i] = prev * np.exp(-c[i] * exponent)
    return surv, c


def cva_wrong_way(E: np.ndarray, D: np.ndarray, rates: np.ndarray, times: np.ndarray,
                  lam: float, lgd: float, beta: float) -> float:
    """CVA when default risk is linked to the interest rate (wrong-way / right-way risk).

    CVA = LGD * mean over paths of sum_i D_p(t_i) * E_p(t_i) * (S_p(t_{i-1}) - S_p(t_i)).
    Now the default probability differs by path, so it is multiplied path by path with the exposure
    on that path (not the average exposure). If beta > 0, ABC is likelier to default exactly on the
    paths where rates are high and we are owed the most, so CVA rises. beta = 0 reproduces
    cva_independent. E, D, rates all have shape (n_paths, n_dates) on the monthly dates.
    """
    surv, _ = pathwise_survival(rates, times, lam, beta)
    pd_paths = surv[:, :-1] - surv[:, 1:]
    return float(lgd * np.mean(np.sum(D[:, 1:] * E[:, 1:] * pd_paths, axis=1)))
