"""Monte Carlo simulation of the INR short rate (Vasicek) and USD/INR (GBM), correlated.

Everything is vectorised over paths: arrays have shape (n_paths, n_steps + 1), where
column 0 is today and column k is k time steps ahead.
"""
from __future__ import annotations

import numpy as np

from src.config import SimulationConfig


def correlated_normals(n_paths: int, n_steps: int, rho: float,
                       seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw two sets of random shocks that are correlated with each other.

    Rates and FX do not move independently (e.g. in stress both can move together), so their
    random shocks must have correlation rho. We draw independent standard normals and mix them
    with the Cholesky factor L of the correlation matrix [[1, rho], [rho, 1]]; the mixed shocks
    keep mean 0 and variance 1 but have correlation rho.

    Returns (z_rate, z_fx), each of shape (n_paths, n_steps).
    """
    corr = np.array([[1.0, rho], [rho, 1.0]])
    chol = np.linalg.cholesky(corr)                      # lower-triangular L, L @ L.T = corr
    rng = np.random.default_rng(seed)
    independent = rng.standard_normal((n_paths, n_steps, 2))
    correlated = independent @ chol.T                    # each (z1, z2) pair becomes L @ (z1, z2)
    return correlated[..., 0], correlated[..., 1]


def simulate_vasicek(r0: float, a: float, b: float, sigma: float, dt: float | np.ndarray,
                     z: np.ndarray) -> np.ndarray:
    """Simulate the short interest rate with the Vasicek model (Euler scheme).

    Each month the rate is pulled back towards its long-run level b at speed a, and is also
    knocked around by a random shock of size sigma:
        r_next = r + a * (b - r) * dt + sigma * sqrt(dt) * z
    dt may be one number (equal steps) or an array with one length per step (uneven grid).
    Returns an array of shape (n_paths, n_steps + 1) whose first column is r0.
    """
    n_paths, n_steps = z.shape
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (n_steps,))
    r = np.empty((n_paths, n_steps + 1))
    r[:, 0] = r0
    for k in range(n_steps):                             # loop over time (needed: path-dependent), not paths
        r[:, k + 1] = r[:, k] + a * (b - r[:, k]) * dts[k] + sigma * np.sqrt(dts[k]) * z[:, k]
    return r


def simulate_fx_gbm(spot: float, r_inr: np.ndarray, r_usd: float, sigma_fx: float,
                    dt: float | np.ndarray, z: np.ndarray) -> np.ndarray:
    """Simulate USD/INR (rupees per dollar) as geometric Brownian motion, exact log scheme.

    Under the risk-neutral measure the rupee price of a dollar grows at (INR rate - USD rate):
    holding dollars earns the USD rate, so the dollar must appreciate by the interest-rate gap.
    We use each path's own simulated INR rate for the drift. Working in logs gives a step that
    is exact and keeps the rate positive:
        S_next = S * exp((r_inr - r_usd - 0.5 * sigma_fx^2) * dt + sigma_fx * sqrt(dt) * z)
    r_inr has shape (n_paths, n_steps + 1); the rate at the start of each step is used.
    dt may be one number or an array with one length per step (uneven grid).
    Returns an array of shape (n_paths, n_steps + 1) whose first column is spot.
    """
    drift = (r_inr[:, :-1] - r_usd - 0.5 * sigma_fx ** 2) * dt
    log_steps = drift + sigma_fx * np.sqrt(dt) * z
    cum_log = np.concatenate([np.zeros((z.shape[0], 1)), np.cumsum(log_steps, axis=1)], axis=1)
    return spot * np.exp(cum_log)                         # exp(0) = 1, so column 0 is exactly spot


def vasicek_zcb(r_t: float | np.ndarray, t: float | np.ndarray, T: float | np.ndarray,
                a: float, b: float, sigma: float) -> float | np.ndarray:
    """Price at time t of a zero-coupon bond paying 1 rupee at time T, if the short rate is r_t.

    This is what 1 rupee at T is worth today under the Vasicek model; it is the discount factor
    we will use to revalue swaps on every simulated path. Closed form:
        P(t,T) = A * exp(-B * r_t),  B = (1 - exp(-a*tau)) / a,  tau = T - t
        A = exp((b - sigma^2 / (2 a^2)) * (B - tau) - sigma^2 * B^2 / (4 a))
    Works on a whole array of r_t (one per path) at once.
    """
    tau = T - t
    big_b = (1.0 - np.exp(-a * tau)) / a
    ln_a = (b - sigma ** 2 / (2 * a ** 2)) * (big_b - tau) - sigma ** 2 * big_b ** 2 / (4 * a)
    return np.exp(ln_a - big_b * np.asarray(r_t))


def build_time_grid(horizon: float, dt: float,
                    mpor: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the simulation time grid: monthly exposure dates plus one "lookback" date per month.

    With a margin agreement, the collateral held at date t is based on the portfolio value one
    margin period of risk (MPOR) earlier, i.e. at t - mpor. We want that value to be SIMULATED, not
    interpolated, so we add the dates t - mpor to the grid. The result is the sorted union of
      main dates      k * dt             (k = 0..n_steps)   -> where exposure is measured
      lookback dates  k * dt - mpor      (floored at 0)     -> where the collateral value is read
    Returns (times, main_idx, lookback_idx): the union grid, and for every main date the position
    of that date and of its lookback date inside the grid. With mpor = 0 the grid is just the
    monthly grid and both index arrays are 0..n_steps.
    """
    n_steps = int(round(horizon / dt))
    main = np.round(np.arange(n_steps + 1) * dt, 12)
    if mpor <= 0:
        idx = np.arange(n_steps + 1)
        return main, idx, idx
    lookback = np.round(np.maximum(main - mpor, 0.0), 12)    # at t=0 there is no earlier date: use 0
    times = np.unique(np.concatenate([main, lookback]))
    return times, np.searchsorted(times, main), np.searchsorted(times, lookback)


def simulate_all(cfg: SimulationConfig, mpor: float = 0.0) -> dict[str, np.ndarray]:
    """Run the full simulation: correlated shocks, then rates, then FX using those rates.

    With mpor = 0 (default) the grid is the monthly grid. With mpor > 0 the grid also contains the
    lookback dates t - mpor (see build_time_grid); steps are then uneven and each step uses its own
    length, so rates and FX on the monthly dates keep the same statistics.

    The rate model is picked by `cfg.rate_model`:
      - "vasicek":    Euler Vasicek with (a, b, sigma).
      - "hull_white": exact OU for x, r = x + alpha, with alpha fitted to today's INR curve.

    Returns a dict with
      "time":         (n_times,)             time grid in years
      "rates":        (n_paths, n_times)     INR short rate on each path
      "fx":           (n_paths, n_times)     USD/INR on each path
      "main_idx":     (n_steps + 1,)         grid positions of the monthly exposure dates
      "lookback_idx": (n_steps + 1,)         grid positions of each date's lookback date (t - mpor)
    """
    from src.rate_model import build_rate_model
    time, main_idx, lookback_idx = build_time_grid(cfg.horizon, cfg.dt, mpor)
    dts = np.diff(time)
    z_rate, z_fx = correlated_normals(cfg.n_paths, len(dts), cfg.rho, cfg.seed)
    model = build_rate_model(cfg)
    # Exact OU (HW) needs the actual time grid, not just increments; both models accept `times`.
    rates = model.simulate(model.r0, time, z_rate)
    fx = simulate_fx_gbm(cfg.spot, rates, cfg.r_usd, cfg.sigma_fx, dts, z_fx)
    return {"time": time, "rates": rates, "fx": fx, "main_idx": main_idx, "lookback_idx": lookback_idx,
            "rate_model": cfg.rate_model, "z_rate": z_rate}
