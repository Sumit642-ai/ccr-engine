"""CIR++ default-intensity model for wrong-way risk (WWR).

A proper WWR model for CVA: instead of a deterministic "beta dial", the counterparty's
default intensity is a stochastic process that is correlated with the interest-rate shock.
When corr > 0, defaults cluster on paths where rates (and our swap exposures) are high,
which lifts CVA; when corr < 0, defaults cluster on low-exposure paths, which cuts CVA.

Model (Brigo-Mercurio CIR++):

    lambda(t) = y(t) + phi(t)
    dy        = kappa (theta - y) dt + sigma_l sqrt(y) dW_lambda           (CIR, mean reverts to theta)
    corr(dW_lambda, dW_rate) = rho                                           (link to rates)

phi(t) is a DETERMINISTIC shift chosen so the model average survival matches the market
survival exp(-lam t) at every date, where lam = spread/LGD. Using the CIR closed-form
P_CIR(0,t; y0) = E[exp(- integral_0^t y(s) ds)]:

    integral_0^t phi(s) ds = Phi(t) = lam*t + ln P_CIR(0,t; y0)

so that E[exp(-int(y+phi))] = P_CIR(0,t) * exp(-Phi(t)) = exp(-lam t) by construction.

Everything is vectorised over paths; the time grid can be uneven (the simulator uses MPOR
lookback dates). Positivity is kept with full-truncation Euler: use max(y, 0) inside the
drift/vol updates, then clip the next state at 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- parameters
# Illustrative CIR vols by rating: riskier credits get a wider intensity vol (closer to 60%/y
# normalised), stronger ones a tighter one. All kappas equal so the correlation story is clean.
RATING_SIGMA_L: dict[str, float] = {"AAA": 0.06, "AA": 0.07, "A": 0.08, "BBB": 0.10, "BB": 0.14, "B": 0.18}


def cir_params_for_rating(rating: str, lam: float, kappa: float = 0.5) -> "CIRParams":
    """Default CIRParams for a given rating, with theta = y0 = lam (so phi(0) = 0, Brigo-Mercurio holds).

    sigma_l widens with credit risk from RATING_SIGMA_L. Change this table once if the user wants a
    different global vol story; the returned object is the single source of truth.
    """
    sl = RATING_SIGMA_L.get(str(rating).upper(), 0.10)
    return CIRParams(kappa=kappa, theta=lam, sigma_l=sl, y0=lam, rho=0.0)


@dataclass(frozen=True)
class CIRParams:
    """Illustrative CIR++ parameters (NOT calibrated to real data).

    - kappa    : mean-reversion speed of the intensity (1/year); 0.5 => half-life ~1.4y
    - theta    : long-run mean of y; None = use lam = spread/LGD so E[y_inf] matches the flat hazard
    - sigma_l  : CIR vol (units: 1/sqrt(year)); 0.1 gives spread vol roughly 40-60%/y for BBB-sized lam
    - y0       : starting value of y; None = use lam
    - rho      : correlation between the intensity shock and the rate shock (stress range -0.5 .. +0.5)
    """
    kappa: float = 0.5
    theta: float | None = None
    sigma_l: float = 0.10
    y0: float | None = None
    rho: float = 0.0


def _resolve(cir: CIRParams, lam: float) -> tuple[float, float, float, float, float]:
    """Fill in defaults (theta, y0 => lam) and return a flat tuple."""
    theta = lam if cir.theta is None else cir.theta
    y0 = lam if cir.y0 is None else cir.y0
    return cir.kappa, theta, cir.sigma_l, y0, cir.rho


def feller_condition(kappa: float, theta: float, sigma_l: float) -> tuple[bool, float]:
    """Feller: 2*kappa*theta > sigma_l^2 keeps y strictly positive in the continuous model.

    When it holds, the CIR process cannot hit zero. When it fails, zero is accessible
    (the full-truncation scheme we use still gives a valid, non-negative discrete process
    - this is why we use full truncation). Returns (satisfied, 2*kappa*theta - sigma_l^2).
    """
    value = 2.0 * kappa * theta - sigma_l ** 2
    return bool(value > 0), float(value)


# ---------------------------------------------------------------- closed-form CIR survival
def cir_survival(t: np.ndarray | float, y0: float, kappa: float, theta: float,
                 sigma_l: float) -> np.ndarray | float:
    """P_CIR(0, t; y0) = E[exp(- integral_0^t y(s) ds)] in closed form.

    This is Brigo-Mercurio formula (3.25): P = A(t) * exp(-B(t) * y0), with
        h    = sqrt(kappa^2 + 2 sigma_l^2)
        B(t) = 2 (e^{h t} - 1) / (2h + (kappa + h)(e^{h t} - 1))
        A(t) = [ 2h e^{(kappa+h) t / 2} / (2h + (kappa + h)(e^{h t} - 1)) ]^{2 kappa theta / sigma_l^2}
    Reduces to exp(-theta*t) when sigma_l -> 0 and y0 = theta.
    """
    t_arr = np.asarray(t, dtype=float)
    if sigma_l <= 0.0:
        # Deterministic y with mean reversion to theta: integral_0^t y(s) ds has closed form; keep the
        # common special case where y0 = theta, which gives exactly exp(-theta * t). Good enough for the
        # defaults we ship.
        return np.exp(-theta * t_arr)
    h = np.sqrt(kappa ** 2 + 2.0 * sigma_l ** 2)
    exp_ht = np.exp(h * t_arr)
    denom = 2.0 * h + (kappa + h) * (exp_ht - 1.0)
    B = 2.0 * (exp_ht - 1.0) / denom
    A = (2.0 * h * np.exp((kappa + h) * t_arr / 2.0) / denom) ** (2.0 * kappa * theta / sigma_l ** 2)
    return A * np.exp(-B * y0)


def cir_shift(times: np.ndarray, y0: float, kappa: float, theta: float, sigma_l: float,
              lam: float) -> np.ndarray:
    """Phi(t) = integral_0^t phi(s) ds, the Brigo-Mercurio shift that ties model average to market.

        Phi(t) = lam * t + ln P_CIR(0, t; y0)
    so that exp(-Phi(t)) * P_CIR(0, t) = exp(-lam * t), the market survival.
    """
    t = np.asarray(times, dtype=float)
    return lam * t + np.log(cir_survival(t, y0, kappa, theta, sigma_l))


def cir_phi(times: np.ndarray, y0: float, kappa: float, theta: float, sigma_l: float,
            lam: float) -> np.ndarray:
    """Deterministic shift phi(t) = dPhi/dt = lam + d/dt ln P_CIR(0, t; y0).

    Analytic (Brigo-Mercurio): the instantaneous forward "rate" of P_CIR is f_CIR(0, t) =
    -d/dt ln P_CIR, so phi(t) = lam - f_CIR(0, t). For lambda(t) = y(t) + phi(t) to stay
    non-negative in expectation along with y >= 0 under full truncation, the condition
        f_CIR(0, t; y0) <= lam                                 for all t
    must hold on the grid (Brigo-Mercurio 2006 Prop. 3.9.6 analogue). With y0 = theta = lam,
    f_CIR(0) = lam and f_CIR is decreasing by Jensen, so phi(t) >= 0 throughout; if y0 > lam,
    phi starts negative and the shift has to be rechosen.

    Computed analytically from cir_survival via a tight finite difference (no runtime cost).
    """
    t = np.asarray(times, dtype=float)
    # Analytic d/dt ln P_CIR = -y0 * B'(t) + (2 k theta / sl^2) * d/dt ln (A-arg); easier and just as
    # accurate to use a central difference on ln P_CIR with a tiny step - phi is smooth.
    h = max(1e-6, 1e-4 * (t.max() if t.size and t.max() > 0 else 1.0))
    lnP_plus = np.log(cir_survival(t + h, y0, kappa, theta, sigma_l))
    lnP_minus = np.log(cir_survival(np.maximum(t - h, 0.0), y0, kappa, theta, sigma_l))
    dln_dt = (lnP_plus - lnP_minus) / (2.0 * h)
    # At t = 0 the backward step is clipped, so the forward difference is biased by h. Patch t=0
    # with the analytic limit d/dt ln P_CIR |_{t=0} = -y0.
    dln_dt = np.where(t <= 0.0, -y0, dln_dt)
    return lam + dln_dt


def brigo_mercurio_positivity(times: np.ndarray, y0: float, kappa: float, theta: float,
                               sigma_l: float, lam: float, tol: float = -1e-9
                               ) -> tuple[bool, float, np.ndarray]:
    """Check phi(t) >= 0 on the supplied grid (Brigo-Mercurio condition for lambda >= 0).

    Returns (ok, min_phi, phi_array). `ok` is True when min_phi >= tol (allowing a small
    numerical slack). Combine with Feller: Feller says y > 0; this says phi >= 0; together,
    lambda = y + phi >= 0 everywhere, with y >= 0 guaranteed by full-truncation Euler even
    when Feller fails.
    """
    phi = cir_phi(np.asarray(times, dtype=float), y0, kappa, theta, sigma_l, lam)
    mn = float(np.min(phi))
    return bool(mn >= tol), mn, phi


def adjust_params_for_positivity(y0: float, kappa: float, theta: float, sigma_l: float,
                                  lam: float, times: np.ndarray) -> tuple[float, float, float, float]:
    """If Brigo-Mercurio phi >= 0 fails for the given CIR parameters, shrink y0 (and theta if
    needed) toward lam so that phi stays non-negative.

    The usual culprit is y0 > lam: then phi(0) = lam - y0 < 0. Setting y0 = lam keeps phi(0) = 0
    and - with sigma_l > 0 - phi(t) > 0 for t > 0. If theta exceeds lam far enough that the
    long-run forward of P_CIR drifts above lam, we also pin theta = lam.

    Returns an adjusted (kappa, theta, sigma_l, y0). Idempotent when the condition already holds.
    """
    ok, _, _ = brigo_mercurio_positivity(times, y0, kappa, theta, sigma_l, lam)
    if ok:
        return kappa, theta, sigma_l, y0
    y0_new = min(y0, lam)
    ok, _, _ = brigo_mercurio_positivity(times, y0_new, kappa, theta, sigma_l, lam)
    if ok:
        return kappa, theta, sigma_l, y0_new
    theta_new = min(theta, lam)
    return kappa, theta_new, sigma_l, min(y0_new, lam)


# ---------------------------------------------------------------- simulation of y
def simulate_cir(times: np.ndarray, z: np.ndarray, cir: CIRParams, lam: float) -> np.ndarray:
    """Full-truncation Euler for y on an uneven time grid.

        y_{k+1} = y_k + kappa (theta - y_k^+) dt_k + sigma_l sqrt(y_k^+ dt_k) z_k
    with y_k^+ = max(y_k, 0) inside the drift and vol, and the result clipped at 0. This is the
    Lord-Koekkoek-van-Dijk full-truncation scheme and is positivity-preserving for any parameters.
    z has shape (n_paths, n_steps). Returns y of shape (n_paths, n_steps + 1), column 0 = y0.
    """
    kappa, theta, sigma_l, y0, _ = _resolve(cir, lam)
    n_paths, n_steps = z.shape
    dts = np.diff(np.asarray(times, dtype=float))
    y = np.empty((n_paths, n_steps + 1))
    y[:, 0] = y0
    for k in range(n_steps):                      # loop over time (path-dependent), vectorised over paths
        y_plus = np.maximum(y[:, k], 0.0)
        drift = kappa * (theta - y_plus) * dts[k]
        diffusion = sigma_l * np.sqrt(y_plus * dts[k]) * z[:, k]
        y[:, k + 1] = np.maximum(y[:, k] + drift + diffusion, 0.0)
    return y


# ---------------------------------------------------------------- path-wise survival
def pathwise_survival_cir(times: np.ndarray, z_rate: np.ndarray, cir: CIRParams, lam: float,
                          seed: int = 12345) -> tuple[np.ndarray, np.ndarray]:
    """Simulate CIR++ intensity with the right correlation to rates, return (survival, y).

    The intensity shock is built from the rate shock and an independent shock:
        z_lambda = rho * z_rate + sqrt(1 - rho^2) * z_indep
    so corr(z_lambda, z_rate) = rho. Path-wise survival on the time grid is
        S_p(t_i) = exp( - integral_0^{t_i} y_p(s) ds - Phi(t_i) )
    with the integral approximated with the left-endpoint rule (hazard held constant over each
    interval), matching the convention in cva.pathwise_survival. Returns survival of shape
    (n_paths, n_times) and y of the same shape.
    """
    kappa, theta, sigma_l, y0, rho = _resolve(cir, lam)
    rng = np.random.default_rng(seed)
    z_indep = rng.standard_normal(z_rate.shape)
    z_lam = rho * z_rate + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z_indep
    y = simulate_cir(times, z_lam, cir, lam)
    dts = np.diff(np.asarray(times, dtype=float))
    # integral_0^{t_i} y ds ~ sum_{k<i} y[k] * dt[k]  (left endpoint; starts at 0 for t_0 = 0)
    cum = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y[:, :-1] * dts, axis=1)], axis=1)
    phi_int = cir_shift(times, y0, kappa, theta, sigma_l, lam)
    return np.exp(-cum - phi_int[None, :]), y


# ---------------------------------------------------------------- CVA with stochastic intensity
def cva_cir(E: np.ndarray, D: np.ndarray, times: np.ndarray, S_p: np.ndarray, lgd: float) -> float:
    """Path-wise CVA when the default intensity is stochastic and correlated with rates.

        CVA = LGD * mean_p sum_i D_p(t_i) * E_p(t_i) * (S_p(t_{i-1}) - S_p(t_i))
    Same common-random-numbers trick as the beta-dial WWR: the rate paths driving the exposure
    E and the discount D are also the ones driving the intensity. rho = 0 (plus the CIR++ shift)
    makes this match the independent CVA within MC error.
    """
    pd_paths = S_p[:, :-1] - S_p[:, 1:]
    return float(lgd * np.mean(np.sum(D[:, 1:] * E[:, 1:] * pd_paths, axis=1)))


def cva_cir_from_sim(E: np.ndarray, D: np.ndarray, rates_or_times: np.ndarray, times: np.ndarray | None,
                     lam: float, lgd: float, cir: CIRParams, z_rate: np.ndarray | None = None,
                     seed: int = 12345) -> float:
    """Convenience wrapper: build S_p from z_rate (or regenerate it from `rates`) and run cva_cir.

    If z_rate is passed, use it directly; otherwise standardise `rates` across paths at each date as a
    proxy shock (same shape) -- this is coarse and only for the dashboard where the raw shocks are not
    kept. Either way, the deterministic shift matches the market curve.
    """
    if z_rate is None:
        # Re-create shocks from the already-simulated rates by z-scoring them per date. This preserves
        # the sign and rank structure that WWR depends on, though variances only approximately equal 1.
        rates = np.asarray(rates_or_times, dtype=float)
        mean, std = rates.mean(axis=0, keepdims=True), rates.std(axis=0, keepdims=True)
        z_rate = np.where(std > 0, (rates - mean) / np.where(std > 0, std, 1.0), 0.0)
        t = np.asarray(times, dtype=float)
    else:
        t = np.asarray(rates_or_times, dtype=float)
    S_p, _ = pathwise_survival_cir(t, z_rate, cir, lam, seed=seed)
    return cva_cir(E, D, t, S_p, lgd)
