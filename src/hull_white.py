"""Hull-White 1-factor short-rate model, fitted exactly to the input INR zero curve.

Model:   dr(t) = (theta(t) - a * r(t)) dt + sigma dW(t)
Decomp:  r(t) = x(t) + alpha(t)
         dx(t) = -a x(t) dt + sigma dW(t), x(0) = 0        (an OU process)
         alpha(t) = f_M(0, t) + sigma^2 / (2 a^2) * (1 - exp(-a t))^2

Benefit vs Vasicek: HW reproduces today's whole curve P_M(0, T) exactly, so par swaps are
worth exactly 0 at t = 0. Vasicek only matches r(0) and a long-run mean, so even an "at-par"
book has a small residual value.

Conventions:
 - a and sigma are the user's historical Vasicek-style estimates by default. A bank would
   calibrate sigma (and often a) to INR swaption vols. INR swaption vols are not freely
   available, so we document this clearly and let the user change it.
 - we simulate x exactly (OU transition); we accumulate the integral of r with the trapezoid
   rule for stochastic discounting (an exact joint OU/integral simulation is possible but
   adds plumbing with little impact at our dt). The code states which it uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.curve import MarketCurve


@dataclass(frozen=True)
class HullWhite:
    """Hull-White 1-factor parameters plus the market curve they were fitted to.

    Fields:
      a:      mean-reversion speed (1/years)
      sigma:  short-rate volatility (decimal)
      curve:  the MarketCurve providing P_M(0, T) and f_M(0, t)
      a_source / sigma_source: free-text labels (e.g. "historical AR(1)")
    """
    a: float
    sigma: float
    curve: MarketCurve
    a_source: str = "historical (AR(1) on INR 3M)"
    sigma_source: str = "historical (AR(1) residuals); a bank would calibrate to INR swaption vols"

    # -------------------------------------------------------- alpha(t) and B(t, T)
    def alpha(self, t: np.ndarray | float) -> np.ndarray | float:
        """alpha(t) = f_M(0, t) + sigma^2/(2 a^2) * (1 - exp(-a t))^2. Shifts x to match the curve."""
        t = np.asarray(t, dtype=float)
        bracket = (1.0 - np.exp(-self.a * t)) ** 2
        return self.curve.forward(t) + (self.sigma ** 2) / (2.0 * self.a ** 2) * bracket

    def B(self, t: np.ndarray | float, T: np.ndarray | float) -> np.ndarray | float:
        """B(t, T) = (1 - exp(-a (T - t))) / a; the duration-like factor in P(t, T)."""
        return (1.0 - np.exp(-self.a * (np.asarray(T) - np.asarray(t)))) / self.a

    # -------------------------------------------------------- closed-form zero-coupon bond
    def zcb(self, t: float | np.ndarray, T: float | np.ndarray,
            r_t: np.ndarray | float) -> np.ndarray | float:
        """P(t, T) = A(t, T) * exp(-B(t, T) * r(t)), the HW closed-form bond price.

        A(t, T) = P_M(0, T) / P_M(0, t) * exp(B f_M(0, t) - sigma^2 / (4 a) * B^2 (1 - exp(-2 a t))).
        """
        t_arr = np.asarray(t, dtype=float)
        T_arr = np.asarray(T, dtype=float)
        r = np.asarray(r_t, dtype=float)

        P0T = self.curve.P(T_arr)
        P0t = self.curve.P(t_arr)
        fM0t = self.curve.forward(t_arr)
        B = self.B(t_arr, T_arr)
        two_at = 2.0 * self.a * t_arr
        A = (P0T / P0t) * np.exp(B * fM0t - (self.sigma ** 2) / (4.0 * self.a) * (B ** 2) * (1.0 - np.exp(-two_at)))
        return A * np.exp(-B * r)

    # ----------------------------------------------------- exact OU step for x(t)
    def _ou_step_std(self, dt: np.ndarray) -> np.ndarray:
        """Std-dev of the exact OU increment over dt: sqrt(sigma^2 (1 - exp(-2 a dt)) / (2 a))."""
        return self.sigma * np.sqrt((1.0 - np.exp(-2.0 * self.a * dt)) / (2.0 * self.a))

    def simulate(self, times: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Simulate r on `times` using exact OU for x, then r = x + alpha.

        Inputs:
          times:   (K,) array of grid times, times[0] = 0
          normals: (n_paths, K-1) standard normals (pre-correlated upstream if needed)

        Returns:
          rates: (n_paths, K) short rate r(t) on the grid, with r(0) = alpha(0) = f_M(0, 0)
          x:     (n_paths, K) underlying OU process, x(0) = 0
        """
        times = np.asarray(times, dtype=float)
        n_paths = normals.shape[0]
        K = times.shape[0]
        dt = np.diff(times)

        decay = np.exp(-self.a * dt)                        # (K-1,)
        stds = self._ou_step_std(dt)                        # (K-1,)

        x = np.zeros((n_paths, K))
        for k in range(K - 1):
            x[:, k + 1] = decay[k] * x[:, k] + stds[k] * normals[:, k]

        alpha = self.alpha(times)                           # (K,)
        rates = x + alpha[None, :]
        return rates, x

    def recover_x(self, rates: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Given simulated r on `times`, recover x = r - alpha(t) (handy for zcb() calls)."""
        return rates - self.alpha(np.asarray(times, dtype=float))[None, :]

    def zcb_from_rate(self, t: float, T: float, rates_at_t: np.ndarray) -> np.ndarray:
        """Convenience: given r(t) at a single date, return P(t, T) on each path."""
        x_t = rates_at_t - self.alpha(t)
        r_t = x_t + self.alpha(t)                           # = rates_at_t, written this way for clarity
        return self.zcb(t, T, r_t)


# -------------------------------- default historical params (clearly labelled)
def default_hull_white(curve: MarketCurve, *, a: float | None = None, sigma: float | None = None) -> HullWhite:
    """Build a HullWhite using the user's historical a/sigma (from src.config.SIM_CFG) unless overridden.

    These are the same a and sigma Vasicek uses. A bank would re-calibrate sigma (and often a)
    to INR swaption volatilities; those are not freely available, so we flag it in the field
    `sigma_source` on the returned object.
    """
    from src import config
    cfg = config.SIM_CFG
    return HullWhite(a=cfg.a if a is None else a,
                     sigma=cfg.sigma if sigma is None else sigma,
                     curve=curve)
