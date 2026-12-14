"""Thin wrapper that lets the pipeline swap between Vasicek and Hull-White.

Both models expose the same three operations the rest of the engine needs:
  - simulate(cfg, times, z):   grow the short rate on a time grid
  - zcb(rates_at_t, t, T):     price a zero-coupon bond from a given (path, date)
  - par_rate(maturity, freq):  today's par swap rate (used by build_trades for at_market)
  - r0:                        today's short rate (used for t=0 pricing)

The RateModel is built from the simulation config via `build_rate_model(cfg)`, which picks
Vasicek or Hull-White based on `cfg.rate_model`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.simulate import simulate_vasicek, vasicek_zcb


class RateModel(Protocol):
    """Minimal interface every rate model must satisfy for the pipeline."""
    name: str
    r0: float

    def zcb(self, rates_at_t: np.ndarray | float, t: np.ndarray | float,
            T: np.ndarray | float) -> np.ndarray | float: ...

    def simulate(self, r0: float, times: np.ndarray, z: np.ndarray) -> np.ndarray: ...

    def par_rate(self, maturity: float, freq: int = 2) -> float: ...


# ------------------------------------------------------------------ Vasicek wrapper
@dataclass(frozen=True)
class VasicekModel:
    """Thin wrapper around the free `vasicek_zcb` / `simulate_vasicek` functions."""
    a: float
    b: float
    sigma: float
    r0: float
    name: str = "vasicek"

    def zcb(self, rates_at_t, t, T):
        """Vasicek P(t, T) given r(t). Uses the closed form in src.simulate."""
        return vasicek_zcb(rates_at_t, t, T, self.a, self.b, self.sigma)

    def simulate(self, r0, times, z):
        """Run Euler Vasicek over the (possibly uneven) `times` grid."""
        dts = np.diff(times)
        return simulate_vasicek(r0, self.a, self.b, self.sigma, dts, z)

    def par_rate(self, maturity: float, freq: int = 2) -> float:
        """Today's Vasicek par swap rate for a given maturity (same as revalue.par_rate_vasicek)."""
        tau = 1.0 / freq
        n = int(round(maturity * freq))
        times = tau * np.arange(1, n + 1)
        dfs = vasicek_zcb(self.r0, 0.0, times, self.a, self.b, self.sigma)
        return float((1.0 - dfs[-1]) / (tau * dfs.sum()))


# ------------------------------------------------------------- Hull-White wrapper
@dataclass(frozen=True)
class HullWhiteModel:
    """Wrap src.hull_white.HullWhite in the same 3-method interface the pipeline uses.

    r0 = f_M(0, 0) by construction, so the simulated short rate starts exactly on the curve.
    """
    hw: "object"                                        # src.hull_white.HullWhite (avoid import cycle)
    r0: float
    name: str = "hull_white"

    def zcb(self, rates_at_t, t, T):
        """HW closed-form bond price given the short rate on each path at date t."""
        return self.hw.zcb(t, T, np.asarray(rates_at_t, dtype=float))

    def simulate(self, r0, times, z):
        """Exact OU simulation of x(t), then r = x + alpha. r0 is derived from the curve, not passed in."""
        rates, _ = self.hw.simulate(times, z)
        return rates

    def par_rate(self, maturity: float, freq: int = 2) -> float:
        """Today's par swap rate from the MARKET curve: par = (1 - P(0, T_n)) / (tau * sum P(0, t_i))."""
        tau = 1.0 / freq
        n = int(round(maturity * freq))
        times = tau * np.arange(1, n + 1)
        dfs = self.hw.curve.P(times)
        return float((1.0 - dfs[-1]) / (tau * dfs.sum()))


# ----------------------------------------------------------------- factory
def build_rate_model(cfg) -> RateModel:
    """Build the rate model named in `cfg.rate_model` ("vasicek" or "hull_white").

    For Hull-White we load the market curve via src.curve.default_curve() and use cfg.a / cfg.sigma
    as the historical defaults. For Vasicek we also need cfg.b.
    """
    name = getattr(cfg, "rate_model", "vasicek")
    if name == "vasicek":
        return VasicekModel(a=cfg.a, b=cfg.b, sigma=cfg.sigma, r0=cfg.r0)
    if name == "hull_white":
        import os
        from src.curve import default_curve
        from src.hull_white import HullWhite
        # Honour the CCR_ALLOW_DEMO_CURVE env var so CI and local dev can run without a real curve;
        # production callers who do not set it will get a clear error pointing at data/inr_curve_YYYYMMDD.csv.
        curve = default_curve(demo=os.environ.get("CCR_ALLOW_DEMO_CURVE") == "1")
        hw = HullWhite(a=cfg.a, sigma=cfg.sigma, curve=curve)
        r0 = float(curve.forward(0.0))                   # r(0) = f_M(0, 0) in HW
        return HullWhiteModel(hw=hw, r0=r0)
    raise ValueError(f"Unknown rate_model {name!r}: pick 'vasicek' or 'hull_white'")
