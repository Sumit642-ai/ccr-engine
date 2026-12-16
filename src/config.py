"""All inputs for the CCR engine in one place: trades, market data, counterparty, CSA.

Amounts are in rupees internally (1 crore = 10,000,000 rupees). Print in crore.
Trades are from the BANK's point of view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CRORE: float = 1e7  # rupees per crore

# ---------------------------------------------------------------- market data
# Placeholder market values and model parameters (used when USE_CALIBRATED is False or the CSV load fails)
PLACEHOLDER: dict[str, float] = {
    "r0": 0.07,        # flat INR short rate
    "r_usd": 0.045,    # flat USD rate (not calibrated from a file: not used by the simulation's drift)
    "spot": 85.0,      # USD/INR spot
    "a": 0.15, "b": 0.07, "sigma": 0.01,                                # Vasicek
    "sigma_fx": 0.05, "rho": 0.2,                                        # FX vol + correlation
}
import os as _os
# Default to calibrated params in production (app, compare, run_results). The test suite sets
# CCR_FORCE_PLACEHOLDERS=1 in conftest so its frozen numbers keep matching the Vasicek placeholder
# values they were written against.
USE_CALIBRATED: bool = _os.environ.get("CCR_FORCE_PLACEHOLDERS") != "1"
DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"
# Needed early because src.calibrate reads config.BUSINESS_DAYS_PER_YEAR during the calibrated load below.
BUSINESS_DAYS_PER_YEAR: int = 250   # one convention everywhere (SA-CCR, MPOR, FX vol annualisation)

# Today's starting INR short rate, in decimal. Typed in by hand because the FRED series
# INDIR3TIB01STM stops before today. Look up the latest RBI 91-day T-bill cut-off yield
# (e.g. on the RBI website or a news site) and paste it here, as a decimal (0.0561 = 5.61%).
# When None, calibration falls back to the latest observation in the T-bill CSV.
R0_OVERRIDE: float | None = 0.0561

# ---------------------------------------------------------------- book scenario
# "at_market": fixed rates are set from today's Vasicek par rates plus SPREAD_OVER_PAR (refreshed
# whenever the data is refreshed). "legacy_7pct_book": the original 7.0% / 7.2% / 7.3% fixed rates.
# The pipeline (scripts/run_results.py) reads this; tests use build_trades(scenario, cfg) directly
# so they don't depend on this default.
BOOK_SCENARIO: str = "at_market"

# -------------------------------------------------------------------- rate model
# "hull_white": 1-factor HW fitted exactly to today's INR zero curve (see src/curve.py and src/hull_white.py).
# "vasicek":    simple 1-factor Vasicek with (a, b, sigma); keeps the Week 1-9 behaviour for comparison.
# RATE_MODEL is the DEFAULT the engine / app use; SimulationConfig.rate_model can override per-call.
RATE_MODEL: str = "hull_white"

# Spreads (decimal) of each swap's fixed rate over today's Vasicek par rate, from the bank's side:
# a negative spread means the bank pays BELOW par (good for a pay-fixed swap).
SPREAD_OVER_PAR: dict[str, float] = {
    "T1": -0.0012,   # bank pays par(5y) - 12 bp
    "T2": 0.0008,    # bank receives par(3y) + 8 bp
    "T3": 0.0018,    # bank pays par(10y) + 18 bp
}

_SOURCE = "placeholder"
_calibrated: dict[str, float] = {}
if USE_CALIBRATED:
    try:                                                                 # local import to avoid a cycle
        from src.calibrate import calibrated_params_from_files
        _calibrated = calibrated_params_from_files(r0_override=R0_OVERRIDE)
        _SOURCE = "calibrated"
    except Exception as exc:
        import warnings
        warnings.warn(f"Could not load calibrated parameters ({exc!s}); using placeholders.", UserWarning, stacklevel=2)

R_INR: float = _calibrated.get("r0", PLACEHOLDER["r0"])                 # today's flat INR rate
R_USD: float = _calibrated.get("r_usd", PLACEHOLDER["r_usd"])           # flat USD rate
SPOT_USDINR: float = _calibrated.get("spot", PLACEHOLDER["spot"])       # USD/INR spot (placeholder until calibrated)
PARAM_SOURCE: str = _SOURCE


def fair_forward(spot: float, maturity: float, r_dom: float, r_for: float) -> float:
    """Fair forward FX rate (INR per USD) by covered interest parity: S * exp((r_dom - r_for) * T).

    This is the strike at which a forward costs nothing to enter.
    """
    return spot * math.exp((r_dom - r_for) * maturity)


# --------------------------------------------------------------------- trades
# Swaps: notional in rupees, fixed rate, maturity in years, pay_fixed from the bank's side.
# FX forwards: notional in USD, strike K = fair forward at inception (2 dp), buy_usd from the bank's side.
TRADES: dict[str, dict[str, Any]] = {
    "T1": {"type": "IRS", "notional": 100 * CRORE, "fixed_rate": 0.070, "maturity": 5.0,
           "pay_fixed": True, "freq": 2},
    "T2": {"type": "IRS", "notional": 50 * CRORE, "fixed_rate": 0.072, "maturity": 3.0,
           "pay_fixed": False, "freq": 2},
    "T3": {"type": "IRS", "notional": 75 * CRORE, "fixed_rate": 0.073, "maturity": 10.0,
           "pay_fixed": True, "freq": 2},
    "T4": {"type": "FXFWD", "notional_usd": 10e6,
           "strike": round(fair_forward(SPOT_USDINR, 1.0, R_INR, R_USD), 2),
           "maturity": 1.0, "buy_usd": True},
    "T5": {"type": "FXFWD", "notional_usd": 5e6,
           "strike": round(fair_forward(SPOT_USDINR, 2.0, R_INR, R_USD), 2),
           "maturity": 2.0, "buy_usd": False},
}

# --------------------------------------------------------------- counterparty
CREDIT_SPREAD: float = 0.0250      # 250 bp a year, BBB
RECOVERY: float = 0.40
LGD: float = 1.0 - RECOVERY        # loss given default = 60%
WWR_BETAS: list[float] = [-1.0, -0.5, 0.0, 0.5, 1.0]   # wrong-way-risk strengths (0 = independent)

COUNTERPARTY: dict[str, Any] = {
    "rating": "BBB",
    "credit_spread": CREDIT_SPREAD,
    "recovery": RECOVERY,
    "lgd": LGD,
}

# ------------------------------------------------------------------------ CSA
CSA: dict[str, Any] = {
    "threshold": 5 * CRORE,
    "mta": 1 * CRORE,         # minimum transfer amount
    "mpor_days": 10,          # margin period of risk, business days
}
MPOR_YEARS: float = CSA["mpor_days"] / BUSINESS_DAYS_PER_YEAR   # 10 / 250 = 0.04 years


# ----------------------------------------------------------------- simulation
@dataclass(frozen=True)
class SimulationConfig:
    """Settings for the Monte Carlo simulation of INR rates and USD/INR.

    ALL model parameters below are PLACEHOLDERS, to be calibrated to market data later.
    """
    n_paths: int = 10_000        # number of scenarios
    horizon: float = 10.0        # years simulated (longest trade is 10y)
    dt: float = 1 / 12           # time step in years (monthly)
    seed: int = 42               # random seed so results are reproducible
    # Vasicek short-rate model: dr = a (b - r) dt + sigma dW   (placeholder OR loaded from data/)
    r0: float = _calibrated.get("r0", PLACEHOLDER["r0"])
    a: float = _calibrated.get("a", PLACEHOLDER["a"])
    b: float = _calibrated.get("b", PLACEHOLDER["b"])
    sigma: float = _calibrated.get("sigma", PLACEHOLDER["sigma"])
    # FX: GBM for USD/INR
    spot: float = _calibrated.get("spot", PLACEHOLDER["spot"])
    sigma_fx: float = _calibrated.get("sigma_fx", PLACEHOLDER["sigma_fx"])
    r_usd: float = _calibrated.get("r_usd", PLACEHOLDER["r_usd"])
    rho: float = _calibrated.get("rho", PLACEHOLDER["rho"])
    # Which short-rate model drives simulate_all / revalue. Kept as "vasicek" on the config class
    # so existing tests that build SimulationConfig() directly keep their Vasicek behaviour; the
    # engine and app default to the module-level RATE_MODEL ("hull_white") by passing it explicitly.
    rate_model: str = "vasicek"

    @property
    def n_steps(self) -> int:
        """Number of time steps in the horizon (120 for 10 years monthly)."""
        return int(round(self.horizon / self.dt))
