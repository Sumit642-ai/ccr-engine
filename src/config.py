"""All inputs for the CCR engine in one place: trades, market data, counterparty, CSA.

Amounts are in rupees internally (1 crore = 10,000,000 rupees). Print in crore.
Trades are from the BANK's point of view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

CRORE: float = 1e7  # rupees per crore

# ---------------------------------------------------------------- market data
R_INR: float = 0.07        # flat INR rate, continuously compounded
R_USD: float = 0.045       # flat USD rate, continuously compounded
SPOT_USDINR: float = 85.0  # PLACEHOLDER - replace with the real USD/INR spot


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
BUSINESS_DAYS_PER_YEAR: int = 252
MPOR_YEARS: float = CSA["mpor_days"] / BUSINESS_DAYS_PER_YEAR   # 10 / 252 = 0.0397 years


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
    # Vasicek short-rate model: dr = a (b - r) dt + sigma dW      (PLACEHOLDERS)
    r0: float = 0.07             # starting INR short rate
    a: float = 0.15              # speed of mean reversion
    b: float = 0.07              # long-run level the rate is pulled towards
    sigma: float = 0.01          # rate volatility (absolute, 1% a year)
    # FX: GBM for USD/INR                                         (PLACEHOLDERS)
    spot: float = SPOT_USDINR    # reuses the placeholder spot above
    sigma_fx: float = 0.05       # FX volatility (5% a year)
    r_usd: float = R_USD         # flat USD rate, reuses the market input above
    rho: float = 0.2             # correlation between rate shocks and FX shocks

    @property
    def n_steps(self) -> int:
        """Number of time steps in the horizon (120 for 10 years monthly)."""
        return int(round(self.horizon / self.dt))
