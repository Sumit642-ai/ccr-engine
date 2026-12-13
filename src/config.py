"""All inputs for the CCR engine in one place: trades, market data, counterparty, CSA.

Amounts are in rupees internally (1 crore = 10,000,000 rupees). Print in crore.
Trades are from the BANK's point of view.
"""
from __future__ import annotations

import math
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
COUNTERPARTY: dict[str, Any] = {
    "rating": "BBB",
    "credit_spread": 0.0250,  # 250 bp
    "recovery": 0.40,
    "lgd": 0.60,              # loss given default = 1 - recovery
}

# ------------------------------------------------------------------------ CSA
CSA: dict[str, Any] = {
    "threshold": 5 * CRORE,
    "mta": 1 * CRORE,         # minimum transfer amount
    "mpor_days": 10,          # margin period of risk, business days
}
