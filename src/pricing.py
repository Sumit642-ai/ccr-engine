"""Pricing of interest rate swaps and FX forwards on a flat-curve market (bank's point of view)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import config


def discount_factor(t: float | np.ndarray, r: float) -> float | np.ndarray:
    """Value today of 1 rupee paid at time t years, at a continuously compounded rate r: exp(-r*t)."""
    return np.exp(-r * np.asarray(t, dtype=float)) if not np.isscalar(t) else math.exp(-r * t)


def price_swap(notional: float, fixed_rate: float, maturity: float, pay_fixed: bool,
               freq: int = 2, r: float = config.R_INR) -> dict[str, float]:
    """Value a plain-vanilla interest rate swap for the bank.

    The fixed leg pays fixed_rate*notional/freq at each coupon date. The floating leg,
    valued just after a reset, is worth notional * (1 - DF(maturity)). The par rate is the
    fixed rate that makes both legs equal (swap worth zero). If the bank pays fixed, it gains
    when floating is worth more than fixed: value = float PV - fixed PV (flipped if receiving).

    Returns dict with value, par_rate, fixed_leg_pv, float_leg_pv (all in rupees except par_rate).
    """
    n = int(round(maturity * freq))
    pay_times = np.arange(1, n + 1) / freq
    dfs = discount_factor(pay_times, r)
    annuity = float(np.sum(dfs)) / freq               # PV of receiving 1 per year on the schedule
    fixed_pv = notional * fixed_rate * annuity
    float_pv = notional * (1.0 - float(dfs[-1]))
    par_rate = (1.0 - float(dfs[-1])) / annuity
    value = float_pv - fixed_pv if pay_fixed else fixed_pv - float_pv
    return {"value": value, "par_rate": par_rate, "fixed_leg_pv": fixed_pv, "float_leg_pv": float_pv}


def price_fx_forward(notional_usd: float, strike: float, spot: float, maturity: float,
                     r_dom: float, r_for: float, buy_usd: bool) -> float:
    """Value (in rupees) of a USD/INR forward for the bank.

    Buying USD forward means receiving N dollars (worth N*S today, discounted at the USD rate)
    and paying N*K rupees (discounted at the INR rate):
        value = N * (S*exp(-r_for*T) - K*exp(-r_dom*T)).
    Selling USD is the mirror image, so the sign is flipped.
    """
    value = notional_usd * (spot * math.exp(-r_for * maturity) - strike * math.exp(-r_dom * maturity))
    return value if buy_usd else -value


def price_portfolio() -> pd.DataFrame:
    """Price every trade in config.TRADES today; return trade id, type and value in crore, plus a netted total row.

    Netting: with a netting agreement, trade values are added together, so gains and losses offset.
    """
    rows = []
    for tid, t in config.TRADES.items():
        if t["type"] == "IRS":
            v = price_swap(t["notional"], t["fixed_rate"], t["maturity"], t["pay_fixed"], t["freq"])["value"]
        else:
            v = price_fx_forward(t["notional_usd"], t["strike"], config.SPOT_USDINR, t["maturity"],
                                 config.R_INR, config.R_USD, t["buy_usd"])
        rows.append({"trade_id": tid, "type": t["type"], "value_cr": v / config.CRORE})
    df = pd.DataFrame(rows)
    total = pd.DataFrame([{"trade_id": "TOTAL (netted)", "type": "", "value_cr": df["value_cr"].sum()}])
    return pd.concat([df, total], ignore_index=True)


if __name__ == "__main__":
    print(price_portfolio().to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
