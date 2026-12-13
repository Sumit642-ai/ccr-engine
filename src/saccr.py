"""Basel SA-CCR (CRE52) exposure at default for the single netting set with ABC.

SA-CCR is the regulator's formula-based alternative to the Monte Carlo model:
    EAD = 1.4 * (RC + PFE),   PFE = multiplier * AddOn
RC (replacement cost) is what we would lose today if ABC defaulted; the add-on is a supervisory
estimate of how much the exposure could grow, built from notionals, maturities and fixed risk weights.
Amounts are rupees internally; reports print crore. One hedging set per asset class is assumed:
all swaps are INR, all FX forwards are USD/INR.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE

ALPHA = 1.4              # EAD multiplier on (RC + PFE)
FLOOR = 0.05             # floor of the multiplier
SF_IR = 0.005            # supervisory factor, interest rates (0.5%)
SF_FX = 0.04             # supervisory factor, FX (4%)
BD_PER_YEAR = config.BUSINESS_DAYS_PER_YEAR   # 250 business days a year, same as the MPOR in the simulation
MIN_BD = 10              # floor of 10 business days on maturities and the MPOR
TRADE_COLUMNS = ["trade_id", "asset_class", "bucket", "delta", "notional", "maturity", "sd", "adj_notional",
                 "mf_unmargined", "mf_margined", "d_unmargined", "d_margined"]


def supervisory_duration(S: float | np.ndarray, E: float | np.ndarray) -> float | np.ndarray:
    """Supervisory duration of an interest rate trade: (exp(-0.05 S) - exp(-0.05 E)) / 0.05.

    A swap's sensitivity to rates grows with its life, so a 10-year swap counts for more than a
    1-year swap of the same notional. S is when the rate period starts (0 for a swap already
    running) and E when it ends. The 5% is a supervisory discount rate. S and E are floored at
    10 business days (10/250 years), so even a swap about to expire has a small positive duration.
    """
    floor = MIN_BD / BD_PER_YEAR
    s_floored, e_floored = np.maximum(np.asarray(S, dtype=float), floor), np.maximum(np.asarray(E, dtype=float), floor)
    return (np.exp(-0.05 * s_floored) - np.exp(-0.05 * e_floored)) / 0.05


def supervisory_delta(trade: dict[str, Any]) -> int:
    """+1 if the bank gains when the trade's risk factor rises, -1 if it loses.

    Pay-fixed swap: +1 (we gain when rates rise); receive-fixed: -1.
    Buy USD forward: +1 (we gain when USD/INR rises); sell USD: -1.
    """
    if trade["type"] == "IRS":
        return 1 if trade["pay_fixed"] else -1
    return 1 if trade["buy_usd"] else -1


def maturity_factor(M: float, margined: bool, mpor_bd: float = 10) -> float:
    """Scales the add-on for the time over which exposure can build up.

    Unmargined: sqrt(min(M, 1 year)), with M floored at 10 business days: trades of a year or more count fully.
    Margined: 1.5 * sqrt(MPOR / 250): collateral limits the build-up to the margin period of risk
    (MPOR in business days, floored at 10), regardless of the trade's maturity.
    """
    if margined:
        return 1.5 * math.sqrt(max(mpor_bd, MIN_BD) / BD_PER_YEAR)
    return math.sqrt(min(max(M, MIN_BD / BD_PER_YEAR), 1.0))


def ir_bucket(M: float) -> int:
    """Interest-rate maturity bucket by remaining maturity: 1 for under 1y, 2 for 1y to 5y inclusive, 3 for over 5y."""
    return 1 if M < 1.0 else (2 if M <= 5.0 else 3)


def ir_effective_notional(d1: float, d2: float, d3: float) -> float:
    """Combine the three bucket effective notionals with the supervisory correlations (1.4, 1.4, 0.6 terms).

    sqrt(D1^2 + D2^2 + D3^2 + 1.4 D1 D2 + 1.4 D2 D3 + 0.6 D1 D3). Positions in the same bucket offset fully;
    neighbouring buckets offset only partly (rates at different maturities do not move one-for-one).
    """
    return math.sqrt(d1 ** 2 + d2 ** 2 + d3 ** 2 + 1.4 * d1 * d2 + 1.4 * d2 * d3 + 0.6 * d1 * d3)


def replacement_cost(V: float, C: float, margined: bool, threshold: float = 0.0, mta: float = 0.0,
                     nica: float = 0.0) -> float:
    """Replacement cost: what we lose today if ABC defaults (V = net value, C = collateral held).

    Unmargined: max(V - C, 0). Margined: max(V - C, TH + MTA - NICA, 0). The second term is the
    most the counterparty can owe us without having to post collateral (threshold plus minimum
    transfer amount, less independent collateral NICA), so it is exposure the CSA leaves uncovered.
    """
    if margined:
        return max(V - C, threshold + mta - nica, 0.0)
    return max(V - C, 0.0)


def multiplier(v_minus_c: float, addon: float) -> float:
    """PFE multiplier: min(1, 0.05 + 0.95 * exp((V - C) / (2 * 0.95 * AddOn))).

    If the portfolio is in the money (V - C >= 0) there is no relief and the multiplier is 1. If it is
    out of the money, today's negative value is a cushion against future gains, so the multiplier
    falls (never below 5%). With a zero add-on the multiplier is 1 or the 5% floor.
    """
    if v_minus_c >= 0:
        return 1.0                                   # no relief when in the money (also avoids exp overflow)
    if addon <= 0:
        return FLOOR
    return min(1.0, FLOOR + (1 - FLOOR) * math.exp(v_minus_c / (2 * (1 - FLOOR) * addon)))


def saccr_trade_table(trades: dict[str, dict[str, Any]] | None = None, spot: float = config.SPOT_USDINR,
                      mpor_bd: float = 10) -> pd.DataFrame:
    """Per-trade SA-CCR ingredients in rupees: delta, adjusted notional, maturity factors, effective notional D.

    IR trades: adjusted notional = notional x supervisory duration. FX forwards: adjusted notional = the
    USD (foreign currency) leg converted to rupees at spot, no duration. Effective notional D =
    delta x adjusted notional x maturity factor, once for the unmargined and once for the margined set.
    """
    trades = config.TRADES if trades is None else trades
    rows = []
    for tid, t in trades.items():
        delta, m = supervisory_delta(t), t["maturity"]
        if t["type"] == "IRS":
            asset, bucket, notional = "IR", ir_bucket(m), t["notional"]
            sd = float(supervisory_duration(0.0, m))
            adj = notional * sd
        else:
            asset, bucket, sd = "FX", np.nan, np.nan
            notional = adj = t["notional_usd"] * spot
        mf_u, mf_m = maturity_factor(m, False, mpor_bd), maturity_factor(m, True, mpor_bd)
        rows.append([tid, asset, bucket, delta, notional, m, sd, adj, mf_u, mf_m, delta * adj * mf_u, delta * adj * mf_m])
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def saccr_netting_set(trades: dict[str, dict[str, Any]] | None, V: float, margined: bool, C: float = 0.0,
                      nica: float = 0.0, threshold: float = 0.0, mta: float = 0.0, mpor_bd: float = 10,
                      spot: float = config.SPOT_USDINR) -> dict[str, float]:
    """Every SA-CCR step for the netting set, on either the margined or the unmargined basis.

    Returns D1, D2, D3 (IR bucket effective notionals), EN, addon_ir, fx_sum, addon_fx, addon, rc,
    multiplier, pfe, ead. An empty netting set has no exposure, so all numbers are 0 (CRE52 assumes at
    least one trade; without this the margined RC floor TH + MTA would give a positive EAD for nothing).
    """
    table = saccr_trade_table(trades, spot, mpor_bd)
    out = dict.fromkeys(["D1", "D2", "D3", "EN", "addon_ir", "fx_sum", "addon_fx", "addon", "rc", "multiplier",
                         "pfe", "ead"], 0.0)
    if table.empty:
        return out
    col = "d_margined" if margined else "d_unmargined"
    ir = table[table["asset_class"] == "IR"]
    d1, d2, d3 = (float(ir.loc[ir["bucket"] == b, col].sum()) for b in (1, 2, 3))
    en = ir_effective_notional(d1, d2, d3)
    fx_sum = float(table.loc[table["asset_class"] == "FX", col].sum())      # one USD/INR set: full offset
    addon_ir, addon_fx = SF_IR * en, SF_FX * abs(fx_sum)
    addon = addon_ir + addon_fx
    rc = replacement_cost(V, C, margined, threshold, mta, nica)
    mult = multiplier(V - C, addon)
    out.update(D1=d1, D2=d2, D3=d3, EN=en, addon_ir=addon_ir, fx_sum=fx_sum, addon_fx=addon_fx, addon=addon,
               rc=rc, multiplier=mult, pfe=mult * addon, ead=ALPHA * (rc + mult * addon))
    return out


def saccr_ead(trades: dict[str, dict[str, Any]] | None, V: float, margined: bool, C: float = 0.0,
              nica: float = 0.0, threshold: float = 0.0, mta: float = 0.0, mpor_bd: float = 10,
              spot: float = config.SPOT_USDINR) -> float:
    """SA-CCR exposure at default. For a margined netting set it is capped at the unmargined EAD,
    because collateral terms should never make a set look riskier than having no collateral at all."""
    args = dict(V=V, C=C, nica=nica, threshold=threshold, mta=mta, mpor_bd=mpor_bd, spot=spot)
    unmargined = saccr_netting_set(trades, margined=False, **args)["ead"]
    if not margined:
        return unmargined
    return min(saccr_netting_set(trades, margined=True, **args)["ead"], unmargined)


def imm_style_ead(effective_epe: float) -> float:
    """Model-based EAD in the style of the internal model method: 1.4 x Effective EPE."""
    return ALPHA * effective_epe


def saccr_report(V: float | None = None, C: float = 0.0, nica: float = 0.0,
                 trades: dict[str, dict[str, Any]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full SA-CCR breakdown, unmargined and margined side by side (crore, except factors).

    Returns (trade_table, summary). trade_table has per-trade delta, maturity, supervisory duration,
    maturity factors and effective notionals. summary has bucket results, add-ons, RC, multiplier,
    PFE and EAD. V defaults to today's netted portfolio value on the Vasicek curve.
    """
    from src.config import SimulationConfig
    from src.revalue import price_portfolio_vasicek
    if V is None:
        V = float(price_portfolio_vasicek(SimulationConfig()).iloc[-1]["vasicek_cr"]) * CRORE
    th, mta, mpor = config.CSA["threshold"], config.CSA["mta"], config.CSA["mpor_days"]
    kw = dict(trades=trades, V=V, C=C, nica=nica, threshold=th, mta=mta, mpor_bd=mpor)
    res = {"Unmargined": saccr_netting_set(margined=False, **kw), "Margined": saccr_netting_set(margined=True, **kw)}
    final = {"Unmargined": res["Unmargined"]["ead"], "Margined": saccr_ead(margined=True, **kw)}

    def both(fn) -> dict[str, float]:
        return {name: fn(name) for name in res}

    lines = {
        "IR bucket 1 (<1y): D1": both(lambda n: res[n]["D1"] / CRORE),
        "IR bucket 2 (1-5y): D2": both(lambda n: res[n]["D2"] / CRORE),
        "IR bucket 3 (>5y): D3": both(lambda n: res[n]["D3"] / CRORE),
        "IR effective notional EN": both(lambda n: res[n]["EN"] / CRORE),
        "Add-on IR (0.5% x EN)": both(lambda n: res[n]["addon_ir"] / CRORE),
        "FX net effective notional (sum D)": both(lambda n: res[n]["fx_sum"] / CRORE),
        "Add-on FX (4% x |sum D|)": both(lambda n: res[n]["addon_fx"] / CRORE),
        "Aggregate add-on": both(lambda n: res[n]["addon"] / CRORE),
        "V (netted MTM)": both(lambda n: V / CRORE),
        "C (collateral held)": both(lambda n: C / CRORE),
        "RC": both(lambda n: res[n]["rc"] / CRORE),
        "Multiplier": both(lambda n: res[n]["multiplier"]),
        "PFE = multiplier x add-on": both(lambda n: res[n]["pfe"] / CRORE),
        "EAD before cap = 1.4 x (RC + PFE)": both(lambda n: res[n]["ead"] / CRORE),
        "EAD (margined capped at unmargined)": both(lambda n: final[n] / CRORE),
    }
    table = saccr_trade_table(trades, mpor_bd=mpor)
    money = ["notional", "adj_notional", "d_unmargined", "d_margined"]
    table[money] = table[money] / CRORE
    return table, pd.DataFrame(lines).T[["Unmargined", "Margined"]]
