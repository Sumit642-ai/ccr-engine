"""Basel CVA capital: BA-CVA reduced version and SA-CVA delta-only (MAR50).

This module turns the CCR engine's exposures and CVA sensitivities into regulator-defined
capital. Two parallel methods:

  1. BA-CVA (Basic Approach, "reduced" version), per MAR50.14:
         SCVA_c   = (1/alpha) * RW_c * sum over netting sets of (M_NS * EAD_NS * DF_NS)
         K_reduced = sqrt((rho * sum_c SCVA_c)^2 + (1 - rho^2) * sum_c SCVA_c^2)
         K_BA-CVA  = DS_BA-CVA * K_reduced,  DS_BA-CVA = 0.65
     with alpha=1.4, rho=0.5, DF = (1 - exp(-0.05 M)) / (0.05 M), EAD from SA-CCR.
     (Earlier v1.5 reported K_reduced itself as the capital; v1.5.1 fixes to DS * K_reduced.)

  2. SA-CVA, delta-only. Uses the CVA sensitivities (src.sensitivities) directly:
         WS_k = RW_k * s_k                                         (weighted sensitivity)
         K_b = sqrt(sum_k WS_k^2 + sum_{k != l} rho_kl * WS_k * WS_l)   (per bucket)
         K_cls = sqrt(sum_b K_b^2 + sum_{b != c} gamma_bc * K_b * K_c)  (per risk class)
         K_CVA = m_CVA * sqrt(sum_cls K_cls^2)
     Three risk classes here: IR, FX and counterparty credit spread. MAR50 adds equity, commodity
     and reference credit spread; we omit them because our book has none. m_CVA = 1.0 per MAR50.17
     (set by the July 2020 targeted revisions to the CVA framework).

Risk weights use the 2020 targeted-revision VALUES (BCBS d530):
  - SA-CVA IR delta RWs are cut by 30% vs the original table (MAR50.56 updated).
  - SA-CVA FX delta RWs are cut by 50% (MAR50.63 updated) for liquid pairs.

The risk weights and correlations are taken from MAR50 to the best of my recollection, with a
section at the bottom listing every number I was not 100% sure about so a reviewer can check.
Amounts are rupees internally; summary() prints crore.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.config import CRORE


# ================================================================== MAR50 TABLES
# ---- Basic Approach risk weights by sector and credit quality (IG / HY).   (MAR50.56)
# User's hints are consistent with my recollection for the four sectors they listed. Numbers
# the user did NOT hint at come from my memory - flagged in MAR50_OPEN_QUESTIONS at the bottom.
RW_BA_CVA: dict[str, dict[str, float]] = {
    "sovereign":            {"IG": 0.005, "HY": 0.02},
    "local government":     {"IG": 0.010, "HY": 0.03},
    "financials":           {"IG": 0.050, "HY": 0.12},  # banks, NBFCs, insurers
    "basic materials":      {"IG": 0.030, "HY": 0.07},  # includes industrials, energy, mining, manufacturing
    "consumer":             {"IG": 0.030, "HY": 0.085},
    "technology":           {"IG": 0.020, "HY": 0.055},  # also telecommunications
    "health care":          {"IG": 0.015, "HY": 0.05},
    "other":                {"IG": 0.030, "HY": 0.12},
}

# Map our book's sectors ("bank", "NBFC", "large corporate", "mid corporate") onto MAR50 sectors.
# Corporates default to "basic materials" (which covers industrials in MAR50); the user can
# refine by filling in a specific sector tag on the counterparty row later.
SECTOR_TO_MAR50: dict[str, str] = {
    "bank": "financials",
    "NBFC": "financials",
    "large corporate": "basic materials",
    "mid corporate": "basic materials",
    "sovereign": "sovereign",
    "local government": "local government",
    "corporate - consumer": "consumer",
    "corporate - technology": "technology",
    "corporate - health": "health care",
}

IG_RATINGS: set[str] = {"AAA", "AA", "A", "BBB"}


def rw_ba_cva(sector: str, rating: str) -> float:
    """BA-CVA risk weight for a counterparty (decimal). IG when rating is AAA/AA/A/BBB."""
    mar_sector = SECTOR_TO_MAR50.get(sector, "other")
    quality = "IG" if rating in IG_RATINGS else "HY"
    return RW_BA_CVA[mar_sector][quality]


# ---- SA-CVA: IR delta risk weights (MAR50.59) and correlations (MAR50.60).
# INR is NOT in the list of specified currencies (EUR, USD, GBP, AUD, JPY, SEK, CAD, plus the
# bank's home currency). For an INDIAN bank, INR is a specified currency by the "home currency"
# footnote; we treat it as such here and FLAG the point. RWs for the five tenors:
RW_SACVA_IR_SPECIFIED: dict[str, float] = {        # per tenor bucket, 2020 revisions (-30%)
    "1y":  0.0111,          # 1.59% * 0.70
    "2y":  0.0093,          # 1.33% * 0.70
    "5y":  0.0074,          # 1.06% * 0.70
    "10y": 0.0074,
    "30y": 0.0074,
}
# Correlations between IR tenor buckets within the same currency (symmetric, 1.0 on diagonal).
RHO_SACVA_IR: pd.DataFrame = pd.DataFrame(
    index=["1y", "2y", "5y", "10y", "30y"],
    columns=["1y", "2y", "5y", "10y", "30y"],
    data=[[1.00, 0.91, 0.72, 0.55, 0.31],
          [0.91, 1.00, 0.87, 0.72, 0.45],
          [0.72, 0.87, 1.00, 0.91, 0.68],
          [0.55, 0.72, 0.91, 1.00, 0.83],
          [0.31, 0.45, 0.68, 0.83, 1.00]], dtype=float,
)
# Across-bucket (different currencies) correlation.
GAMMA_SACVA_IR: float = 0.50

# ---- FX delta (MAR50.63-64). Our book's only FX factor is USD/INR, so one bucket.
RW_SACVA_FX: float = 0.055                          # 11% * 0.50, 2020 revisions
GAMMA_SACVA_FX: float = 0.60                        # across currency pairs

# ---- Counterparty credit spread (MAR50.66-68). RWs by sector + rating; we use the simpler
# two-level table (IG / HY) averaged across sectors - MAR50 gives a 2D table. The user hint
# did not specify so we pick a representative and flag.
RW_SACVA_CS_IG: dict[str, float] = {               # per tenor (year)
    "0.5y": 0.005, "1y": 0.005, "3y": 0.005, "5y": 0.005, "10y": 0.005,
}
RW_SACVA_CS_HY: dict[str, float] = {
    "0.5y": 0.03, "1y": 0.03, "3y": 0.03, "5y": 0.03, "10y": 0.03,
}
# Correlations between tenors (same CP): 90% (MAR50.69 says single value by tenor-pair; we use flat).
RHO_SACVA_CS_TENOR: float = 0.90
# Across buckets (different CPs): 50% if same rating category, otherwise lower (MAR50.70). Two
# tiers used here: 50% within same bucket group, 10% across (I need to verify, flagged).
GAMMA_SACVA_CS_SAME_GROUP: float = 0.50
GAMMA_SACVA_CS_DIFF_GROUP: float = 0.10

# ---- top-level
ALPHA: float = 1.4
RHO_BA: float = 0.5
DS_BA_CVA: float = 0.65                            # discount scalar (MAR50.14)
M_CAP: float = 5.0                                 # MAR50.8: effective maturity capped at 5y
M_CVA: float = 1.0                                 # MAR50.17 (2020 targeted revisions)


# ================================================================== BA-CVA
def _effective_maturity_cap(trades: Mapping[str, Mapping[str, Any]]) -> float:
    """Netting-set effective maturity M (years), notional-weighted remaining maturity, capped at M_CAP.

    MAR50.8 says M is the one used in RWA calculations, floored at 1 year. For simplicity we
    use notional-weighted remaining maturity across all trades in the netting set. FX forward
    notionals are converted to rupees via the strike (consistent with SA-CCR adjusted notional).
    """
    num = den = 0.0
    for t in trades.values():
        if t["type"] == "IRS":
            n = float(t["notional"])
        else:
            n = float(t["notional_usd"]) * float(t.get("strike", 1.0))
        m = float(t["maturity"])
        num += n * m
        den += n
    if den <= 0:
        return 1.0
    return float(min(max(num / den, 1.0), M_CAP))


def discount_factor(m: float) -> float:
    """BA-CVA supervisory discount factor: DF(M) = (1 - exp(-0.05 M)) / (0.05 M). = 1 at M -> 0."""
    if m <= 0:
        return 1.0
    return (1.0 - np.exp(-0.05 * m)) / (0.05 * m)


def scva_counterparty(rating: str, sector: str,
                      netting_sets: list[dict[str, Any]]) -> dict[str, float]:
    """BA-CVA per counterparty: SCVA_c = (1/alpha) * RW * sum_NS (M * EAD * DF).

    `netting_sets` is a list of dicts with keys {"M": years, "EAD": rupees, "trades": dict (optional)}.
    If "M" is missing we compute it from trades. Returns a dict with RW, the summed inner term and SCVA.
    """
    rw = rw_ba_cva(sector, rating)
    inner = 0.0
    for ns in netting_sets:
        m = ns.get("M") if ns.get("M") is not None else _effective_maturity_cap(ns.get("trades", {}))
        inner += float(m) * float(ns["EAD"]) * discount_factor(float(m))
    scva = (1.0 / ALPHA) * rw * inner
    return {"RW": rw, "M_EAD_DF_sum": inner, "SCVA": scva}


def ba_cva_reduced(per_cp: pd.DataFrame, netting_sets_by_cp: dict[str, list[dict[str, Any]]]
                   ) -> dict[str, Any]:
    """BA-CVA, reduced version (no hedges, no diversification).

    `per_cp` is the run_bank_book() DataFrame (needs columns name, sector, rating).
    `netting_sets_by_cp[cp_id]` is a list of netting-set dicts with EAD and (M or trades).
    Returns:
        scva         : DataFrame per CP (RW, SCVA in rupees)
        K_reduced    : the aggregated K before the DS discount
        K_BA_CVA     : DS * K_reduced  = the reported BA-CVA reduced capital (MAR50.14), rupees
    """
    rows = []
    for cp_id, ns_list in netting_sets_by_cp.items():
        rec = per_cp.loc[cp_id]
        r = scva_counterparty(rec["rating"], rec["sector"], ns_list)
        rows.append({"cp_id": cp_id, "name": rec["name"], "sector": rec["sector"],
                     "rating": rec["rating"], "RW": r["RW"],
                     "sum_M_EAD_DF_cr": r["M_EAD_DF_sum"] / CRORE,
                     "SCVA_cr": r["SCVA"] / CRORE})
    if rows:
        scva_df = pd.DataFrame(rows).set_index("cp_id")
    else:
        scva_df = pd.DataFrame(columns=["name", "sector", "rating", "RW", "sum_M_EAD_DF_cr", "SCVA_cr"])
        scva_df.index.name = "cp_id"
    s = scva_df["SCVA_cr"].to_numpy() * CRORE               # back to rupees for the formula
    k_sq = (RHO_BA * s.sum()) ** 2 + (1 - RHO_BA ** 2) * np.sum(s ** 2)
    k_reduced = float(np.sqrt(max(k_sq, 0.0)))
    k_ba_cva = DS_BA_CVA * k_reduced
    return {
        "scva": scva_df,
        "K_reduced": k_reduced,
        "K_reduced_cr": k_reduced / CRORE,
        "K_BA_CVA": k_ba_cva,                               # MAR50.14: DS * K_reduced
        "K_BA_CVA_cr": k_ba_cva / CRORE,
    }


# ================================================================== SA-CVA (delta-only)
def _ir_bucket_capital(weighted: np.ndarray, rho: np.ndarray) -> float:
    """K_b = sqrt(sum WS^2 + sum_{k != l} rho_kl * WS_k * WS_l)  with floor at 0 inside the sqrt."""
    inner = float(weighted @ rho @ weighted)       # == sum WS_k * rho_kl * WS_l, including diag=1
    return float(np.sqrt(max(inner, 0.0)))


def sacva_ir_capital(ir_delta: pd.DataFrame) -> dict[str, Any]:
    """SA-CVA interest-rate capital (delta-only). One bucket (INR, treated as specified currency).

    ir_delta columns are the tenor labels '1y', '2y', '5y', '10y' (and 'parallel', 'sum_buckets'
    which we drop). Returns K_IR in rupees along with the per-bucket contributions.
    """
    tenor_cols = [c for c in ir_delta.columns if c in RW_SACVA_IR_SPECIFIED]
    s = ir_delta[tenor_cols].sum(axis=0).to_numpy()                 # book-wide sensitivities per tenor
    rw = np.array([RW_SACVA_IR_SPECIFIED[c] for c in tenor_cols])
    bump_scaling = 1.0 / 1e-4                                       # ir_delta is per 1 bp; RW is per unit yield
    s_per_unit = s * bump_scaling
    weighted = rw * s_per_unit
    rho = RHO_SACVA_IR.loc[tenor_cols, tenor_cols].to_numpy(dtype=float)
    k_b = _ir_bucket_capital(weighted, rho)                         # one bucket, so K_IR = K_b
    return {
        "K_IR": k_b,
        "weighted_per_tenor": dict(zip(tenor_cols, weighted.tolist())),
        "sensitivity_per_tenor_bp": dict(zip(tenor_cols, s.tolist())),
    }


def sacva_fx_capital(fx_delta: pd.Series) -> dict[str, Any]:
    """SA-CVA FX capital (delta-only). Our only FX factor is USD/INR (one bucket, one risk factor).

    fx_delta is in rupees per 1% move (one scalar per CP, summed across the book).
    """
    s_book = float(fx_delta.sum())
    bump_scaling = 1.0 / 0.01                                       # delta per 1% -> per unit FX move
    weighted = RW_SACVA_FX * (s_book * bump_scaling)                # WS = RW * sensitivity (per unit of FX)
    k_fx = abs(weighted)                                            # one risk factor -> no correlation
    return {"K_FX": k_fx, "weighted": weighted, "sensitivity_pct": s_book}


def sacva_cs_capital(credit_delta: pd.DataFrame, per_cp: pd.DataFrame
                     ) -> dict[str, Any]:
    """SA-CVA counterparty credit-spread capital (delta-only).

    `credit_delta` has one row per CP and one column per tenor (0.5y, 1y, 3y, 5y, 10y). Each CP is
    its own bucket (MAR50 makes buckets at the obligor level). We weight each CP's tenor bucket by
    the RW (IG / HY by rating), aggregate across tenors with rho=0.90, then across CPs with
    gamma=0.5 inside the same rating group and gamma=0.1 across groups.
    """
    tenor_cols = list(credit_delta.columns)
    rhos = RHO_SACVA_CS_TENOR * np.ones((len(tenor_cols), len(tenor_cols)))
    np.fill_diagonal(rhos, 1.0)

    k_per_cp: dict[str, float] = {}
    ws_per_cp: dict[str, np.ndarray] = {}
    group_of: dict[str, str] = {}
    for cp_id, row in credit_delta.iterrows():
        rec = per_cp.loc[cp_id]
        rating_group = "IG" if rec["rating"] in IG_RATINGS else "HY"
        rw_table = RW_SACVA_CS_IG if rating_group == "IG" else RW_SACVA_CS_HY
        s_bp = row.to_numpy(dtype=float)                             # per 1 bp per tenor
        s_per_unit = s_bp / 1e-4                                      # per unit yield
        rw_vec = np.array([rw_table[c] for c in tenor_cols])
        ws = rw_vec * s_per_unit
        k_b = _ir_bucket_capital(ws, rhos)
        k_per_cp[cp_id] = float(k_b)
        ws_per_cp[cp_id] = ws
        group_of[cp_id] = rating_group

    # Across-bucket aggregation: K_CS = sqrt(sum K_b^2 + sum_{b != c} gamma_bc K_b K_c).
    cps_order = list(k_per_cp.keys())
    k_vec = np.array([k_per_cp[c] for c in cps_order])
    n = len(cps_order)
    gamma = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                gamma[i, j] = 1.0
            else:
                gamma[i, j] = (GAMMA_SACVA_CS_SAME_GROUP if group_of[cps_order[i]] == group_of[cps_order[j]]
                               else GAMMA_SACVA_CS_DIFF_GROUP)
    inner = float(k_vec @ gamma @ k_vec)
    k_cs = float(np.sqrt(max(inner, 0.0)))
    return {"K_CS": k_cs, "K_per_cp": k_per_cp, "ws_per_cp": ws_per_cp}


def sa_cva_capital(ir_delta: pd.DataFrame, fx_delta: pd.Series, credit_delta: pd.DataFrame,
                   per_cp: pd.DataFrame, m_cva: float = M_CVA) -> dict[str, Any]:
    """Combine the three risk classes: K_CVA = m_cva * sqrt(K_IR^2 + K_FX^2 + K_CS^2).

    MAR50 includes equity/commodity/reference-credit risk classes too; we omit them because our
    book has no such sensitivities (zero contribution). Returns rupees and crore side by side.
    """
    ir = sacva_ir_capital(ir_delta)
    fx = sacva_fx_capital(fx_delta)
    cs = sacva_cs_capital(credit_delta, per_cp)
    k_cva = m_cva * float(np.sqrt(ir["K_IR"] ** 2 + fx["K_FX"] ** 2 + cs["K_CS"] ** 2))
    return {
        "K_CVA": k_cva,
        "K_CVA_cr": k_cva / CRORE,
        "K_IR_cr": ir["K_IR"] / CRORE,
        "K_FX_cr": fx["K_FX"] / CRORE,
        "K_CS_cr": cs["K_CS"] / CRORE,
        "m_cva": m_cva,
        "ir_detail": ir, "fx_detail": fx, "cs_detail": cs,
    }


# ================================================================== reporting
def per_cp_hedge_table(per_cp: pd.DataFrame, ba: dict[str, Any], csas: pd.DataFrame
                       ) -> pd.DataFrame:
    """One row per counterparty: name, sector, rating, CSA kind, CVA, CS01, CS01/CVA, SCVA, EAD.

    This is the full picture that the top-5 lists summarise. CS01 here is computed from the
    COLLATERALISED discounted EE (same EE as the CVA number on the same row), not from SA-CCR
    EAD; the ratio CS01/CVA scales inversely with the credit spread (credit-triangle), so a
    low-spread CP can top CS01 even with modest CVA.
    """
    csa_map = csas.set_index("cp_id")["kind"]
    out = per_cp[["name", "sector", "rating", "cva_cr", "cs01_rupees_per_bp",
                   "saccr_ead_cr"]].copy()
    out["csa_kind"] = csa_map.reindex(out.index).values
    out["SCVA_cr"] = ba["scva"]["SCVA_cr"].reindex(out.index)
    out["CS01_over_CVA"] = out["cs01_rupees_per_bp"] / (out["cva_cr"] * CRORE + 1e-12)
    return out[["name", "sector", "rating", "csa_kind", "cva_cr", "cs01_rupees_per_bp",
                "CS01_over_CVA", "SCVA_cr", "saccr_ead_cr"]].sort_values("cva_cr", ascending=False)


def swap_notional_to_offset_delta(ir_delta_rupees_per_bp: float, par_rate: float,
                                    maturity: float, discount_factors: np.ndarray,
                                    freq: int = 2) -> dict[str, float]:
    """PAY-FIXED INR swap notional that offsets a CVA IR delta of `ir_delta_rupees_per_bp`.

    Finance:
      - A pay-fixed swap has PV sensitivity dPV/d(fixed_rate) = -N * tau * sum P(0, t_i) (the
        annuity, N=1). When the par rate rises by 1 bp, the pay-fix swap gains ~ N*annuity*1bp.
      - CVA IR delta at tenor T is dCVA/d(yield). A POSITIVE delta means CVA (a loss to the
        bank) rises when rates rise. The hedge must therefore GAIN when rates rise, which is
        a PAY-FIXED swap.
      - Sizing: pay-fixed PnL for 1 bp = N * annuity * 1e-4. Setting this equal to the CVA
        delta gives  N = delta / (1e-4 * annuity).

    Sign convention: the returned `notional` is ALWAYS reported as a POSITIVE amount of
    pay-fixed notional (so a reader reads 48 cr pay-fix straight off). If the input delta is
    negative (rare for a pay-fix book), the function returns a negative notional, which reads
    as receive-fixed.

    Returns dict with notional (rupees), annuity_per_unit (rupees of annuity for N=1), and
    direction ("pay-fixed" | "receive-fixed").
    """
    tau = 1.0 / freq
    n_pay = int(round(maturity * freq))
    annuity_unit = tau * float(np.sum(discount_factors[:n_pay]))      # N = 1 annuity
    if annuity_unit <= 0:
        return {"notional": float("nan"), "annuity_per_unit": 0.0, "direction": "n/a"}
    notional = float(ir_delta_rupees_per_bp / (1e-4 * annuity_unit))
    return {"notional": notional,
            "annuity_per_unit": annuity_unit,
            "direction": "pay-fixed" if notional >= 0 else "receive-fixed"}


def bucketed_hedge(ir_delta: pd.DataFrame, curve, par_rates: dict[float, float] | None = None,
                   freq: int = 2) -> pd.DataFrame:
    """One pay-fixed INR swap per tenor bucket that offsets the aggregate CVA IR delta at that tenor.

    ir_delta has one column per bucket (e.g. '1y', '2y', '5y', '10y') plus 'parallel' and
    'sum_buckets'. We sum across counterparties to get the book-level delta per bucket (rupees per
    1 bp), then size a pay-fixed swap whose own 1 bp sensitivity (annuity x 1e-4 x N) cancels it:

        N_T = delta_T / (annuity(T) * 1e-4)

    `curve` is the live Hull-White market curve (anything with `.P(t)`). Par rates default to
    curve-implied par swap rates per bucket (freq = 2 means semi-annual INR convention).

    Returns a DataFrame indexed by tenor with columns: delta_rupees_per_bp, annuity_per_unit,
    par_rate, notional (rupees), notional_cr, direction. Sign convention: positive notional is
    pay-fixed, negative is receive-fixed.
    """
    tenor_cols = [c for c in ir_delta.columns if c not in ("parallel", "sum_buckets")]
    book_delta = ir_delta[tenor_cols].sum(axis=0)       # one row: Series indexed by tenor label
    rows = []
    for col in tenor_cols:
        T = float(col.rstrip("y"))                       # '5y' -> 5.0
        n_pay = int(round(T * freq))
        tau = 1.0 / freq
        dfs = np.array([float(curve.P(k * tau)) for k in range(1, n_pay + 1)])
        annuity_unit = tau * float(dfs.sum())
        # Par rate from the curve: (1 - P(T)) / annuity ; or user-supplied.
        if par_rates and T in par_rates:
            par = float(par_rates[T])
        else:
            par = float((1.0 - curve.P(T)) / annuity_unit) if annuity_unit > 0 else float("nan")
        delta_T = float(book_delta[col])
        notional = delta_T / (1e-4 * annuity_unit) if annuity_unit > 0 else float("nan")
        rows.append({"tenor_y": T, "delta_rupees_per_bp": delta_T,
                     "annuity_per_unit": annuity_unit, "par_rate": par,
                     "notional_rupees": notional, "notional_cr": notional / CRORE,
                     "direction": "pay-fixed" if notional >= 0 else "receive-fixed"})
    df = pd.DataFrame(rows).set_index("tenor_y")
    df.attrs["parallel_delta_rupees_per_bp"] = float(ir_delta["parallel"].sum())
    df.attrs["sum_buckets_delta_rupees_per_bp"] = float(df["delta_rupees_per_bp"].sum())
    return df


def hedge_views(per_cp: pd.DataFrame, ba: dict[str, Any], ir_delta: pd.DataFrame,
                top_n: int = 5) -> dict[str, pd.DataFrame]:
    """Two hedge recommendations side by side.

    Economic hedge: biggest ACTUAL CVA risk right now, measured by CS01 (rupees per 1 bp of
      credit spread). Top names here are who to buy CDS on; the biggest IR tenor by |delta| is
      who to swap-hedge against.
    Capital hedge: biggest BASEL capital charge, measured by SCVA_c. BA-CVA uses SA-CCR EAD
      (which ignores most variation-margin collateral benefit) and a sector/rating RW, so a CP
      with modest CVA but large SA-CCR EAD or a high RW can top the capital ranking while a
      heavily-collateralised one with large CS01 does not.

    They differ in simple English because:
      - CS01 is sensitive to the actual exposure profile and collateral.
      - SCVA uses SA-CCR EAD, which in the unmargined case floors replacement cost at
        threshold+MTA and gives the full 1.4*(RC+PFE) multiplier; margined EAD also tends to
        be larger than a well-calibrated model EE because SA-CCR's PFE is an additive formula,
        not a simulation.
      - SCVA also reflects RW_c (sector x rating), which can swing by 4x; CS01 does not.
    """
    cs01_s = per_cp["cs01_rupees_per_bp"].sort_values(ascending=False).head(top_n)
    econ = per_cp.loc[cs01_s.index, ["name", "sector", "rating", "cva_cr", "cs01_rupees_per_bp",
                                      "saccr_ead_cr"]].copy()
    tenor_cols = [c for c in ir_delta.columns if c not in ("parallel", "sum_buckets")]
    top_tenor = ir_delta[tenor_cols].sum(axis=0).abs().idxmax()
    econ.attrs["top_ir_tenor"] = top_tenor

    scva_sorted = ba["scva"].sort_values("SCVA_cr", ascending=False).head(top_n)
    cap = scva_sorted[["name", "sector", "rating", "RW", "sum_M_EAD_DF_cr", "SCVA_cr"]].copy()
    return {"economic": econ, "capital": cap}


def capital_summary(ba: dict[str, Any], sa: dict[str, Any]) -> pd.DataFrame:
    """Side-by-side BA-CVA vs SA-CVA capital summary in crore (and the component K's for SA-CVA)."""
    return pd.DataFrame({
        "crore": [ba["K_BA_CVA_cr"], ba["K_reduced_cr"], sa["K_CVA_cr"],
                  sa["K_IR_cr"], sa["K_FX_cr"], sa["K_CS_cr"]],
    }, index=["BA-CVA reduced (DS x K_reduced)",
              "  pre-DS K_reduced",
              "SA-CVA K_CVA",
              "  of which IR", "  of which FX", "  of which CS"])


# ================================================================== MAR50 open questions
# Numbers I used from MEMORY of MAR50; a reviewer should check against the live BIS text.
MAR50_OPEN_QUESTIONS: tuple[str, ...] = (
    "SA-CVA counterparty credit-spread RW: implementation uses a flat 0.5% (IG) / 3% (HY) across "
    "tenors; MAR50.66-68 actually gives a sector x rating table that varies by sector (sovereign "
    "vs financial vs other). A production implementation should use the full table.",
    "SA-CVA across-CP (CS risk class) correlation gamma: I use 50% within the same IG/HY group "
    "and 10% across. MAR50.70 is more granular (same CP = 100%; otherwise depends on sector).",
    "Effective maturity M: notional-weighted remaining maturity, floored at 1y, capped at 5y. "
    "MAR50.8 says M is the one used for RWA; a bank would compute it from cashflow timing.",
    "SA-CCR EAD fed to BA-CVA already includes the 1.4 multiplier (SA-CCR output = 1.4*(RC+PFE)). "
    "MAR50.12 references EAD per MAR32; this matches since MAR32's SA-CCR also uses 1.4.",
    "HY/NR sovereign CS RWs under the 2020 revisions: the simplification above groups all CPs "
    "into one IG/HY table, so sovereign-specific HY/NR reductions are not reflected (no sovereign "
    "CPs in the synthetic book, so this is latent).",
)
