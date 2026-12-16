"""Synthetic multi-counterparty book generator.

We invent 20 counterparties and ~300 trades (INR IRS + USD/INR forwards) and save them to CSVs
under data/book/. Everything is SYNTHETIC: names, sectors, ratings, credit spreads and trade
economics are illustrative so the pipeline has something realistic to chew on. ABC Steel is
counterparty CP01 and carries exactly the original 5 trades (T1..T5), which lets the multi-CP
engine be checked against the single-CP engine on identical inputs.

Rating -> credit spread (bp): ILLUSTRATIVE, from a mid-cycle Indian corporate curve. Real CDS
spreads would come from Markit / CCIL and live in a dated data/credit_spreads_YYYYMMDD.csv.

The generator is parameterised by a numpy Generator seed so the same seed reproduces the same
book down to each trade's notional and spread. Trade fixed rates are written as PAR + spread_bp
using the active rate model, and FX strikes as the no-arb forward times (1 + bump); this freezes
the book into concrete numbers but keeps ABC Steel's T1..T5 at the hand-chosen legacy rates.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE


# ---------------------------------------------------------------- rating / sector tables
# ILLUSTRATIVE: these spreads are typical mid-cycle Indian corporate CDS proxies in bp a year.
# A real deployment would load today's spreads from a dated CSV (one per CP per date).
RATING_SPREAD_BP: dict[str, int] = {
    "AAA": 40,
    "AA":  80,
    "A":  140,
    "BBB": 250,
    "BB":  500,
}

SECTORS: tuple[str, ...] = ("bank", "NBFC", "large corporate", "mid corporate")

# Rating weights by sector: banks tend to be investment-grade, mid-corps tilt lower.
SECTOR_RATING_WEIGHTS: dict[str, dict[str, float]] = {
    "bank":            {"AAA": 0.25, "AA": 0.35, "A": 0.25, "BBB": 0.15, "BB": 0.00},
    "NBFC":            {"AAA": 0.05, "AA": 0.25, "A": 0.40, "BBB": 0.25, "BB": 0.05},
    "large corporate": {"AAA": 0.10, "AA": 0.30, "A": 0.30, "BBB": 0.25, "BB": 0.05},
    "mid corporate":   {"AAA": 0.00, "AA": 0.05, "A": 0.20, "BBB": 0.45, "BB": 0.30},
}

# CSA style by sector. Banks negotiate daily VM with zero threshold; mid-corps usually have
# no CSA; the rest sit in between.
SECTOR_CSA_WEIGHTS: dict[str, dict[str, float]] = {
    "bank":            {"zero_threshold": 0.90, "threshold": 0.10, "none": 0.00},
    "NBFC":            {"zero_threshold": 0.30, "threshold": 0.55, "none": 0.15},
    "large corporate": {"zero_threshold": 0.10, "threshold": 0.55, "none": 0.35},
    "mid corporate":   {"zero_threshold": 0.00, "threshold": 0.25, "none": 0.75},
}

# A pool of OBVIOUSLY FICTIONAL names so the book has texture without any resemblance to
# real companies. ABC Steel is kept (hand-chosen anchor for the single-vs-multi-CP check).
CP_NAME_POOL: tuple[str, ...] = (
    # Names chosen so the SECTOR is derivable from the name (banks end in Bank, NBFCs end in
    # Finance/Credit, corporates have company-style names). The generator still picks sectors
    # by sector weights, so a renaming step (`_align_name_to_sector`) rewrites the ending.
    "ABC Steel", "Vexora Finance", "Wyntari Shipping", "Qorbit Metals", "Krellix Realty",
    "Jundor Power", "Plixor Agro", "Trenbar Holdings", "Yorellix Foods", "Umbron Marine",
    "Zephyra Trading", "Alphard Capital", "Crispol Bank", "Lyntra Paper",
    "Jorwell Logistics", "Indrax Pharma", "Brintax Textiles", "Qorvix Electronics",
    "Himbra Autos", "Rhomul Hotels", "Blixor Metals", "Drenval Chemicals",
    "Oryllix Energy", "Penthar Dairies", "Skorvan Minerals", "Ulthera Infra",
    "Zylphon Bank", "Marvex Logistics",
)


def _align_name_to_sector(name: str, sector: str) -> str:
    """Rewrite a name's suffix so it matches the sector it got assigned to.

    Keeps the pool compact: generator picks a stem + a sector; this function makes sure the
    name's last word matches (banks -> ... Bank, NBFCs -> ... Finance, else keep the pool's
    original suffix).
    """
    bank_suffixes = ("Bank", "Credit")
    nbfc_suffixes = ("Finance", "NBFC", "Credit")
    stem = name.rsplit(" ", 1)[0] if " " in name else name
    last = name.rsplit(" ", 1)[1] if " " in name else ""
    if sector == "bank" and last not in bank_suffixes:
        return f"{stem} Bank"
    if sector == "NBFC" and last not in nbfc_suffixes:
        return f"{stem} Finance"
    if sector in ("large corporate", "mid corporate") and last in ("Bank",):
        return f"{stem} Holdings"
    return name


# -------------------------------------------------------------------- data classes
@dataclass(frozen=True)
class Counterparty:
    """One client the bank faces across its derivatives trades."""
    id: str
    name: str
    sector: str
    rating: str
    credit_spread: float   # decimal, e.g. 0.0250 = 250 bp
    recovery: float = 0.40


@dataclass(frozen=True)
class CSADef:
    """Credit Support Annex for one netting set. kind is 'none', 'threshold' or 'zero_threshold'."""
    cp_id: str
    kind: str
    threshold: float       # rupees (0 for zero_threshold / none)
    mta: float             # rupees
    mpor_days: int         # business days


# -------------------------------------------------------------------- helpers
def _pick(rng: np.random.Generator, choices: dict[str, float]) -> str:
    """Pick a key with given weights (values need not sum to 1 exactly)."""
    keys = list(choices.keys())
    weights = np.array(list(choices.values()), dtype=float)
    weights = weights / weights.sum()
    return str(rng.choice(keys, p=weights))


def _rating_for_sector(rng: np.random.Generator, sector: str) -> str:
    return _pick(rng, SECTOR_RATING_WEIGHTS[sector])


def _csa_for_sector(rng: np.random.Generator, sector: str) -> str:
    return _pick(rng, SECTOR_CSA_WEIGHTS[sector])


# ---------------------------------------------------------------- generators
def _make_counterparties(rng: np.random.Generator, n: int) -> list[Counterparty]:
    """Return a list of n counterparties. CP01 is always ABC Steel (large corporate, BBB)."""
    names = list(CP_NAME_POOL)
    rng.shuffle(names)
    # Force CP01 = ABC Steel so the single-CP engine lines up.
    names = ["ABC Steel"] + [name for name in names if name != "ABC Steel"]
    out: list[Counterparty] = []
    for i, name in enumerate(names[:n]):
        cp_id = f"CP{i + 1:02d}"
        if cp_id == "CP01":
            sector, rating = "large corporate", "BBB"
        else:
            # Oversample bank / NBFC a bit so CSAs are varied.
            sector = _pick(rng, {"bank": 0.25, "NBFC": 0.20, "large corporate": 0.30, "mid corporate": 0.25})
            rating = _rating_for_sector(rng, sector)
        spread = RATING_SPREAD_BP[rating] / 10_000.0
        aligned = _align_name_to_sector(name, sector)
        out.append(Counterparty(id=cp_id, name=aligned, sector=sector, rating=rating, credit_spread=spread))
    return out


def _make_csas(rng: np.random.Generator, counterparties: list[Counterparty]) -> list[CSADef]:
    """One CSA per counterparty. ABC Steel keeps the original threshold CSA (5cr / 1cr / 10bd)."""
    out: list[CSADef] = []
    for cp in counterparties:
        if cp.id == "CP01":
            out.append(CSADef(cp_id=cp.id, kind="threshold",
                              threshold=config.CSA["threshold"], mta=config.CSA["mta"],
                              mpor_days=int(config.CSA["mpor_days"])))
            continue
        kind = _csa_for_sector(rng, cp.sector)
        if kind == "none":
            # Uncollateralised: a huge threshold and MTA so collateral_balance never moves.
            # This is just a convenient encoding (the engine's collateral case then matches netted).
            out.append(CSADef(cp_id=cp.id, kind=kind, threshold=1e15, mta=1e15, mpor_days=10))
        elif kind == "threshold":
            th_cr = float(rng.uniform(5.0, 10.0))
            out.append(CSADef(cp_id=cp.id, kind=kind, threshold=th_cr * CRORE,
                              mta=1.0 * CRORE, mpor_days=10))
        else:  # zero_threshold daily VM (banks mostly)
            out.append(CSADef(cp_id=cp.id, kind=kind, threshold=0.0, mta=0.1 * CRORE, mpor_days=5))
    return out


# -------------------------------------------- the original ABC Steel book (at_market)
def _abc_steel_trades(model, spot: float, r_usd: float) -> list[dict[str, Any]]:
    """The 5 trades (T1..T5) relabelled with CP01 as counterparty, written AT MARKET off
    today's rate model.

    Notionals, maturities, sides and payment frequency are frozen from config.TRADES; the FIXED
    RATE for each IRS is `par(model) + SPREAD_OVER_PAR[tid]`, and each FX forward's STRIKE is the
    no-arbitrage forward `S * exp(-r_usd T) / P_inr(0, T)` under the same model. This matches what
    src.revalue.build_trades('at_market', cfg) produces, so ABC Steel in the multi-CP engine is
    priced consistently with the single-CP at_market book (V today ~ -0.345 cr under HW+CCIL).
    """
    import math
    out = []
    for tid, t in config.TRADES.items():
        row: dict[str, Any] = {"trade_id": f"CP01_{tid}", "cp_id": "CP01", "type": t["type"]}
        if t["type"] == "IRS":
            spread = config.SPREAD_OVER_PAR.get(tid, 0.0)
            fixed_rate = float(model.par_rate(t["maturity"], freq=int(t["freq"]))) + spread
            row.update(notional_cr=t["notional"] / CRORE,
                       fixed_rate_pct=round(fixed_rate * 100, 4),
                       maturity=float(t["maturity"]), pay_fixed=bool(t["pay_fixed"]),
                       freq=int(t["freq"]))
        else:
            # Fair forward under the active rate model (matches build_trades('at_market')).
            p_inr = float(model.zcb(model.r0, 0.0, float(t["maturity"])))
            strike = round(spot * math.exp(-r_usd * float(t["maturity"])) / p_inr, 2)
            row.update(notional_usd_mn=t["notional_usd"] / 1e6, strike=strike,
                       maturity=float(t["maturity"]), buy_usd=bool(t["buy_usd"]))
        out.append(row)
    return out


def _random_trade_for(rng: np.random.Generator, cp_id: str, idx: int, model, spot: float,
                      r_usd: float, *, at_market: bool) -> dict[str, Any]:
    """Make one random trade. 70% IRS, 30% FXFWD. at_market = struck off today's model par."""
    kind = "IRS" if rng.random() < 0.7 else "FXFWD"
    trade_id = f"{cp_id}_T{idx:03d}"
    if kind == "IRS":
        notional_cr = float(rng.uniform(10.0, 200.0))
        maturity = float(rng.choice([1.0, 2.0, 3.0, 5.0, 7.0, 10.0], p=[0.1, 0.15, 0.2, 0.25, 0.15, 0.15]))
        pay_fixed = bool(rng.random() < 0.5)
        par = model.par_rate(maturity, freq=2)
        if at_market:
            spread_bp = float(rng.normal(0.0, 20.0))         # near-par, +/-20 bp typical
        else:
            # Legacy: struck a long time ago at a rate that differs from today by +/-200 bp.
            spread_bp = float(rng.uniform(-200.0, 200.0))
        fixed_rate = par + spread_bp / 10_000.0
        return dict(trade_id=trade_id, cp_id=cp_id, type="IRS",
                    notional_cr=round(notional_cr, 2),
                    fixed_rate_pct=round(fixed_rate * 100, 4),
                    maturity=maturity, pay_fixed=pay_fixed, freq=2)
    # FXFWD
    notional_usd_mn = float(rng.uniform(1.0, 20.0))
    maturity = float(rng.choice([1 / 12, 3 / 12, 6 / 12, 1.0, 2.0], p=[0.1, 0.2, 0.2, 0.3, 0.2]))
    buy_usd = bool(rng.random() < 0.5)
    # No-arbitrage forward with a small pricing bump for legacy trades.
    import math
    p_inr = float(model.zcb(model.r0, 0.0, maturity))
    fair = spot * math.exp(-r_usd * maturity) / p_inr
    if at_market:
        bump = float(rng.normal(0.0, 0.0010))                # +/- 0.1% rate noise around fair
    else:
        bump = float(rng.uniform(-0.05, 0.05))               # +/- 5% legacy mispricing
    strike = fair * (1.0 + bump)
    return dict(trade_id=trade_id, cp_id=cp_id, type="FXFWD",
                notional_usd_mn=round(notional_usd_mn, 3),
                strike=round(strike, 2),
                maturity=round(maturity, 4), buy_usd=buy_usd)


def _make_trades(rng: np.random.Generator, counterparties: list[Counterparty], *,
                 target_total: int, legacy_share: float, model, spot: float, r_usd: float
                 ) -> list[dict[str, Any]]:
    """Return ~target_total trades spread across CPs. CP01 always holds the original 5."""
    trades: list[dict[str, Any]] = list(_abc_steel_trades(model, spot, r_usd))
    remaining = target_total - len(trades)
    # Deal counts drawn from a Dirichlet to get a fat tail: most CPs have <20 trades, a few have 40+.
    weights = rng.dirichlet(np.ones(len(counterparties) - 1) * 1.4)
    counts = np.maximum(np.round(weights * remaining).astype(int), 2)        # at least 2 per CP
    # Trim / pad so counts sum to `remaining`
    diff = remaining - int(counts.sum())
    while diff != 0:
        i = int(rng.integers(0, len(counts)))
        if diff > 0:
            counts[i] += 1
            diff -= 1
        elif counts[i] > 2:
            counts[i] -= 1
            diff += 1
    for cp, n in zip(counterparties[1:], counts):
        for k in range(1, int(n) + 1):
            at_market = rng.random() >= legacy_share
            trades.append(_random_trade_for(rng, cp.id, k, model, spot, r_usd, at_market=at_market))
    return trades


# ---------------------------------------------------------------- top-level API
def generate_book(seed: int, model, *, spot: float, r_usd: float, n_counterparties: int = 20,
                  n_trades: int = 300, legacy_share: float = 0.20) -> dict[str, pd.DataFrame]:
    """Reproducibly build a synthetic multi-CP book.

    Everything about the book is derived from `seed`: CP names/ratings/sectors, CSA kinds,
    and trade economics. Fixed rates and strikes are frozen off the ACTIVE rate model at
    generation time, so a later run with a different market still prices these same numbers.
    """
    rng = np.random.default_rng(seed)
    cps = _make_counterparties(rng, n_counterparties)
    csas = _make_csas(rng, cps)
    trades = _make_trades(rng, cps, target_total=n_trades, legacy_share=legacy_share,
                          model=model, spot=spot, r_usd=r_usd)
    return {
        "counterparties": pd.DataFrame([{
            "cp_id": c.id, "name": c.name, "sector": c.sector, "rating": c.rating,
            "credit_spread_bp": int(round(c.credit_spread * 10_000)), "recovery": c.recovery,
        } for c in cps]),
        "csas": pd.DataFrame([{
            "cp_id": c.cp_id, "kind": c.kind,
            "threshold_cr": c.threshold / CRORE if c.threshold < 1e14 else float("inf"),
            "mta_cr": c.mta / CRORE if c.mta < 1e14 else float("inf"),
            "mpor_days": c.mpor_days,
        } for c in csas]),
        "trades": pd.DataFrame(trades),
    }


def save_book(book: dict[str, pd.DataFrame], data_dir: Path) -> dict[str, Path]:
    """Write the three CSVs to data/book/. Returns the paths written."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, df in book.items():
        p = data_dir / f"{name}.csv"
        df.to_csv(p, index=False)
        out[name] = p
    return out


def load_book(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the three CSVs back; opposite of save_book."""
    data_dir = Path(data_dir)
    return {name: pd.read_csv(data_dir / f"{name}.csv") for name in ("counterparties", "csas", "trades")}


def trades_dict_for(cp_id: str, trades_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Convert the rows for one counterparty into the dict shape the engine uses (like config.TRADES)."""
    out: dict[str, dict[str, Any]] = {}
    for _, row in trades_df[trades_df["cp_id"] == cp_id].iterrows():
        tid = row["trade_id"]
        if row["type"] == "IRS":
            out[tid] = {"type": "IRS", "notional": float(row["notional_cr"]) * CRORE,
                        "fixed_rate": float(row["fixed_rate_pct"]) / 100.0,
                        "maturity": float(row["maturity"]),
                        "pay_fixed": bool(row["pay_fixed"]), "freq": int(row["freq"])}
        else:
            out[tid] = {"type": "FXFWD", "notional_usd": float(row["notional_usd_mn"]) * 1e6,
                        "strike": float(row["strike"]), "maturity": float(row["maturity"]),
                        "buy_usd": bool(row["buy_usd"])}
    return out


def csa_for(cp_id: str, csas_df: pd.DataFrame) -> dict[str, float]:
    """Return the CSA dict (threshold, mta in rupees; mpor_days) for one counterparty."""
    row = csas_df.loc[csas_df["cp_id"] == cp_id].iloc[0]
    th = float(row["threshold_cr"])
    mta = float(row["mta_cr"])
    return {
        "kind": str(row["kind"]),
        "threshold": th * CRORE if np.isfinite(th) else 1e15,
        "mta": mta * CRORE if np.isfinite(mta) else 1e15,
        "mpor_days": int(row["mpor_days"]),
    }


BOOK_DIR = config.DATA_DIR / "book"
