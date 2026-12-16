"""Three pre-deal CVA quotes against ABC Steel's existing netting set.

Shows:
  (a) a NEW 5y pay-fixed swap on ABC Steel (adds risk — the book is already long INR rates)
  (b) a NEW 5y receive-fixed swap on ABC Steel (offsets risk)
  (c) a NEW 1y USD/INR forward on ABC Steel (buy USD)

Everything runs on ONE simulation (common random numbers), so the three numbers are directly
comparable and the whole script finishes in a few seconds. Amounts in crore.

Usage:
    venv/Scripts/python.exe -m scripts.abc_steel_predeals
"""
from __future__ import annotations

import math
from dataclasses import replace

from src import config
from src.book import BOOK_DIR, csa_for, load_book, trades_dict_for
from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.incremental import allocate_cva_marginal, cva_charge_bp
from src.rate_model import build_rate_model
from src.simulate import simulate_all


def _fmt_cr(x: float) -> str:
    return f"{x / CRORE:+.4f} cr"


def main() -> None:
    cfg = replace(SimulationConfig(), rate_model=config.RATE_MODEL, n_paths=2000, seed=42)
    book = load_book(BOOK_DIR)
    trades = trades_dict_for("CP01", book["trades"])
    csa = csa_for("CP01", book["csas"])
    meta = book["counterparties"].set_index("cp_id").loc["CP01"]
    spread = float(meta["credit_spread_bp"]) / 10_000.0
    lgd = 1.0 - float(meta["recovery"])

    print(f"Counterparty: {meta['name']} ({meta['rating']}, {meta['sector']}, "
          f"spread = {int(round(spread*1e4))} bp, LGD = {lgd:.0%})")
    print(f"CSA: {csa['kind']}  threshold = {csa['threshold']/CRORE:.2f} cr  "
          f"MTA = {csa['mta']/CRORE:.2f} cr  MPOR = {csa['mpor_days']} bd")
    print(f"Existing netting set: {len(trades)} trades")

    print("\nSimulating paths (shared across all three quotes)...", flush=True)
    sim = simulate_all(cfg, mpor=MPOR_YEARS)
    model = build_rate_model(cfg)
    par_5y = model.par_rate(5.0, freq=2)
    pinr_1y = float(model.zcb(model.r0, 0.0, 1.0))
    fwd_1y = cfg.spot * math.exp(-cfg.r_usd * 1.0) / pinr_1y
    print(f"5y par rate = {par_5y*100:.3f}%   1y fair USD/INR forward = {fwd_1y:.2f}")

    # --------------------------- Quote (a): new 5y pay-fixed swap at today's par
    qa_trade = {"type": "IRS", "notional": 100 * CRORE, "fixed_rate": par_5y, "maturity": 5.0,
                "pay_fixed": True, "freq": 2}
    qa = cva_charge_bp(trades, qa_trade, sim, cfg, csa, spread, lgd, model=model)

    # --------------------------- Quote (b): new 5y receive-fixed swap at today's par
    qb_trade = {**qa_trade, "pay_fixed": False}
    qb = cva_charge_bp(trades, qb_trade, sim, cfg, csa, spread, lgd, model=model)

    # --------------------------- Quote (c): new 1y buy-USD forward at fair forward
    qc_trade = {"type": "FXFWD", "notional_usd": 10e6, "strike": round(fwd_1y, 2),
                "maturity": 1.0, "buy_usd": True}
    qc = cva_charge_bp(trades, qc_trade, sim, cfg, csa, spread, lgd, model=model)

    # --------------------------- Allocation of the BASE netting set
    alloc = allocate_cva_marginal(trades, sim, cfg, csa, spread, lgd, model=model)

    print("\n" + "=" * 78)
    print("Base netting-set CVA (ABC Steel, HW + CCIL): {:+.4f} cr".format(qa["base"] / CRORE))
    print("=" * 78)

    for label, trade, q, plain in [
        ("(a) NEW 5y pay-fixed swap, 100 cr, fixed = par",
         qa_trade, qa,
         "The bank's existing book with ABC Steel is already long INR rates (T1 and T3 are "
         "pay-fixed). Adding another 100 cr 5y pay-fixed swap doubles down on that risk: on paths "
         "where rates rise, the bank is owed more, so exposure and CVA go UP. Incremental CVA is "
         "positive; the netting benefit is small (nothing in the book naturally offsets a pay-fixed)."),
        ("(b) NEW 5y receive-fixed swap, 100 cr, fixed = par",
         qb_trade, qb,
         "This is the mirror of (a) and partially hedges the pay-fixed book. The incremental CVA "
         "is NEGATIVE or very small: the new trade cancels exposure on rate-up paths, so the book's "
         "CVA goes DOWN once we put the hedge on. The desk can afford to quote a BETTER-than-par "
         "fixed rate on this trade (negative charge = we pay LESS on the fixed we receive, i.e. "
         "accept a lower rate) and still break even on credit cost."),
        ("(c) NEW 1y buy-USD forward, USD 10 mn at fair forward",
         qc_trade, qc,
         "A 1y FX forward adds a different risk factor (USD/INR). It's short-dated so credit "
         "exposure is small, and the correlation with existing INR swap exposure is modest. The "
         "incremental CVA is small; the charge is quoted upfront in bp of (N_usd x S0 x exp(-r_usd T))."),
    ]:
        print("\n" + "-" * 78)
        print(label)
        print("-" * 78)
        print(f"  Standalone CVA     : {_fmt_cr(q['standalone'])}")
        print(f"  Base CVA           : {_fmt_cr(q['base'])}")
        print(f"  With-new CVA       : {_fmt_cr(q['with_new'])}")
        print(f"  Incremental CVA    : {_fmt_cr(q['incremental'])}")
        print(f"  Netting benefit    : {_fmt_cr(q['netting_benefit'])}")
        unit = "bp/yr running" if q["charge_bp_kind"] == "running" else "bp upfront (of USD-leg PV)"
        print(f"  CVA charge         : {q['charge_bp']:+.2f} {unit}")
        print(f"\n  Plain English:\n  {plain}")

    # ----- Trade-level allocation of the existing book
    print("\n" + "=" * 78)
    print("Trade-level CVA allocation of the EXISTING ABC Steel book (sums to base CVA)")
    print("=" * 78)
    print(f"{'Trade':<12} {'CVA (cr)':>14} {'Share':>10}")
    total = sum(alloc.values())
    for tid, c in sorted(alloc.items(), key=lambda x: -x[1]):
        share = c / total if total != 0 else 0.0
        print(f"{tid:<12} {c/CRORE:>+14.5f} {share:>+10.1%}")
    print(f"{'Total':<12} {total/CRORE:>+14.5f} {'100%':>10}")


if __name__ == "__main__":
    main()
