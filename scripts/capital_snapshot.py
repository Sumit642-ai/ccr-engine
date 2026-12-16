"""Print the CVA capital + hedge snapshot: table, IR ladder, FX, top CS01 names, MC SE.

Run:  python -m scripts.capital_snapshot [--n-paths 5000] [--seeds 3,11,42]

Everything prints in crore (except raw CS01 which stays in rupees per bp).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.book import load_book
from src.config import CRORE, SimulationConfig
from src.cva_capital import (ba_cva_reduced, capital_summary, hedge_views, per_cp_hedge_table,
                               sa_cva_capital, swap_notional_to_offset_delta)
from src.rate_model import build_rate_model
from src.portfolio import run_bank_book
from src.sensitivities import (cps_from_book, credit_spread_delta_per_tenor, draw_common_shocks,
                                fx_delta, ir_delta_per_tenor)


def _run_sensitivities(cps: dict, cfg: SimulationConfig) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """One (seed, n_paths) draw -> (IR ladder DataFrame, FX Series, CS DataFrame)."""
    draws = draw_common_shocks(cfg)
    return (ir_delta_per_tenor(cps, cfg, draws),
            fx_delta(cps, cfg, draws),
            credit_spread_delta_per_tenor(cps, cfg, draws))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-paths", type=int, default=5000)
    ap.add_argument("--seeds", type=str, default="3,11,42",
                    help="Comma-separated seeds for the MC SE study.")
    ap.add_argument("--book-dir", type=str, default="data/book")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]

    import os
    os.environ.setdefault("CCR_ALLOW_DEMO_CURVE", "1")

    book = load_book(Path(args.book_dir))
    cps = cps_from_book(book)
    cfg0 = replace(SimulationConfig(), rate_model="hull_white", n_paths=args.n_paths, seed=seeds[0])
    book_res = run_bank_book(book, cfg0, use_collateral=True, verbose=False, keep_ee_profiles=False)
    per_cp = book_res["per_cp"]

    # ---- Sensitivities at each seed
    print(f"\nMC SE study at n_paths={args.n_paths}, seeds={seeds}")
    ladders, fxs, cs_books = [], [], []
    irs, fxs_series, css = [], [], []
    for s in seeds:
        cfg = replace(cfg0, seed=s)
        ir, fx_s, cs = _run_sensitivities(cps, cfg)
        irs.append(ir); fxs_series.append(fx_s); css.append(cs)
        ladders.append(ir.drop(columns=["parallel", "sum_buckets"]).sum(axis=0).values / CRORE)
        fxs.append(float(fx_s.sum()) / CRORE)
        cs_books.append(cs.sum(axis=0).values / CRORE)

    ladders_arr = np.asarray(ladders)
    tenor_names = irs[0].drop(columns=["parallel", "sum_buckets"]).columns.tolist()
    mean_lad = ladders_arr.mean(axis=0)
    sd_lad = ladders_arr.std(axis=0, ddof=1)
    print("\nIR delta ladder (crore / 1 bp), mean +/- MC SE across seeds:")
    print(f"  {'tenor':>6}  {'mean':>10}  {'MC SE':>10}  {'SE/|mean|':>10}")
    for i, t in enumerate(tenor_names):
        rel = sd_lad[i] / abs(mean_lad[i]) if abs(mean_lad[i]) > 1e-12 else float("inf")
        print(f"  {t:>6}  {mean_lad[i]:+10.5f}  {sd_lad[i]:10.5f}  {rel:9.1%}")

    print(f"\nFX delta (crore / +1%): mean = {np.mean(fxs):+.5f}, MC SE = {np.std(fxs, ddof=1):.5f}")
    cs_arr = np.asarray(cs_books)
    cs_names = css[0].columns.tolist()
    print(f"\nCredit-spread delta ladder (crore / 1 bp, book-sum by tenor):")
    for i, t in enumerate(cs_names):
        print(f"  {t:>6}  mean = {cs_arr[:, i].mean():+.5f}  MC SE = {cs_arr[:, i].std(ddof=1):.5f}")

    # ---- Capital at the first seed
    ir, fx_s, cs = irs[0], fxs_series[0], css[0]
    ns_by_cp = {cp: [{"M": None, "trades": cps[cp]["trades"],
                       "EAD": float(per_cp.loc[cp, "saccr_ead_cr"]) * CRORE}] for cp in per_cp.index}
    ba = ba_cva_reduced(per_cp, ns_by_cp)
    sa = sa_cva_capital(ir, fx_s, cs, per_cp)
    print(f"\nCapital at n_paths={args.n_paths}, seed={seeds[0]}:")
    print(capital_summary(ba, sa).to_string())

    # ---- Hedge views
    hv = hedge_views(per_cp, ba, ir, top_n=5)
    print("\nEconomic hedge (top 5 by CS01):")
    print(hv["economic"].to_string(float_format=lambda x: f"{x:+.4f}"))
    tenor_series = ir.drop(columns=["parallel", "sum_buckets"]).sum(axis=0)
    top_tenor = tenor_series.abs().idxmax()
    top_delta_cr_per_bp = float(tenor_series.loc[top_tenor]) / CRORE
    print(f"Top IR tenor by |delta|: {top_tenor}  ({top_delta_cr_per_bp:+.5f} cr / 1 bp)")
    print("\nCapital hedge (top 5 by SCVA):")
    print(hv["capital"].to_string(float_format=lambda x: f"{x:.4f}"))

    # ---- Hedge sizing: swap notional to offset the top IR bucket delta
    model = build_rate_model(cfg0)
    tenor_years = float(top_tenor.replace("y", ""))
    freq = 2
    pay_times = (1 / freq) * np.arange(1, int(round(tenor_years * freq)) + 1)
    dfs = np.array([float(model.zcb(model.r0, 0.0, t)) for t in pay_times])
    hs = swap_notional_to_offset_delta(float(tenor_series.loc[top_tenor]),
                                         par_rate=model.par_rate(tenor_years, freq),
                                         maturity=tenor_years,
                                         discount_factors=dfs, freq=freq)
    print(f"\nHedge sizing: {hs['direction']} INR swap at {top_tenor} to offset the {top_tenor} IR delta")
    print(f"  annuity for N=1 (used in sizing)   = {hs['annuity_per_unit']:.4f} rupees/rupee of notional")
    print(f"  notional = delta / (1 bp x annuity) = {abs(hs['notional']) / CRORE:,.2f} cr {hs['direction']}")

    # ---- Full per-CP table
    full = per_cp_hedge_table(per_cp, ba, book["csas"])
    print("\nPer-counterparty table (all 20 CPs):")
    print(full.to_string(float_format=lambda x: f"{x:+.3f}" if abs(x) < 1 else f"{x:,.2f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
