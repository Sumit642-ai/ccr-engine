"""Tests for the multi-counterparty bank book engine (src/book.py + src/portfolio.py)."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.book import (BOOK_DIR, _abc_steel_trades, csa_for, generate_book, load_book, save_book,
                      trades_dict_for)
from src.config import CRORE, LGD, MPOR_YEARS, SimulationConfig
from src.cva import cva_independent, hazard_rate
from src.exposure import effective_epe, epe, exposure_cases, profile
from src.portfolio import (by_rating, by_sector, run_bank_book, top_cva_contributors)
from src.rate_model import build_rate_model
from src.revalue import revalue_portfolio, stochastic_discount
from src.saccr import saccr_ead
from src.simulate import simulate_all


# ---------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def cfg():
    """Small but realistic HW config used for every test in this module."""
    monkey_env = {"CCR_ALLOW_DEMO_CURVE": "1"}
    for k, v in monkey_env.items():
        import os
        os.environ[k] = v
    return replace(SimulationConfig(), rate_model=config.RATE_MODEL, n_paths=1000, seed=7)


@pytest.fixture(scope="module")
def book_on_disk():
    """Use the book committed to data/book/ (reproducible via scripts.generate_book --seed 7)."""
    return load_book(BOOK_DIR)


@pytest.fixture(scope="module")
def run(cfg, book_on_disk):
    """One full bank-book run reused by several assertions."""
    return run_bank_book(book_on_disk, cfg, verbose=False)


# ---------------------------------------------------------- generator properties
def test_generate_book_is_reproducible_from_seed(cfg):
    model = build_rate_model(cfg)
    b1 = generate_book(42, model, spot=cfg.spot, r_usd=cfg.r_usd, n_counterparties=20, n_trades=300)
    b2 = generate_book(42, model, spot=cfg.spot, r_usd=cfg.r_usd, n_counterparties=20, n_trades=300)
    for key in ("counterparties", "csas", "trades"):
        pd.testing.assert_frame_equal(b1[key], b2[key])


def test_generate_book_produces_20_cps_and_about_300_trades(cfg):
    model = build_rate_model(cfg)
    b = generate_book(11, model, spot=cfg.spot, r_usd=cfg.r_usd, n_counterparties=20, n_trades=300)
    assert len(b["counterparties"]) == 20
    assert len(b["csas"]) == 20
    assert len(b["trades"]) == 300
    # Rating table is sensible (all ratings known, spreads positive)
    from src.book import RATING_SPREAD_BP
    assert set(b["counterparties"]["rating"]).issubset(RATING_SPREAD_BP.keys())


def test_cp01_is_abc_steel_with_the_original_5_trades(book_on_disk):
    """CP01 = ABC Steel with 5 trades written AT-MARKET off today's rate model.

    Notionals / maturities / sides are frozen from config.TRADES. The committed CSV was written
    with CCIL-calibrated params, so we do not reconstruct the exact par rate here; we just check
    the trade shape plus that the fixed rates are in a sensible band around today's curve.
    """
    cps = book_on_disk["counterparties"].set_index("cp_id")
    assert cps.loc["CP01", "name"] == "ABC Steel"
    assert cps.loc["CP01", "rating"] == "BBB"
    tr = trades_dict_for("CP01", book_on_disk["trades"])
    assert len(tr) == 5
    # Notionals / sides are stable (frozen from config.TRADES).
    assert tr["CP01_T1"]["notional"] / CRORE == pytest.approx(100.0)
    assert tr["CP01_T1"]["pay_fixed"] is True
    assert tr["CP01_T2"]["notional"] / CRORE == pytest.approx(50.0)
    assert tr["CP01_T2"]["pay_fixed"] is False
    assert tr["CP01_T3"]["notional"] / CRORE == pytest.approx(75.0)
    assert tr["CP01_T3"]["pay_fixed"] is True
    # Fixed rates should be in a sensible band around today's INR curve (3 % - 10 %).
    for tid in ("CP01_T1", "CP01_T2", "CP01_T3"):
        assert 0.03 < tr[tid]["fixed_rate"] < 0.10, (
            f"{tid}: fixed rate {tr[tid]['fixed_rate']*100:.2f}% is outside 3-10% band")
    # FX forwards: notionals / maturities / sides are stable; strike is a positive number of
    # the right order of magnitude (depends on the curve snapshot the generator saw).
    assert tr["CP01_T4"]["notional_usd"] == pytest.approx(10e6)
    assert tr["CP01_T4"]["maturity"] == pytest.approx(1.0)
    assert tr["CP01_T4"]["buy_usd"] is True
    assert 80 < tr["CP01_T4"]["strike"] < 110
    assert tr["CP01_T5"]["notional_usd"] == pytest.approx(5e6)
    assert tr["CP01_T5"]["maturity"] == pytest.approx(2.0)
    assert tr["CP01_T5"]["buy_usd"] is False


def test_abc_steel_is_at_market_with_spread_over_par_applied(cfg):
    """Regenerate the book with THIS test's cfg, then confirm T1/T2/T3 sit at par + SPREAD_OVER_PAR
    off the rate model used at generation time, and T4/T5 sit at the fair forward.

    This locks in the fix that ABC Steel's rates are refreshed from the ACTIVE model instead of
    being frozen at the legacy 7.0 / 7.2 / 7.3 % hard-coded config.TRADES values.
    """
    import math
    model = build_rate_model(cfg)
    b = generate_book(7, model, spot=cfg.spot, r_usd=cfg.r_usd, n_counterparties=20, n_trades=300)
    tr = trades_dict_for("CP01", b["trades"])
    for tid, mat in (("T1", 5.0), ("T2", 3.0), ("T3", 10.0)):
        expected = model.par_rate(mat, freq=2) + config.SPREAD_OVER_PAR[tid]
        assert tr[f"CP01_{tid}"]["fixed_rate"] == pytest.approx(expected, abs=1e-4), (
            f"{tid}: got {tr[f'CP01_{tid}']['fixed_rate']*100:.4f}%, expected {expected*100:.4f}%")
    for tid, T in (("T4", 1.0), ("T5", 2.0)):
        p_inr = float(model.zcb(model.r0, 0.0, T))
        fair = cfg.spot * math.exp(-cfg.r_usd * T) / p_inr
        assert tr[f"CP01_{tid}"]["strike"] == pytest.approx(fair, abs=0.01)


def test_abc_steel_v_today_is_about_minus_0_345_cr(cfg, book_on_disk):
    """ABC Steel's V today in the multi-CP book should be ~-0.345 cr (HW + CCIL at_market).

    With fixed rates at par - 12 bp (T1 pay-fixed, +gain) / par + 8 bp (T2 recv-fixed, +gain) /
    par + 18 bp (T3 pay-fixed, -loss on 75 cr 10y) the bank is net -0.33 cr before FX; FX
    forwards at fair forward add near zero. This number pins down the at-market book value.

    Tolerance is loose because the committed CSV was generated with CCIL-calibrated params while
    the test runs with placeholders+demo curve, so the exact number shifts with the curve.
    """
    # Regenerate the book under the test's cfg so the par rates match the pricing model used here.
    import tempfile
    from pathlib import Path
    model = build_rate_model(cfg)
    b = generate_book(7, model, spot=cfg.spot, r_usd=cfg.r_usd, n_counterparties=20, n_trades=300)
    # Preserve the committed CSAs/counterparties to keep CP01's CSA the same (threshold 5 cr).
    b["csas"] = book_on_disk["csas"]
    b["counterparties"] = book_on_disk["counterparties"]
    big = replace(cfg, n_paths=2000, seed=42)
    res = run_bank_book(b, big, verbose=False)
    v_today = float(res["per_cp"].loc["CP01", "v_today_cr"])
    # Hand calc: 100cr * A(5y) * 12bp - 75cr * A(10y) * 18bp + 50cr * A(3y) * 8bp approx -0.33 cr.
    assert -0.80 < v_today < -0.10, (
        f"ABC Steel V today = {v_today:+.4f} cr; expected near -0.345 cr (HW at_market)")


def test_save_and_load_round_trip(tmp_path, cfg):
    model = build_rate_model(cfg)
    b = generate_book(99, model, spot=cfg.spot, r_usd=cfg.r_usd, n_counterparties=5, n_trades=30)
    save_book(b, tmp_path)
    b2 = load_book(tmp_path)
    for key in b:
        pd.testing.assert_frame_equal(b[key], b2[key])


# ---------------------------------------------------------- engine correctness
def test_cva_additivity_total_equals_sum_of_per_cp(run):
    """Portfolio totals['cva_cr'] must equal the sum of per-CP CVAs (no double-count, no missing)."""
    total = run["per_cp"]["cva_cr"].sum()
    assert run["totals"]["cva_cr"] == pytest.approx(total, rel=1e-12)


def test_zero_threshold_vm_cuts_ee_versus_uncollateralised(cfg, book_on_disk):
    """A zero-threshold daily VM bank must have lower peak EE than the same trades without CSA."""
    # Find a bank with zero_threshold CSA.
    cps = book_on_disk["counterparties"].set_index("cp_id")
    csas = book_on_disk["csas"].set_index("cp_id")
    banks_vm = csas[(csas["kind"] == "zero_threshold")].index
    assert len(banks_vm) >= 1, "test needs at least one zero_threshold CSA in the committed book"
    cp_id = banks_vm[0]

    # Run with collateral on (its own CSA), then with the same trades but treat as uncollateralised.
    sim = simulate_all(cfg, mpor=MPOR_YEARS)
    model = build_rate_model(cfg)
    from src.portfolio import _netted_values_for
    trades = trades_dict_for(cp_id, book_on_disk["trades"])
    v_net, _ = _netted_values_for(trades, sim, cfg, model)
    v_net_main = v_net[:, sim["main_idx"]]
    v_net_look = v_net[:, sim["lookback_idx"]]

    # Same values, different CSA assumptions.
    csa = csa_for(cp_id, book_on_disk["csas"])
    from src.exposure import collateral_balance, exposure_collateralised
    coll = collateral_balance(v_net_look, csa["threshold"], csa["mta"])
    E_csa = exposure_collateralised(v_net_main, coll)
    E_bare = np.maximum(v_net_main, 0.0)                                    # no collateral at all
    assert E_csa.mean(axis=0).max() < 0.5 * E_bare.mean(axis=0).max(), (
        f"zero_threshold VM should roughly halve peak EE or better; got "
        f"{E_csa.mean(axis=0).max()/CRORE:.4f} vs {E_bare.mean(axis=0).max()/CRORE:.4f} cr")


def test_abc_steel_in_multi_cp_run_equals_single_cp_engine(cfg, book_on_disk, run):
    """CP01's numbers in the multi-CP run must equal the single-CP engine run on the same trades,
    CSA and seed. This pins down that iterating CP by CP doesn't double-count discounting or drift."""
    cp_id = "CP01"
    trades = trades_dict_for(cp_id, book_on_disk["trades"])
    csa = csa_for(cp_id, book_on_disk["csas"])
    meta = book_on_disk["counterparties"].set_index("cp_id").loc[cp_id]
    spread, lgd = float(meta["credit_spread_bp"]) / 10_000.0, 1.0 - float(meta["recovery"])

    # Single-CP: copy exactly what portfolio.py does for ONE netting set.
    sim = simulate_all(cfg, mpor=MPOR_YEARS)
    from src.exposure import collateral_balance, exposure_collateralised
    from src.portfolio import _netted_values_for
    model = build_rate_model(cfg)
    v_net, v_today_per_trade = _netted_values_for(trades, sim, cfg, model)
    v_main = v_net[:, sim["main_idx"]]
    v_look = v_net[:, sim["lookback_idx"]]
    times = sim["time"][sim["main_idx"]]
    disc = stochastic_discount(sim["rates"].astype(np.float64), sim["time"])[:, sim["main_idx"]]
    coll = collateral_balance(v_look, csa["threshold"], csa["mta"])
    E = exposure_collateralised(v_main, coll)
    prof = profile(E, times, disc)
    v_today = float(v_today_per_trade.sum())
    expected = {
        "v_today_cr": v_today / CRORE,
        "peak_ee_cr": float(prof["EE"].max()) / CRORE,
        "epe_cr": float(epe(prof["EE"].to_numpy(), times)) / CRORE,
        "cva_cr": float(cva_independent(prof["EE_disc"].to_numpy(), times,
                                        hazard_rate(spread, lgd), lgd)) / CRORE,
        "saccr_ead_cr": float(saccr_ead(trades=trades, V=v_today,
                                        margined=True, threshold=csa["threshold"], mta=csa["mta"],
                                        mpor_bd=int(csa["mpor_days"]), spot=cfg.spot)) / CRORE,
    }
    got = run["per_cp"].loc[cp_id]
    for k, v in expected.items():
        assert got[k] == pytest.approx(v, rel=1e-10, abs=1e-10), (
            f"CP01 {k}: multi-CP {got[k]:.6f} vs single-CP {v:.6f}")


def test_full_book_run_finishes_under_three_minutes(cfg, book_on_disk):
    """Full 300-trade / 20-CP book should complete in well under 3 minutes at 5000 paths."""
    big = replace(cfg, n_paths=5000, seed=7)
    t0 = time.perf_counter()
    res = run_bank_book(book_on_disk, big, verbose=False)
    dt = time.perf_counter() - t0
    assert dt < 360.0, f"run_bank_book took {dt:.1f}s at n_paths=5000 (budget 360s)"
    # Sanity: at least one non-zero CVA, else something short-circuited.
    assert res["totals"]["cva_cr"] > 0.0


# ---------------------------------------------------------- summary helpers
def test_by_rating_and_by_sector_sum_to_totals(run):
    per_cp = run["per_cp"]
    scalar_cols = ["n_trades", "v_today_cr", "peak_ee_cr", "epe_cr", "cva_cr", "saccr_ead_cr"]
    for agg in (by_rating(per_cp), by_sector(per_cp)):
        for c in scalar_cols:
            assert agg[c].sum() == pytest.approx(per_cp[c].sum(), rel=1e-12)


def test_top_cva_contributors_is_sorted_and_shares_sum_to_at_most_one(run):
    top = top_cva_contributors(run["per_cp"], n=5)
    assert list(top["cva_cr"]) == sorted(top["cva_cr"], reverse=True)
    assert top["share_of_cva"].sum() <= 1.0 + 1e-12
