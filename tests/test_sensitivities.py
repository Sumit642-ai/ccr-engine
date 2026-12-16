"""Sensitivities: sign, linearity in small bumps, and a book-wide ladder sanity check.

Uses a two-trade mini book (one pay-fixed 5y IRS and one 1y buy-USD forward) under Hull-White on
the demo CCIL curve so the runs finish in a few seconds at n_paths = 400.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import CRORE, SimulationConfig
from src.sensitivities import (BumpedCurve, CrnDraws, IR_TENORS, credit_spread_delta_per_tenor,
                               draw_common_shocks, fx_delta, ir_delta_per_tenor)


def _mini_cps() -> dict[str, dict]:
    """One counterparty with a pay-fixed 5y swap and a 1y buy-USD forward."""
    return {
        "CP_T": {
            "name": "Test CP", "sector": "large corporate", "rating": "BBB",
            "trades": {
                "T1": {"type": "IRS", "notional": 100 * CRORE, "fixed_rate": 0.070,
                       "maturity": 5.0, "pay_fixed": True, "freq": 2},
                "T4": {"type": "FXFWD", "notional_usd": 10e6, "strike": 86.0,
                       "maturity": 1.0, "buy_usd": True},
            },
            "csa": {"kind": "none", "threshold": 1e15, "mta": 1e15, "mpor_days": 10},
            "spread": 0.025, "lgd": 0.6, "recovery": 0.4,
        }
    }


def _cfg(n_paths: int = 400) -> SimulationConfig:
    return SimulationConfig(n_paths=n_paths, seed=7, horizon=10.0, rate_model="hull_white")


def test_ir_bucket_bump_raises_cva_for_a_pay_fixed_swap_book() -> None:
    """A pay-fixed book is in the money when rates rise (positive-sensitivity side), so a bump
    of the 5y (or any) tenor should RAISE CVA at those tenors."""
    cfg = _cfg(600)
    draws = draw_common_shocks(cfg)
    df = ir_delta_per_tenor(_mini_cps(), cfg, draws)
    row = df.loc["CP_T"]
    assert row["5y"] > 0, f"5y bump should raise CVA for a pay-fixed book; got {row['5y']}"
    assert row["parallel"] > 0


def test_sum_of_bucket_deltas_is_close_to_parallel_shift() -> None:
    """A 1 bp bump at every tenor added together should be ~1 bp parallel (not exact because
    the local-tent bumps overlap at the inner nodes, but within a loose tolerance)."""
    cfg = _cfg(600)
    draws = draw_common_shocks(cfg)
    df = ir_delta_per_tenor(_mini_cps(), cfg, draws)
    row = df.loc["CP_T"]
    assert row["parallel"] > 0
    ratio = row["sum_buckets"] / row["parallel"]
    assert 0.6 < ratio < 1.6, f"sum_buckets/parallel = {ratio:.2f} out of band (0.6, 1.6)"


def test_ir_delta_is_approximately_linear_at_small_bumps() -> None:
    """CVA sensitivity should scale ~linearly with the bump for small bumps (1 bp vs 2 bp)."""
    cfg = _cfg(600)
    draws = draw_common_shocks(cfg)
    df1 = ir_delta_per_tenor(_mini_cps(), cfg, draws, bump_bp=1.0)
    df2 = ir_delta_per_tenor(_mini_cps(), cfg, draws, bump_bp=2.0)
    for T in IR_TENORS:
        col = f"{int(T)}y"
        d1 = df1.loc["CP_T", col]
        d2 = df2.loc["CP_T", col]
        if abs(d1) < 1.0:                              # only check tenors with meaningful delta (> 1 rupee)
            continue
        ratio = d2 / (2 * d1)
        assert 0.85 < ratio < 1.15, f"{col}: 2bp/(2*1bp) = {ratio:.3f}, expected ~1"


def test_fx_delta_sign_matches_buy_usd_forward() -> None:
    """Buy-USD forward gains when USD/INR rises, so we are MORE likely to be in the money with
    this CP on default and CVA RISES (positive delta)."""
    cfg = _cfg(600)
    draws = draw_common_shocks(cfg)
    s = fx_delta(_mini_cps(), cfg, draws)
    assert s.loc["CP_T"] > 0


def test_fx_delta_single_buy_usd_forward_matches_expected_scale() -> None:
    """A standalone buy-USD forward has FX delta ~ LGD * N_usd * spot * 1% * PD_sum * disc.

    Concretely: N_usd=10M, spot~85, bump=1%, 1y, LGD=0.6, spread=250bp -> lambda~0.0417,
    PD(1y)~0.0408, disc~0.95. Expected around (0.6 * 8.5e6 * 0.0408 * 0.95) ~ 200k rupees.
    Checks the pipeline: the strike stays fixed under the spot bump; only FX paths rescale.
    """
    cfg = _cfg(1500)
    draws = draw_common_shocks(cfg)
    cps = {"X": {"name": "X", "sector": "bank", "rating": "A",
                 "trades": {"F": {"type": "FXFWD", "notional_usd": 10e6, "strike": 86.0,
                                   "maturity": 1.0, "buy_usd": True}},
                 "csa": {"kind": "none", "threshold": 1e15, "mta": 1e15, "mpor_days": 10},
                 "spread": 0.025, "lgd": 0.6, "recovery": 0.4}}
    s = fx_delta(cps, cfg, draws)
    val = float(s.loc["X"])
    # Loose band: between 50k and 600k rupees (order-of-magnitude check).
    assert 50_000 < val < 600_000, f"FX delta {val:,.0f} out of plausible band"


def test_credit_spread_delta_is_positive_at_every_tenor() -> None:
    """Widening the hazard at any tenor can only RAISE CVA (more default probability).
    For a book with non-zero exposure at every tenor we actually expect every bucket > 0."""
    cfg = _cfg(600)
    draws = draw_common_shocks(cfg)
    df = credit_spread_delta_per_tenor(_mini_cps(), cfg, draws)
    for col in df.columns:
        assert df.loc["CP_T", col] >= -1e-6, f"{col} delta negative: {df.loc['CP_T', col]}"
    assert df.loc["CP_T"].sum() > 0


def test_credit_spread_delta_scales_linearly() -> None:
    """Hazard deltas should scale linearly with the bump for small bumps."""
    cfg = _cfg(600)
    draws = draw_common_shocks(cfg)
    d1 = credit_spread_delta_per_tenor(_mini_cps(), cfg, draws, bump_bp=1.0)
    d2 = credit_spread_delta_per_tenor(_mini_cps(), cfg, draws, bump_bp=2.0)
    for col in d1.columns:
        a, b = d1.loc["CP_T", col], d2.loc["CP_T", col]
        if abs(a) < 1.0:
            continue
        ratio = b / (2 * a)
        assert 0.95 < ratio < 1.05, f"{col}: {ratio:.3f}"


def test_bumped_curve_is_identity_outside_grid() -> None:
    """Tent bump at 5y should not change yields far from 5y (e.g. at 0.1y or 30y)."""
    from src.curve import default_curve
    base = default_curve(demo=True)
    bumped = BumpedCurve(base, tenor=5.0, bump=1e-4, grid=(1.0, 2.0, 5.0, 10.0))
    assert abs(float(bumped.yield_at(0.1)) - float(base.yield_at(0.1))) < 1e-9
    assert float(bumped.yield_at(5.0)) - float(base.yield_at(5.0)) == pytest.approx(1e-4, rel=1e-6)
