"""BA-CVA reduced + SA-CVA delta-only: formula, hand calculation, non-negativity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CRORE
from src.cva_capital import (ALPHA, DS_BA_CVA, M_CAP, RHO_BA, RW_BA_CVA, SECTOR_TO_MAR50,
                             ba_cva_reduced, discount_factor, rw_ba_cva, sa_cva_capital,
                             sacva_cs_capital, sacva_fx_capital, sacva_ir_capital, scva_counterparty)


# ---------------------------------------------------------- BA-CVA
def test_discount_factor_properties() -> None:
    """DF(M -> 0) -> 1, DF monotone decreasing, DF(5) ~ 0.886."""
    assert discount_factor(1e-9) == pytest.approx(1.0, abs=1e-6)
    assert discount_factor(1.0) > discount_factor(5.0)
    expected = (1 - np.exp(-0.05 * 5.0)) / (0.05 * 5.0)
    assert discount_factor(5.0) == pytest.approx(expected, rel=1e-9)


def test_rw_ba_cva_financials_ig_is_5pct_and_hy_is_12pct() -> None:
    assert rw_ba_cva("bank", "AAA") == 0.05
    assert rw_ba_cva("NBFC", "BBB") == 0.05
    assert rw_ba_cva("bank", "BB") == 0.12


def test_rw_ba_cva_large_corporate_ig_is_3pct() -> None:
    assert rw_ba_cva("large corporate", "A") == 0.03
    assert rw_ba_cva("large corporate", "B") == 0.07


def test_scva_counterparty_matches_formula() -> None:
    """SCVA_c = (1/alpha) * RW * sum_NS (M * EAD * DF). Hand calc for 1 netting set."""
    ns = [{"M": 3.0, "EAD": 10 * CRORE}]         # 10 crore EAD, 3y effective maturity
    r = scva_counterparty("BBB", "large corporate", ns)
    rw = 0.03
    expected = (1 / ALPHA) * rw * (3.0 * 10 * CRORE * discount_factor(3.0))
    assert r["SCVA"] == pytest.approx(expected, rel=1e-9)
    assert r["RW"] == rw


def test_ba_cva_reduced_two_counterparty_hand_calc() -> None:
    """Hand calc on 2 CPs so diversification kicks in.

    CP1: financials AAA, 1 netting set with M=3, EAD=20 cr -> RW=5%, SCVA1 = (1/1.4) * 0.05 * 3 * 20cr * DF(3)
    CP2: large corp BBB, 1 netting set with M=5, EAD=30 cr -> RW=3%, SCVA2 = (1/1.4) * 0.03 * 5 * 30cr * DF(5)
    K_reduced = sqrt((0.5*(S1+S2))^2 + (1-0.25)*(S1^2 + S2^2))
    """
    per_cp = pd.DataFrame({
        "name": ["Fin AAA", "Corp BBB"],
        "sector": ["bank", "large corporate"],
        "rating": ["AAA", "BBB"],
    }, index=pd.Index(["CP1", "CP2"], name="cp_id"))
    ns_map = {
        "CP1": [{"M": 3.0, "EAD": 20 * CRORE}],
        "CP2": [{"M": 5.0, "EAD": 30 * CRORE}],
    }
    out = ba_cva_reduced(per_cp, ns_map)
    s1 = (1/ALPHA) * 0.05 * 3.0 * 20*CRORE * discount_factor(3.0)
    s2 = (1/ALPHA) * 0.03 * 5.0 * 30*CRORE * discount_factor(5.0)
    expected_k = np.sqrt((RHO_BA * (s1 + s2))**2 + (1 - RHO_BA**2) * (s1**2 + s2**2))
    assert out["K_reduced"] == pytest.approx(expected_k, rel=1e-9)
    assert out["scva"].loc["CP1", "SCVA_cr"] == pytest.approx(s1 / CRORE, rel=1e-9)
    assert out["K_BA_CVA"] == pytest.approx(DS_BA_CVA * expected_k, rel=1e-9)
    assert DS_BA_CVA == 0.65                                 # MAR50.14


def test_ba_cva_capital_is_non_negative_on_empty_input() -> None:
    per_cp = pd.DataFrame(columns=["name", "sector", "rating"])
    out = ba_cva_reduced(per_cp, {})
    assert out["K_reduced"] == 0
    assert out["K_BA_CVA"] == 0


def test_ba_cva_single_counterparty_simplifies_to_rw_times_inner() -> None:
    """With one CP, K_reduced should simplify: inside sqrt we get (rho*S)^2 + (1-rho^2)*S^2 = S^2, so K = S.
    Capital = DS * K_reduced = 0.65 * S."""
    per_cp = pd.DataFrame({"name": ["Solo"], "sector": ["large corporate"], "rating": ["A"]},
                          index=pd.Index(["X"], name="cp_id"))
    ns_map = {"X": [{"M": 4.0, "EAD": 50 * CRORE}]}
    out = ba_cva_reduced(per_cp, ns_map)
    s = (1/ALPHA) * 0.03 * 4.0 * 50 * CRORE * discount_factor(4.0)
    assert out["K_reduced"] == pytest.approx(s, rel=1e-9)
    assert out["K_BA_CVA"] == pytest.approx(DS_BA_CVA * s, rel=1e-9)


# ---------------------------------------------------------- SA-CVA
def _toy_ir_delta() -> pd.DataFrame:
    """One CP with a modest positive delta at 5y, zero elsewhere - like a pay-fixed book."""
    return pd.DataFrame({"1y": [100.0], "2y": [200.0], "5y": [500.0], "10y": [100.0],
                         "parallel": [900.0], "sum_buckets": [900.0]},
                        index=pd.Index(["CP1"], name="cp_id"))


def test_sacva_ir_capital_is_non_negative_and_grows_with_sensitivity() -> None:
    small = _toy_ir_delta()
    big = small * 2.0
    big[["1y", "2y", "5y", "10y"]] = small[["1y", "2y", "5y", "10y"]] * 2.0
    out_s = sacva_ir_capital(small)
    out_b = sacva_ir_capital(big)
    assert out_s["K_IR"] >= 0
    assert out_b["K_IR"] >= out_s["K_IR"]


def test_sacva_fx_capital_scales_linearly_with_sensitivity() -> None:
    s1 = pd.Series({"CP1": 50_000.0})                 # 50,000 rupees per 1% move
    s2 = pd.Series({"CP1": 100_000.0})
    k1 = sacva_fx_capital(s1)["K_FX"]
    k2 = sacva_fx_capital(s2)["K_FX"]
    assert k2 == pytest.approx(2 * k1, rel=1e-9)


def test_sacva_cs_capital_single_cp_equals_single_bucket() -> None:
    """With one CP, K_CS reduces to that bucket's K_b (the gamma matrix is just [1])."""
    credit = pd.DataFrame({"0.5y": [10.0], "1y": [20.0], "3y": [40.0],
                           "5y": [60.0], "10y": [30.0]},
                          index=pd.Index(["CP1"], name="cp_id"))
    per_cp = pd.DataFrame({"name": ["X"], "sector": ["large corporate"], "rating": ["A"]},
                          index=pd.Index(["CP1"], name="cp_id"))
    out = sacva_cs_capital(credit, per_cp)
    assert out["K_CS"] == pytest.approx(out["K_per_cp"]["CP1"], rel=1e-9)
    assert out["K_CS"] > 0


def test_cs01_and_cva_rank_identically_when_spread_and_maturity_match() -> None:
    """For CPs with the SAME spread, CS01 and CVA rank the same because CS01 = d(CVA)/d(lambda).

    If two CPs have the same lambda, PD buckets are identical and CVA is proportional to
    sum(EE_disc * PD). CS01 bumps lambda uniformly, so the ratio CS01/CVA is the same across
    them, and the ranking by CVA = ranking by CS01. The test builds two toy EE profiles with
    the same spread and verifies the ordering lines up.
    """
    from src.cva import cs01, cva_independent, hazard_rate
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    ee_a = np.array([0.0, 10.0, 20.0, 30.0, 20.0, 10.0])       # higher EE profile
    ee_b = np.array([0.0,  5.0, 10.0, 15.0, 10.0,  5.0])       # exactly half of a
    spread = 0.025
    lgd = 0.6
    lam = hazard_rate(spread, lgd)
    cva_a = cva_independent(ee_a, times, lam, lgd)
    cva_b = cva_independent(ee_b, times, lam, lgd)
    cs01_a = cs01(ee_a, times, spread, lgd)
    cs01_b = cs01(ee_b, times, spread, lgd)
    # a beats b on CVA iff a beats b on CS01.
    assert (cva_a > cva_b) == (cs01_a > cs01_b)
    # Same ratio (exact, because ee_b = 0.5 * ee_a).
    assert cva_a / cva_b == pytest.approx(cs01_a / cs01_b, rel=1e-9)


def test_per_cp_hedge_table_has_all_expected_columns() -> None:
    """per_cp_hedge_table joins CSA kind, SCVA and the CS01/CVA ratio onto the per_cp frame."""
    from src.cva_capital import per_cp_hedge_table
    per_cp = pd.DataFrame({"name": ["A", "B"], "sector": ["bank", "large corporate"],
                            "rating": ["AAA", "BBB"], "cva_cr": [0.1, 0.5],
                            "cs01_rupees_per_bp": [1_000.0, 2_000.0], "saccr_ead_cr": [10.0, 30.0]},
                           index=pd.Index(["X", "Y"], name="cp_id"))
    ba = {"scva": pd.DataFrame({"SCVA_cr": [0.2, 1.0]}, index=pd.Index(["X", "Y"], name="cp_id"))}
    csas = pd.DataFrame({"cp_id": ["X", "Y"], "kind": ["zero_threshold", "none"]})
    out = per_cp_hedge_table(per_cp, ba, csas)
    assert set(out.columns) == {"name", "sector", "rating", "csa_kind", "cva_cr",
                                 "cs01_rupees_per_bp", "CS01_over_CVA", "SCVA_cr", "saccr_ead_cr"}
    # Y has higher CVA so it sorts first.
    assert out.index[0] == "Y"


def test_swap_notional_to_offset_delta_matches_annuity_formula_within_1pct() -> None:
    """Independent annuity calc: for 10y semi-annual at flat 7% CC, tau*sum(DF) ~ 7.07.

    Then N = delta / (1e-4 * 7.07) for any delta. Check direction = pay-fixed when delta > 0.
    """
    from src.cva_capital import swap_notional_to_offset_delta
    import numpy as _np
    maturity = 10.0
    freq = 2
    pay_times = (1 / freq) * _np.arange(1, int(maturity * freq) + 1)
    dfs = _np.exp(-0.07 * pay_times)
    tau = 1.0 / freq
    expected_annuity = tau * float(dfs.sum())      # independent of the function under test
    assert 6.5 < expected_annuity < 7.5            # sanity: 10y annuity at 7% is ~7

    delta = 0.0333 * CRORE                          # typical top-bucket delta in rupees/bp
    hs = swap_notional_to_offset_delta(delta, par_rate=0.07, maturity=maturity,
                                        discount_factors=dfs, freq=freq)
    expected_notional = delta / (1e-4 * expected_annuity)
    assert hs["notional"] == pytest.approx(expected_notional, rel=1e-9)
    assert hs["annuity_per_unit"] == pytest.approx(expected_annuity, rel=1e-12)
    assert hs["direction"] == "pay-fixed"          # positive IR delta -> pay-fixed hedge

    # And sign flips for a negative delta.
    hs_neg = swap_notional_to_offset_delta(-delta, par_rate=0.07, maturity=maturity,
                                             discount_factors=dfs, freq=freq)
    assert hs_neg["direction"] == "receive-fixed"
    assert hs_neg["notional"] < 0

    # Ballpark check: 0.0333 cr/bp with 7y annuity -> ~47 cr notional, not 420 cr.
    assert 40 * CRORE < abs(hs["notional"]) < 55 * CRORE


def test_hedge_swap_cuts_the_top_ir_bucket_pnl_delta_by_over_90pct() -> None:
    """Net P&L sensitivity to a 10y 1 bp shift: CVA_delta - hedge_PV_delta ~ 0.

    The hedge is a REAL swap sitting ALONGSIDE the book (not inside the netting set), so its
    P&L delta is analytic: N * annuity * 1 bp for a pay-fixed swap. By construction the sizing
    formula sets N * annuity * 1e-4 = CVA_delta, so the net P&L sensitivity (CVA_delta - hedge
    P&L) should be exactly 0 (modulo floating-point). This locks in both the sizing math and
    the direction convention.
    """
    from dataclasses import replace
    import numpy as np
    from src.config import SimulationConfig
    from src.cva_capital import swap_notional_to_offset_delta
    from src.rate_model import build_rate_model
    from src.sensitivities import draw_common_shocks, ir_delta_per_tenor

    cfg = SimulationConfig(n_paths=400, seed=7, horizon=10.0, rate_model="hull_white")

    cps = {"X": {"name": "X", "sector": "large corporate", "rating": "BBB",
                  "trades": {"T1": {"type": "IRS", "notional": 100 * CRORE, "fixed_rate": 0.070,
                                     "maturity": 10.0, "pay_fixed": True, "freq": 2}},
                  "csa": {"kind": "none", "threshold": 1e15, "mta": 1e15, "mpor_days": 10},
                  "spread": 0.025, "lgd": 0.6, "recovery": 0.4}}
    draws = draw_common_shocks(cfg)
    base = ir_delta_per_tenor(cps, cfg, draws)
    delta_top = float(base.loc["X", "10y"])
    assert delta_top > 0                            # pay-fixed 10y -> positive CVA delta

    model = build_rate_model(cfg)
    pay_times = 0.5 * np.arange(1, 21)
    dfs = np.array([float(model.zcb(model.r0, 0.0, t)) for t in pay_times])
    hs = swap_notional_to_offset_delta(delta_top, par_rate=model.par_rate(10.0, 2),
                                         maturity=10.0, discount_factors=dfs, freq=2)
    assert hs["direction"] == "pay-fixed"

    # Hedge P&L for a 1 bp 10y par rise: pay-fixed swap of notional N receives floating
    # that rose by ~1 bp (via the 10y rate as a proxy), so PV gains +N * annuity * 1e-4.
    hedge_pv_delta = abs(hs["notional"]) * hs["annuity_per_unit"] * 1e-4

    # Net P&L sensitivity = CVA_delta (a loss) - hedge_PV_delta (a gain) -> should be ~0.
    net = delta_top - hedge_pv_delta
    reduction = 1.0 - abs(net) / abs(delta_top)
    assert reduction > 0.90, (f"net P&L sensitivity {net:+.1f} rupees/bp vs delta "
                              f"{delta_top:+.1f}; reduction {reduction:.1%}")


def test_sa_cva_combines_three_risk_classes_non_negatively() -> None:
    ir = _toy_ir_delta()
    fx = pd.Series({"CP1": 1_000.0})
    credit = pd.DataFrame({"0.5y": [50.0], "1y": [50.0], "3y": [50.0],
                           "5y": [50.0], "10y": [50.0]},
                          index=pd.Index(["CP1"], name="cp_id"))
    per_cp = pd.DataFrame({"name": ["X"], "sector": ["large corporate"], "rating": ["BBB"]},
                          index=pd.Index(["CP1"], name="cp_id"))
    out = sa_cva_capital(ir, fx, credit, per_cp)
    assert out["K_CVA"] >= 0
    assert out["K_CVA"] == pytest.approx(
        out["m_cva"] * np.sqrt(out["ir_detail"]["K_IR"]**2 + out["fx_detail"]["K_FX"]**2
                                + out["cs_detail"]["K_CS"]**2),
        rel=1e-9)
