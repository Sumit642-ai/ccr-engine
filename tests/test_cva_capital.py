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
