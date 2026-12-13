"""Tests for src/saccr.py (Basel CRE52 SA-CCR)."""
import math

import numpy as np
import pytest

from src import config
from src.config import CRORE
from src.saccr import (imm_style_ead, ir_bucket, ir_effective_notional, maturity_factor, multiplier,
                       replacement_cost, saccr_ead, saccr_netting_set, saccr_report, saccr_trade_table,
                       supervisory_delta, supervisory_duration)

TRADES = config.TRADES
TH, MTA = config.CSA["threshold"], config.CSA["mta"]
KW = dict(threshold=TH, mta=MTA, mpor_bd=10)
V_TODAY = -0.6943 * CRORE


def flipped(trades: dict) -> dict:
    """Same trades with every direction reversed."""
    return {k: ({**t, "pay_fixed": not t["pay_fixed"]} if t["type"] == "IRS" else {**t, "buy_usd": not t["buy_usd"]})
            for k, t in trades.items()}


# ----------------------------------------------------------------------- building blocks
def test_supervisory_duration_positive_and_grows_with_maturity():
    sd = supervisory_duration(0.0, np.array([0.5, 1, 3, 5, 10]))
    assert np.all(sd > 0) and np.all(np.diff(sd) > 0)
    assert supervisory_duration(0, 5) == pytest.approx((math.exp(-0.05 * 0.04) - math.exp(-0.25)) / 0.05)   # S floored at 10/250
    assert supervisory_duration(0, 5) < 5                       # discounting makes it shorter than the maturity


def test_supervisory_duration_floors_start_and_end_at_10_business_days():
    assert supervisory_duration(0.0, 5.0) == pytest.approx(supervisory_duration(0.04, 5.0))   # S = 0 -> 0.04
    assert supervisory_duration(0.01, 5.0) == pytest.approx(supervisory_duration(0.04, 5.0))
    assert supervisory_duration(0.0, 0.01) == pytest.approx(0.0)                               # E floored: S = E
    assert supervisory_duration(0.0, 0.5) > supervisory_duration(0.0, 0.1) > 0


def test_supervisory_delta_signs():
    assert [supervisory_delta(TRADES[k]) for k in TRADES] == [1, -1, 1, 1, -1]


def test_maturity_factor():
    assert maturity_factor(5.0, margined=True, mpor_bd=10) == pytest.approx(1.5 * math.sqrt(10 / 250))   # 0.3
    assert maturity_factor(0.5, margined=False) == pytest.approx(math.sqrt(0.5))
    assert maturity_factor(3.0, margined=False) == 1.0           # capped at one year
    assert maturity_factor(0.001, margined=False) == pytest.approx(math.sqrt(10 / 250))   # 10-day floor


def test_ir_bucket_edges():
    assert [ir_bucket(m) for m in (0.5, 1.0, 3.0, 5.0, 5.01, 10.0)] == [1, 2, 2, 2, 3, 3]


def test_ir_effective_notional_formula_and_offset():
    assert ir_effective_notional(0, 100, 0) == pytest.approx(100)
    assert ir_effective_notional(100, 0, 100) == pytest.approx(math.sqrt(2e4 + 0.6 * 1e4))
    assert ir_effective_notional(100, -100, 0) == pytest.approx(math.sqrt(2e4 - 1.4e4))   # partial offset across buckets


def test_replacement_cost():
    assert replacement_cost(-5.0, 0.0, margined=False) == 0.0
    assert replacement_cost(7.0, 2.0, margined=False) == 5.0
    assert replacement_cost(-5.0, 0.0, margined=True, threshold=5.0, mta=1.0, nica=0.0) == 6.0   # TH + MTA floor
    assert replacement_cost(-5.0, 0.0, margined=True, threshold=5.0, mta=1.0, nica=2.0) == 4.0
    assert replacement_cost(20.0, 0.0, margined=True, threshold=5.0, mta=1.0) == 20.0


def test_multiplier_is_one_when_in_the_money_and_between_floor_and_one_otherwise():
    for v in (0.0, 1.0, 50.0):
        assert multiplier(v, 10.0) == 1.0
    for v in (-0.1, -5.0, -30.0, -1000.0):
        m = multiplier(v, 10.0)
        assert 0.05 <= m < 1.0
    assert multiplier(-5.0, 10.0) > multiplier(-30.0, 10.0)      # deeper out of the money: bigger cushion
    assert multiplier(-5.0, 10.0) == pytest.approx(0.05 + 0.95 * math.exp(-5 / 19))
    assert multiplier(-5.0, 0.0) == 0.05 and multiplier(5.0, 0.0) == 1.0


# ------------------------------------------------------------------------ netting set
def test_flipping_every_direction_leaves_add_on_unchanged():
    for margined in (False, True):
        a = saccr_netting_set(TRADES, V_TODAY, margined, **KW)
        b = saccr_netting_set(flipped(TRADES), V_TODAY, margined, **KW)
        assert a["addon"] == pytest.approx(b["addon"], rel=1e-12)
        assert a["addon_ir"] == pytest.approx(b["addon_ir"]) and a["addon_fx"] == pytest.approx(b["addon_fx"])
        assert a["D2"] == pytest.approx(-b["D2"]) and a["fx_sum"] == pytest.approx(-b["fx_sum"])


def test_margined_ead_never_exceeds_unmargined_ead():
    for v in (-50 * CRORE, V_TODAY, 0.0, 2 * CRORE, 10 * CRORE, 200 * CRORE):
        for c in (0.0, 3 * CRORE):
            m = saccr_ead(TRADES, v, True, C=c, **KW)
            u = saccr_ead(TRADES, v, False, C=c, **KW)
            assert m <= u + 1e-6
    for k in TRADES:                                              # also trade by trade
        sub = {k: TRADES[k]}
        assert saccr_ead(sub, 0.0, True, **KW) <= saccr_ead(sub, 0.0, False, **KW) + 1e-6


def test_ead_non_negative_and_zero_trades_gives_zero():
    for margined in (False, True):
        assert saccr_ead({}, 0.0, margined, **KW) == 0.0
        assert saccr_netting_set({}, 0.0, margined, **KW)["ead"] == 0.0
        assert saccr_ead(TRADES, V_TODAY, margined, **KW) > 0
    for v in (-1e12, V_TODAY, 0.0, 1e12):
        assert saccr_ead(TRADES, v, True, **KW) >= 0 and saccr_ead(TRADES, v, False, **KW) >= 0


def test_hand_calculated_t1_alone():
    """T1: pay-fixed 100 cr, 5y. V = +0.5 cr (in the money), C = 0, NICA = 0."""
    t1 = {"T1": TRADES["T1"]}
    V = 0.5 * CRORE
    sd = (math.exp(-0.002) - math.exp(-0.25)) / 0.05            # 4.38402 (start floored at 10 days = 0.04y)
    notional = 100 * CRORE
    # --- unmargined: MF = sqrt(min(5, 1)) = 1; D = +1 x 100 cr x 4.42398 x 1, all in bucket 2 (1-5y)
    d_unm = notional * sd
    addon_unm = 0.005 * d_unm                                    # EN = |D2| -> 2.21199 cr
    ead_unm = 1.4 * (V + 1.0 * addon_unm)                        # RC = V = 0.5; V - C > 0 -> multiplier 1
    assert addon_unm / CRORE == pytest.approx(2.19201, abs=1e-5)
    assert ead_unm / CRORE == pytest.approx(3.76881, abs=1e-5)
    res = saccr_netting_set(t1, V, margined=False, **KW)
    assert res["D2"] == pytest.approx(d_unm) and res["D1"] == res["D3"] == 0 and res["multiplier"] == 1.0
    assert res["rc"] == pytest.approx(V) and res["ead"] == pytest.approx(ead_unm)
    assert saccr_ead(t1, V, False, **KW) == pytest.approx(ead_unm)
    # --- margined: MF = 1.5 x sqrt(10/250) = 0.3; add-on = 0.3 x 2.19201 = 0.65760 cr; RC = max(0.5, 5 + 1, 0) = 6
    addon_m = 0.3 * addon_unm
    ead_m_raw = 1.4 * (6 * CRORE + addon_m)                      # 9.3206 cr ...
    res_m = saccr_netting_set(t1, V, margined=True, **KW)
    assert res_m["addon"] == pytest.approx(addon_m) and res_m["rc"] == pytest.approx(6 * CRORE)
    assert res_m["ead"] / CRORE == pytest.approx(9.32064, abs=1e-5) and res_m["ead"] == pytest.approx(ead_m_raw)
    assert saccr_ead(t1, V, True, **KW) == pytest.approx(ead_unm)   # ... capped at the unmargined 3.769 cr


def test_fx_hedging_set_offsets_fully():
    buy_sell = {k: TRADES[k] for k in ("T4", "T5")}
    res = saccr_netting_set(buy_sell, 0.0, False, **KW)
    assert res["fx_sum"] == pytest.approx((85.0 - 42.5) * CRORE)    # +USD 10mn x 85 and -USD 5mn x 85
    assert res["addon_fx"] == pytest.approx(0.04 * 42.5 * CRORE) and res["addon_ir"] == 0.0


def test_trade_table_contents():
    t = saccr_trade_table()
    assert list(t["trade_id"]) == list(TRADES) and list(t["delta"]) == [1, -1, 1, 1, -1]
    assert list(t["bucket"].iloc[:3]) == [2, 2, 3]
    assert np.allclose(t["mf_margined"], 0.3) and np.allclose(t["mf_unmargined"], 1.0)
    assert t.loc[3, "adj_notional"] == pytest.approx(10e6 * config.SPOT_USDINR)   # USD leg at spot


def test_imm_style_ead():
    assert imm_style_ead(1.0 * CRORE) == pytest.approx(1.4 * CRORE) and imm_style_ead(0.0) == 0.0


def test_report_is_consistent_with_functions():
    trade_table, summary = saccr_report(V=V_TODAY)
    assert list(summary.columns) == ["Unmargined", "Margined"]
    assert summary.loc["EAD (margined capped at unmargined)", "Margined"] == pytest.approx(
        saccr_ead(TRADES, V_TODAY, True, **KW) / CRORE)
    assert summary.loc["EAD (margined capped at unmargined)", "Unmargined"] == pytest.approx(
        saccr_ead(TRADES, V_TODAY, False, **KW) / CRORE)
    assert summary.loc["RC", "Margined"] == pytest.approx(6.0)          # threshold + MTA
    assert summary.loc["RC", "Unmargined"] == 0.0
    assert summary.loc["Multiplier", "Unmargined"] > summary.loc["Multiplier", "Margined"]
    assert summary.loc["EAD before cap = 1.4 x (RC + PFE)", "Margined"] > summary.loc["EAD before cap = 1.4 x (RC + PFE)", "Unmargined"]
    assert len(trade_table) == 5
