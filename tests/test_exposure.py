"""Tests for src/exposure.py (and the union-grid revaluation it relies on)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import config
from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.exposure import (collateral_balance, effective_ee, effective_epe, epe, exposure_cases,
                          exposure_collateralised, exposure_netted, exposure_no_netting, profile,
                          summary, values_on_main_and_lookback)
from src.revalue import revalue_portfolio, stochastic_discount, swap_values_on_grid
from src.simulate import simulate_all, vasicek_zcb

CFG = replace(SimulationConfig(), n_paths=3000)          # fewer paths: tests are about logic, not precision
H, MTA = config.CSA["threshold"], config.CSA["mta"]


@pytest.fixture(scope="module")
def sim() -> dict:
    return simulate_all(CFG, mpor=MPOR_YEARS)


@pytest.fixture(scope="module")
def values(sim) -> np.ndarray:
    return revalue_portfolio(sim, CFG)[0]


@pytest.fixture(scope="module")
def v_main_look(values, sim):
    return values_on_main_and_lookback(values, sim)


@pytest.fixture(scope="module")
def times(sim) -> np.ndarray:
    return sim["time"][sim["main_idx"]]


@pytest.fixture(scope="module")
def cases(v_main_look) -> dict:
    return exposure_cases(*v_main_look, H, MTA)


# ------------------------------------------------------------ union grid / revaluation on it
def test_values_on_main_and_lookback_shapes(v_main_look):
    v_main, v_look = v_main_look
    assert v_main.shape == v_look.shape == (3000, 121, 5)
    assert np.array_equal(v_main[:, 0], v_look[:, 0])          # at t=0 the lookback is t=0 itself


def test_union_grid_main_dates_match_main_only_grid(sim, v_main_look):
    """A swap's value on a monthly date depends only on monthly-date rates, so adding lookback dates must not change it."""
    trade = config.TRADES["T3"]
    on_union = v_main_look[0][:, :, 2]
    t_main, r_main = sim["time"][sim["main_idx"]], sim["rates"][:, sim["main_idx"]]
    on_main_only = swap_values_on_grid(trade, t_main, r_main, CFG.a, CFG.b, CFG.sigma)
    np.testing.assert_allclose(on_union, on_main_only, rtol=0, atol=0.01)


def test_swap_value_on_a_lookback_date_independent_check(sim, values):
    """T3 (pay 7.3%) on the lookback date just before t = 1y: fixed coupons from 1.0y on, floating coupon reset at 0.5y."""
    trade = config.TRADES["T3"]
    k = int(sim["lookback_idx"][12])                           # grid position of 1y - MPOR
    t, r = sim["time"][k], sim["rates"][:, k]
    assert t == pytest.approx(1 - MPOR_YEARS) and k not in sim["main_idx"]
    P = lambda T, rr=r, tt=t: vasicek_zcb(rr, tt, T, CFG.a, CFG.b, CFG.sigma)
    r_half = sim["rates"][:, int(sim["main_idx"][6])]          # rate at the 0.5y reset date
    libor = (1 / vasicek_zcb(r_half, 0.5, 1.0, CFG.a, CFG.b, CFG.sigma) - 1) / 0.5
    floating = trade["notional"] * ((1 + libor * 0.5) * P(1.0) - P(10.0))
    fixed = sum(trade["notional"] * 0.073 * 0.5 * P(0.5 * i) for i in range(2, 21))
    np.testing.assert_allclose(values[:, k, 2], floating - fixed, rtol=0, atol=0.05)


# ----------------------------------------------------------------- the exposure functions
def test_every_exposure_is_non_negative(cases):
    for name, e in cases.items():
        assert e.shape == (3000, 121), name
        assert np.all(e >= 0), name


def test_netted_ee_below_no_netting_ee_everywhere(cases):
    assert np.all(cases["Netted"].mean(axis=0) <= cases["No netting"].mean(axis=0) + 1e-6)


def test_pfe95_at_least_ee_everywhere(cases, times):
    for name, e in cases.items():
        p = profile(e, times)
        assert np.all(p["PFE95"] >= p["EE"] - 1e-6), name


def test_infinite_threshold_equals_netting_only(v_main_look):
    v_main, v_look = v_main_look
    e = exposure_cases(v_main, v_look, np.inf, MTA)
    np.testing.assert_array_equal(e["Netted + collateral"], e["Netted"])


def test_zero_threshold_zero_mta_zero_mpor_gives_zero_exposure(v_main_look):
    v_main, _ = v_main_look
    e = exposure_cases(v_main, v_main, 0.0, 0.0)              # lookback = same date, i.e. MPOR = 0
    assert e["Netted + collateral"].max() < 1e-6


def test_zero_threshold_with_mpor_leaves_gap_risk(v_main_look):
    v_main, v_look = v_main_look
    e = exposure_cases(v_main, v_look, 0.0, 0.0)["Netted + collateral"]
    assert e.mean(axis=0)[1:].max() > 0                        # collateral is 10 days stale
    assert e.mean() < exposure_netted(v_main).mean()          # yet far below the uncollateralised netted exposure


def test_collateral_balance_threshold_and_sign():
    v = np.array([[20.0, -20.0, 3.0, 5.0, -5.0]]) * CRORE      # five dates on one path, MTA 0
    c = collateral_balance(v, 5 * CRORE, 0.0)
    np.testing.assert_allclose(c[0] / CRORE, [15.0, -15.0, 0.0, 0.0, 0.0])   # bank's posted collateral is negative


def test_collateral_balance_mta_blocks_small_calls():
    v = np.array([[6.5, 6.9, 7.7, 7.5]]) * CRORE               # required: 1.5, 1.9, 2.7, 2.5 (H = 5)
    c = collateral_balance(v, 5 * CRORE, 1 * CRORE)
    np.testing.assert_allclose(c[0] / CRORE, [1.5, 1.5, 2.7, 2.7])   # moves of 0.4 and 0.2 are below MTA


def test_collateral_balance_independent_across_paths():
    v = np.array([[6.5, 6.9], [0.0, 0.0]]) * CRORE
    c = collateral_balance(v, 5 * CRORE, 1 * CRORE)
    assert c.shape == (2, 2) and np.all(c[1] == 0) and c[0, 1] == pytest.approx(1.5 * CRORE)


def test_exposure_functions_small_example():
    V = np.array([[[10.0, -4.0], [-3.0, -2.0]]])               # one path, two dates, two trades
    np.testing.assert_allclose(exposure_no_netting(V), [[10.0, 0.0]])
    np.testing.assert_allclose(exposure_netted(V), [[6.0, 0.0]])
    np.testing.assert_allclose(exposure_collateralised(np.array([[6.0, -5.0]]), np.array([[2.0, -1.0]])), [[4.0, 0.0]])
    # collateral the bank posted (negative) increases exposure
    np.testing.assert_allclose(exposure_collateralised(np.array([[3.0]]), np.array([[-2.0]])), [[5.0]])


# --------------------------------------------------------------- profile / EPE / summary
def test_profile_columns_and_values():
    E = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    D = np.full_like(E, 0.5)
    p = profile(E, np.array([0.0, 1.0]), D)
    assert list(p.columns) == ["time", "EE", "PFE95", "EE_disc"]
    np.testing.assert_allclose(p["EE"], [3.0, 4.0])
    np.testing.assert_allclose(p["EE_disc"], [1.5, 2.0])
    np.testing.assert_allclose(p["PFE95"], np.percentile(E, 95, axis=0))
    assert "EE_disc" not in profile(E, np.array([0.0, 1.0])).columns


def test_epe_and_effective_epe_small_example():
    times = np.array([0.0, 0.5, 1.0, 2.0])
    ee = np.array([1.0, 3.0, 2.0, 2.0])
    np.testing.assert_allclose(effective_ee(ee), [1.0, 3.0, 3.0, 3.0])
    assert epe(ee, times) == pytest.approx((1.0 + 1.25 + 2.0) / 2)             # trapezoids 1.0 + 1.25 + 2.0, over 2 years
    assert effective_epe(ee, times, 1.0) == pytest.approx((0.5 * 2.0 + 0.5 * 3.0))


def test_effective_ee_non_decreasing_over_first_year(cases, times):
    ee = profile(cases["Netted + collateral"], times)["EE"].to_numpy()
    eff = effective_ee(ee)[times <= 1.0 + 1e-9]
    assert np.all(np.diff(eff) >= 0)
    first_year = times <= 1.0 + 1e-9
    assert effective_epe(ee, times) >= epe(ee[first_year], times[first_year]) - 1e-6   # running max >= EE


def test_summary_table(cases, times, sim):
    disc = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    table = summary({k: profile(e, times, disc) for k, e in cases.items()})
    assert list(table.index) == ["No netting", "Netted", "Netted + collateral"]
    assert list(table.columns) == ["Peak EE", "Peak PFE95", "EPE (full horizon)", "Effective EPE (1y)"]
    assert (table >= 0).all().all()
    assert table.loc["Netted", "Peak EE"] <= table.loc["No netting", "Peak EE"]
    assert table.loc["Netted + collateral", "Peak PFE95"] <= table.loc["Netted", "Peak PFE95"] + 1e-9
    assert (table["Peak PFE95"] >= table["Peak EE"]).all()
