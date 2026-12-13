"""Tests for src/pricing.py and the config inputs."""
import math

import pytest

from src import config
from src.pricing import discount_factor, price_fx_forward, price_portfolio, price_swap

N = 100 * config.CRORE


def test_discount_factor():
    assert discount_factor(0.0, 0.07) == 1.0
    assert discount_factor(2.0, 0.05) == pytest.approx(math.exp(-0.1))


def test_swap_at_par_rate_is_worth_zero():
    par = price_swap(N, 0.07, 5, True)["par_rate"]
    res = price_swap(N, par, 5, True)
    assert abs(res["value"]) < 1.0  # less than one rupee on 100 crore
    assert res["fixed_leg_pv"] == pytest.approx(res["float_leg_pv"])


def test_pay_and_receive_fixed_are_opposites():
    pay = price_swap(N, 0.07, 5, True)["value"]
    rec = price_swap(N, 0.07, 5, False)["value"]
    assert pay == pytest.approx(-rec)


def test_fx_forward_at_fair_forward_is_about_zero():
    s, t = config.SPOT_USDINR, 1.0
    k = s * math.exp((config.R_INR - config.R_USD) * t)  # unrounded fair forward
    v = price_fx_forward(10e6, k, s, t, config.R_INR, config.R_USD, True)
    assert abs(v) < 1e-3
    # config strike is rounded to 2 dp, so value is tiny relative to a 10 mn USD (~850 cr) notional
    v_cfg = price_fx_forward(10e6, config.TRADES["T4"]["strike"], s, t, config.R_INR, config.R_USD, True)
    assert abs(v_cfg) / config.CRORE < 0.01


def test_fx_forward_buy_sell_opposite():
    a = price_fx_forward(10e6, 86.0, 85.0, 1.0, 0.07, 0.045, True)
    b = price_fx_forward(10e6, 86.0, 85.0, 1.0, 0.07, 0.045, False)
    assert a == pytest.approx(-b)


def test_t1_value_about_half_a_crore():
    t = config.TRADES["T1"]
    v = price_swap(t["notional"], t["fixed_rate"], t["maturity"], t["pay_fixed"])["value"]
    assert v / config.CRORE == pytest.approx(0.51, abs=0.02)


def test_config_strikes_are_fair_forwards_2dp():
    assert config.TRADES["T4"]["strike"] == 87.15
    assert config.TRADES["T5"]["strike"] == 89.36


def test_portfolio_total_is_sum_of_trades():
    df = price_portfolio()
    assert len(df) == 6
    assert df.iloc[-1]["value_cr"] == pytest.approx(df.iloc[:-1]["value_cr"].sum())
