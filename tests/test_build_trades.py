"""Tests for the par-rate / book-scenario helpers in src/revalue.py."""
from dataclasses import replace

import numpy as np
import pytest

from src import config
from src.config import SimulationConfig
from src.pricing import price_swap
from src.revalue import build_trades, par_rate_vasicek, price_portfolio_vasicek, swap_values_on_grid
from src.simulate import vasicek_zcb

CFG = SimulationConfig()
PARAMS = (CFG.a, CFG.b, CFG.sigma)


# ------------------------------------------------------------ par_rate_vasicek
def test_par_rate_vasicek_matches_flat_curve_when_r0_equals_b_and_sigma_is_zero():
    """With sigma = 0 and r0 = b, Vasicek bond prices equal flat-curve exp(-r0 * t), so par matches the flat-curve par."""
    cfg = replace(CFG, sigma=0.0, r0=0.06, b=0.06)
    flat = price_swap(100 * config.CRORE, 0.06, 5.0, pay_fixed=True, freq=2, r=0.06)
    assert par_rate_vasicek(5.0, cfg) == pytest.approx(flat["par_rate"], rel=1e-10)


def test_par_rate_vasicek_grows_with_maturity_when_r0_below_b():
    """When r0 < b, the forward curve rises, so longer-dated par rates are higher."""
    cfg = replace(CFG, r0=0.05, b=0.07)
    assert par_rate_vasicek(1.0, cfg) < par_rate_vasicek(5.0, cfg) < par_rate_vasicek(10.0, cfg)


def test_swap_at_par_rate_vasicek_is_zero_today():
    """A swap struck at today's Vasicek par rate is worth 0 today on every path."""
    cfg = replace(CFG, r0=0.055, b=0.058, sigma=0.012, a=0.3)
    par = par_rate_vasicek(5.0, cfg)
    trade = {"type": "IRS", "notional": 100 * config.CRORE, "fixed_rate": par, "maturity": 5.0,
             "pay_fixed": True, "freq": 2}
    times = np.arange(0, 121) / 12
    rates = np.full((1, 121), cfg.r0)
    v = swap_values_on_grid(trade, times, rates, *(cfg.a, cfg.b, cfg.sigma))
    assert abs(v[0, 0]) < 1.0                                   # < 1 rupee on 100 cr


# -------------------------------------------------------------- build_trades
def test_build_trades_legacy_keeps_original_fixed_rates():
    trades = build_trades("legacy_7pct_book", CFG)
    assert trades["T1"]["fixed_rate"] == pytest.approx(0.070)
    assert trades["T2"]["fixed_rate"] == pytest.approx(0.072)
    assert trades["T3"]["fixed_rate"] == pytest.approx(0.073)
    assert set(trades.keys()) == set(config.TRADES.keys())


def test_build_trades_at_market_sets_fixed_rates_to_par_plus_spread():
    cfg = replace(CFG, r0=0.055, b=0.058)
    trades = build_trades("at_market", cfg)
    for tid, spread in config.SPREAD_OVER_PAR.items():
        par = par_rate_vasicek(trades[tid]["maturity"], cfg)
        assert trades[tid]["fixed_rate"] == pytest.approx(round(par + spread, 6))


def test_build_trades_at_market_portfolio_v_today_is_small():
    """An at_market book is worth close to 0 today: each swap's spread over par times its DV01."""
    cfg = replace(CFG, r0=0.055, b=0.058, sigma=0.012, a=0.3)
    original = config.TRADES
    try:
        config.TRADES = build_trades("at_market", cfg)
        V_cr = float(price_portfolio_vasicek(cfg).iloc[-1]["vasicek_cr"])
    finally:
        config.TRADES = original
    assert abs(V_cr) < 2.0                                       # within ~2 cr on 227 cr of swap notional


def test_build_trades_updates_fx_strikes_to_model_implied_fair_forward():
    """FX strike = S * P_usd(0, T) / P_inr(0, T) using the active rate model's INR bond price.

    Under Vasicek the INR bond price is Vasicek's closed form; under HW it equals the market curve.
    The old assertion used a FLAT INR rate (fair_forward) which only matches Vasicek when
    sigma -> 0 and a -> 0 -- it broke the HW FX pricing by ~0.3 cr per trade.
    """
    import math
    from src.rate_model import build_rate_model
    cfg = replace(CFG, spot=92.0, r0=0.056, r_usd=0.045, rate_model="vasicek")
    model = build_rate_model(cfg)
    for scenario in ("at_market", "legacy_7pct_book"):
        trades = build_trades(scenario, cfg)
        for tid, T in (("T4", 1.0), ("T5", 2.0)):
            p_inr = float(model.zcb(model.r0, 0.0, T))
            expected = round(92.0 * math.exp(-0.045 * T) / p_inr, 2)
            assert trades[tid]["strike"] == pytest.approx(expected)


def test_build_trades_unknown_scenario_raises():
    with pytest.raises(ValueError, match="Unknown book scenario"):
        build_trades("some-other-book", CFG)


def test_build_trades_does_not_mutate_config_trades():
    """build_trades returns copies; editing them must not change config.TRADES."""
    before = dict(config.TRADES["T1"])
    trades = build_trades("at_market", CFG)
    trades["T1"]["fixed_rate"] = 0.99
    assert config.TRADES["T1"]["fixed_rate"] == before["fixed_rate"]
