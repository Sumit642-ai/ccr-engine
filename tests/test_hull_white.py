"""Tests for the Hull-White 1-factor model and the end-to-end HW pipeline."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src import config
from src.config import MPOR_YEARS, SimulationConfig
from src.curve import MarketCurve
from src.hull_white import HullWhite
from src.rate_model import HullWhiteModel, build_rate_model
from src.revalue import build_trades, revalue_portfolio, swap_values_on_grid
from src.simulate import correlated_normals, simulate_all


TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
YIELDS = np.array([5.60, 5.70, 5.80, 5.95, 6.05, 6.20, 6.30, 6.40]) / 100.0

CURVE = MarketCurve(TENORS, YIELDS, method="nss")
HW = HullWhite(a=0.35, sigma=0.01, curve=CURVE)
CFG_HW = SimulationConfig(n_paths=2000, horizon=5.0, seed=11, rate_model="hull_white")


# ------------------------------------------------------------- model P(0, T) = market P
def test_model_zcb_matches_market_curve_at_t0():
    """P^HW(0, T) with r(0) = f_M(0, 0) must equal P_M(0, T) to roundoff."""
    r0 = float(CURVE.forward(0.0))
    for T in [0.1, 0.5, 1.0, 3.0, 7.0, 10.0]:
        P_hw = float(HW.zcb(0.0, T, r0))
        P_mkt = float(CURVE.P(T))
        assert P_hw == pytest.approx(P_mkt, rel=1e-10, abs=1e-12)


# ----------------------------------------------------------- OU moments of x(t)
def test_ou_mean_and_variance_match_formulas():
    """x(t) is OU with mean 0 and var sigma^2 (1 - exp(-2 a t)) / (2 a)."""
    times = np.linspace(0, 3.0, 13)
    z = np.random.default_rng(0).standard_normal((60_000, len(times) - 1))
    _, x = HW.simulate(times, z)
    # mean ~ 0 at every date
    assert np.allclose(x.mean(axis=0), 0.0, atol=2e-4)
    # variance matches closed-form
    expected_var = HW.sigma ** 2 * (1 - np.exp(-2 * HW.a * times)) / (2 * HW.a)
    assert np.allclose(x.var(axis=0), expected_var, rtol=5e-2, atol=1e-7)


def test_sigma_zero_collapses_to_forward_curve():
    """With sigma = 0 the short rate equals f_M(0, t) on every path."""
    hw0 = HullWhite(a=0.35, sigma=0.0, curve=CURVE)
    times = np.linspace(0, 5.0, 21)
    z = np.random.default_rng(1).standard_normal((100, len(times) - 1))
    rates, _ = hw0.simulate(times, z)
    expected = CURVE.forward(times)
    for k, t in enumerate(times):
        assert np.allclose(rates[:, k], expected[k], atol=1e-12)


# ----------------------------------------------------------- at-par swap worth 0 under HW
def test_at_par_swap_is_zero_today_under_hull_white(monkeypatch):
    """A new swap at the HW par rate (which equals the market par rate) is worth exactly 0 at t=0."""
    monkeypatch.setenv("CCR_ALLOW_DEMO_CURVE", "1")
    cfg = replace(CFG_HW, n_paths=1, horizon=5.0)
    model = build_rate_model(cfg)
    par = model.par_rate(5.0, freq=2)
    trade = {"type": "IRS", "notional": 100e7, "fixed_rate": par, "maturity": 5.0,
             "pay_fixed": True, "freq": 2}
    n_steps = cfg.n_steps
    times = np.arange(n_steps + 1) * cfg.dt
    rates = np.full((1, n_steps + 1), model.r0)
    v = swap_values_on_grid(trade, times, rates, model=model)
    assert v[0, 0] == pytest.approx(0.0, abs=1.0)                  # rupees


# ---------------------------------------------------------------- martingale test
def test_martingale_check_discounted_bond_is_constant_in_mean(monkeypatch):
    """Under HW, E[D(0, T)] should equal the market P_M(0, T) (curve-fit martingale check).

    Tolerance = 4 x the MC standard error of the sample mean, which is tight (4-sigma passes
    99.99% of the time under the null) and shrinks as sqrt(n_paths), unlike a fixed % tolerance
    which was both loose on this many paths and still seed-fragile.

    We compare against the SAME curve the HW model was fitted to inside simulate_all; otherwise
    the gap is model-vs-market, not Monte-Carlo noise.
    """
    monkeypatch.setenv("CCR_ALLOW_DEMO_CURVE", "1")
    cfg = replace(CFG_HW, n_paths=40_000, horizon=3.0, seed=7)
    sim = simulate_all(cfg, mpor=0.0)
    times, rates = sim["time"], sim["rates"]
    # Trapezoid-integrate r to get the stochastic discount
    area = 0.5 * (rates[:, :-1] + rates[:, 1:]) * np.diff(times)
    integral = np.concatenate([np.zeros((rates.shape[0], 1)), np.cumsum(area, axis=1)], axis=1)
    D = np.exp(-integral)
    T_idx = -1
    mean_D = float(D[:, T_idx].mean())
    model = build_rate_model(cfg)                                    # exactly what the sim used
    expected = float(model.hw.curve.P(times[T_idx]))
    se = float(D[:, T_idx].std(ddof=1) / np.sqrt(cfg.n_paths))
    assert abs(mean_D - expected) < 4.0 * se                        # 4 x MC standard error


# ----------------------------------------------------- end-to-end pipeline runs under HW
def test_simulate_all_and_revalue_run_under_hull_white(monkeypatch):
    monkeypatch.setenv("CCR_ALLOW_DEMO_CURVE", "1")
    cfg = replace(CFG_HW, n_paths=1000, horizon=10.0)              # full horizon for T3's 10y maturity
    trades = build_trades("at_market", cfg)
    original = config.TRADES
    config.TRADES = trades
    try:
        sim = simulate_all(cfg, mpor=MPOR_YEARS)
        assert sim["rate_model"] == "hull_white"
        values, ids = revalue_portfolio(sim, cfg)
        assert values.shape[0] == cfg.n_paths
        # Residual V today is driven by SPREAD_OVER_PAR, not by any curve mismatch; just under 1 cr.
        v_today = values[0, 0, :].sum()
        assert abs(v_today) < 1e7                                   # under 1 cr
    finally:
        config.TRADES = original


def test_build_rate_model_picks_hull_white(monkeypatch):
    monkeypatch.setenv("CCR_ALLOW_DEMO_CURVE", "1")
    cfg = replace(CFG_HW, rate_model="hull_white")
    model = build_rate_model(cfg)
    assert isinstance(model, HullWhiteModel)
    assert model.name == "hull_white"


def test_build_rate_model_picks_vasicek_by_default():
    cfg = SimulationConfig(n_paths=10)
    model = build_rate_model(cfg)
    assert model.name == "vasicek"


# --------------------- invariant: at_market swap PV = -N * spread * A (pay-fixed sign)
@pytest.mark.parametrize("model_name", ["vasicek", "hull_white"])
def test_at_market_swap_pv_equals_spread_times_annuity(monkeypatch, model_name):
    """For every at_market swap: PV(t=0) = N * A * (spread if receive-fixed else -spread).

    A = tau * sum_i P(0, t_i) is the model's fixed-leg annuity; spread = SPREAD_OVER_PAR[tid].
    This holds exactly because the par rate and the pricing both use the same model bond prices.
    Tolerance: 1e-6 crore = ten paise.
    """
    monkeypatch.setenv("CCR_ALLOW_DEMO_CURVE", "1")
    cfg = replace(CFG_HW, n_paths=1, horizon=10.0, rate_model=model_name)
    trades = build_trades("at_market", cfg)
    model = build_rate_model(cfg)
    n_steps = cfg.n_steps
    times = np.arange(n_steps + 1) * cfg.dt
    rates = np.full((1, n_steps + 1), model.r0)

    for tid in config.SPREAD_OVER_PAR:
        trade = trades[tid]
        v = swap_values_on_grid(trade, times, rates, model=model)
        N, T, tau = trade["notional"], trade["maturity"], 1.0 / int(trade["freq"])
        n = int(round(T / tau))
        pay_times = tau * np.arange(1, n + 1)
        dfs = np.array([float(model.zcb(model.r0, 0.0, t)) for t in pay_times])
        annuity = tau * dfs.sum()
        # Use the ACTUAL applied spread = stored fixed rate - model par rate (build_trades rounds the
        # fixed rate to 6 dp, so a 1e-4 bp rounding on a 100 cr * 5y annuity moves PV by ~Rs 4k).
        applied_spread = trade["fixed_rate"] - model.par_rate(T)
        sign = 1.0 if not trade["pay_fixed"] else -1.0                   # receive-fixed is +, pay-fixed is -
        expected_cr = N * sign * applied_spread * annuity / 1e7
        actual_cr = float(v[0, 0]) / 1e7
        assert actual_cr == pytest.approx(expected_cr, abs=1e-6), (
            f"{tid} ({model_name}): PV={actual_cr:.6f} cr, expected={expected_cr:.6f} cr "
            f"(N*A*spread, pay-fixed sign)"
        )
