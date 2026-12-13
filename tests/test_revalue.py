"""Tests for src/revalue.py."""
import time
from dataclasses import replace

import numpy as np
import pytest

from src import config
from src.config import CRORE, SimulationConfig
from src.pricing import price_portfolio
from src.revalue import (fx_forward_values_on_grid, price_portfolio_vasicek, revalue_portfolio,
                         stochastic_discount, swap_values_on_grid)
from src.simulate import simulate_all, vasicek_zcb

CFG = SimulationConfig()
PARAMS = (CFG.a, CFG.b, CFG.sigma)
TRADE_IDS = list(config.TRADES)


def p0(T: float) -> float:
    """Vasicek bond price today, P(0, T)."""
    return float(vasicek_zcb(CFG.r0, 0.0, T, *PARAMS))


def value_today(trade: dict) -> float:
    """Independent t=0 price on the Vasicek curve (no grid code): fixed leg vs par floater, or FX formula."""
    if trade["type"] == "IRS":
        n = int(round(trade["maturity"] * trade["freq"]))
        tau = 1 / trade["freq"]
        fixed = trade["notional"] * trade["fixed_rate"] * tau * sum(p0(i * tau) for i in range(1, n + 1))
        floating = trade["notional"] * (1 - p0(trade["maturity"]))
        return floating - fixed if trade["pay_fixed"] else fixed - floating
    v = trade["notional_usd"] * (CFG.spot * np.exp(-CFG.r_usd * trade["maturity"]) - trade["strike"] * p0(trade["maturity"]))
    return v if trade["buy_usd"] else -v


def expected_discounted_value(trade: dict, t: float) -> float:
    """What E[D(0,t) * V(t)] must equal, in closed form, from today's Vasicek curve.

    Value plus cash already paid is a martingale, so E[D(0,t)V(t)] = PV today of the cash flows due
    at or after t (a swap is valued just BEFORE the coupon due on a payment date, so that coupon is
    still in the value). Fixed coupons: N*K*tau*P(0,t_i). Floating coupons: by replication their PV
    telescopes to N*(P(0, t_reset) - P(0, T_n)), where t_reset starts the period of the first coupon
    still due. An FX forward has no cash flow before maturity, so this is just V(0). Everything is 0
    once the trade has matured.
    """
    if t > trade["maturity"] + 1e-9:
        return 0.0
    if trade["type"] == "FXFWD":
        return value_today(trade)
    tau = 1 / trade["freq"]
    n = int(round(trade["maturity"] * trade["freq"]))
    first_due = max(int(np.ceil(t / tau - 1e-9)), 1)             # index of the first coupon due on or after t
    fixed = trade["notional"] * trade["fixed_rate"] * tau * sum(p0(i * tau) for i in range(first_due, n + 1))
    floating = trade["notional"] * (p0((first_due - 1) * tau) - p0(trade["maturity"]))
    return floating - fixed if trade["pay_fixed"] else fixed - floating


@pytest.fixture(scope="module")
def sim() -> dict:
    return simulate_all(CFG)


@pytest.fixture(scope="module")
def revalued(sim):
    return revalue_portfolio(sim, CFG)


def test_output_shape_and_ids(revalued):
    values, ids = revalued
    assert values.shape == (10_000, 121, 5)
    assert ids == TRADE_IDS


def test_t0_every_path_same_and_equals_vasicek_price(revalued):
    values, _ = revalued
    for j, trade in enumerate(config.TRADES.values()):
        assert np.ptp(values[:, 0, j]) == 0.0                      # identical on all paths
        assert values[0, 0, j] == pytest.approx(value_today(trade), abs=1.0)   # within 1 rupee


def test_zero_only_after_maturity(sim, revalued):
    values, _ = revalued
    for j, trade in enumerate(config.TRADES.values()):
        after = sim["time"] > trade["maturity"] + 1e-9
        assert after.any() or trade["maturity"] >= sim["time"][-1]
        assert np.all(values[:, after, j] == 0.0)                  # settled: nothing left
        on_date = np.isclose(sim["time"], trade["maturity"])
        assert np.any(values[:, on_date, j] != 0.0)                # but the final payoff is kept on the date


def test_swap_on_final_date_is_final_net_coupon(sim):
    for tid in ("T1", "T2", "T3"):
        trade = config.TRADES[tid]
        v = swap_values_on_grid(trade, sim["time"], sim["rates"], *PARAMS)
        k_end = int(round(trade["maturity"] / CFG.dt))
        k_reset = k_end - 6                                          # last reset date = T - 0.5y
        libor = (1 / vasicek_zcb(sim["rates"][:, k_reset], sim["time"][k_reset], sim["time"][k_end], *PARAMS) - 1) / 0.5
        coupon = trade["notional"] * 0.5 * (libor - trade["fixed_rate"])  # float minus fixed, bank pays fixed
        expected = coupon if trade["pay_fixed"] else -coupon
        np.testing.assert_allclose(v[:, k_end], expected, rtol=0, atol=0.01)
        assert np.abs(v[:, k_end]).max() > 1.0                       # genuinely non-zero


def test_fx_forward_on_maturity_is_final_payoff(sim):
    for tid in ("T4", "T5"):
        trade = config.TRADES[tid]
        v = fx_forward_values_on_grid(trade, sim["time"], sim["rates"], sim["fx"], CFG.r_usd, *PARAMS)
        k = int(round(trade["maturity"] / CFG.dt))
        payoff = trade["notional_usd"] * (sim["fx"][:, k] - trade["strike"])
        expected = payoff if trade["buy_usd"] else -payoff
        np.testing.assert_allclose(v[:, k], expected, rtol=0, atol=0.01)


def test_swap_on_a_payment_date_still_includes_the_coupon_due_that_day(sim):
    """T1 at t = 1y (a payment date), valued just BEFORE the 1y coupon: fixed leg includes the 1y coupon, and the
    floating leg is the coupon fixed at 0.5y (paid today) plus a par floater from 1y to 5y."""
    trade = config.TRADES["T1"]
    v = swap_values_on_grid(trade, sim["time"], sim["rates"], *PARAMS)
    k = 12
    r, t = sim["rates"][:, k], sim["time"][k]
    r_half = sim["rates"][:, 6]
    libor = (1 / vasicek_zcb(r_half, 0.5, 1.0, *PARAMS) - 1) / 0.5
    float_leg = trade["notional"] * ((1 + libor * 0.5) - vasicek_zcb(r, t, 5.0, *PARAMS))
    fixed_leg = sum(trade["notional"] * 0.07 * 0.5 * vasicek_zcb(r, t, 0.5 * i, *PARAMS) for i in range(2, 11))
    np.testing.assert_allclose(v[:, k], float_leg - fixed_leg, rtol=0, atol=0.01)       # 1 paisa


def test_value_before_coupon_minus_coupon_equals_value_after_it(sim):
    """Exact identity on a payment date: value just before the coupon minus the net coupon due that day equals
    the value of what is left (par floater from t to T_n minus the remaining fixed coupons)."""
    trade = config.TRADES["T3"]
    v = swap_values_on_grid(trade, sim["time"], sim["rates"], *PARAMS)
    k, t = 24, 2.0                                               # 2y payment date; previous reset at 1.5y (index 18)
    libor = (1 / vasicek_zcb(sim["rates"][:, 18], 1.5, 2.0, *PARAMS) - 1) / 0.5
    net_coupon = trade["notional"] * 0.5 * (libor - trade["fixed_rate"])               # float coupon less fixed coupon
    r = sim["rates"][:, k]
    after = trade["notional"] * (1 - vasicek_zcb(r, t, 10.0, *PARAMS)) - sum(
        trade["notional"] * trade["fixed_rate"] * 0.5 * vasicek_zcb(r, t, 0.5 * i, *PARAMS) for i in range(5, 21))
    np.testing.assert_allclose(v[:, k] - net_coupon, after, rtol=0, atol=0.01)


def test_pay_and_receive_fixed_are_opposites(sim):
    trade = config.TRADES["T1"]
    pay = swap_values_on_grid(trade, sim["time"], sim["rates"], *PARAMS)
    rec = swap_values_on_grid({**trade, "pay_fixed": False}, sim["time"], sim["rates"], *PARAMS)
    np.testing.assert_allclose(pay, -rec)


def test_fx_forward_buy_and_sell_are_opposites(sim):
    trade = config.TRADES["T5"]
    buy = fx_forward_values_on_grid({**trade, "buy_usd": True}, sim["time"], sim["rates"], sim["fx"], CFG.r_usd, *PARAMS)
    sell = fx_forward_values_on_grid({**trade, "buy_usd": False}, sim["time"], sim["rates"], sim["fx"], CFG.r_usd, *PARAMS)
    np.testing.assert_allclose(buy, -sell)


def test_stochastic_discount_constant_rate():
    times = np.arange(25) / 12
    d = stochastic_discount(np.full((3, 25), 0.07), times)
    assert d.shape == (3, 25)
    assert np.all(d[:, 0] == 1.0)
    assert d[:, -1] == pytest.approx(np.exp(-0.07 * 2.0))


def test_vasicek_today_vs_flat_curve_is_close():
    table = price_portfolio_vasicek(CFG)
    assert len(table) == 6
    assert table["vasicek_cr"].iloc[-1] == pytest.approx(table["vasicek_cr"].iloc[:-1].sum())
    flat = price_portfolio()
    assert table["flat_cr"].to_numpy() == pytest.approx(flat["value_cr"].to_numpy())
    # same sign and same ballpark: the curves differ only by a few basis points of yield
    assert np.all(np.abs(table["diff_cr"].iloc[:-1]) < 0.5)
    for j, trade in enumerate(config.TRADES.values()):
        assert table["vasicek_cr"].iloc[j] * CRORE == pytest.approx(value_today(trade), abs=1.0)


# Off-market trades have a big, clearly non-zero value, so they test the martingale more sharply.
OFF_MARKET = {
    "swap_pay_5pct": {"type": "IRS", "notional": 100 * CRORE, "fixed_rate": 0.05, "maturity": 5.0,
                      "pay_fixed": True, "freq": 2},
    "fx_buy_at_80": {"type": "FXFWD", "notional_usd": 10e6, "strike": 80.0, "maturity": 3.0, "buy_usd": True},
}


@pytest.fixture(scope="module")
def all_trade_values(sim) -> dict:
    """Grid values for the 5 portfolio trades plus the off-market ones, computed once."""
    out = {}
    for name, trade in (dict(config.TRADES) | OFF_MARKET).items():
        if trade["type"] == "IRS":
            out[name] = swap_values_on_grid(trade, sim["time"], sim["rates"], *PARAMS)
        else:
            out[name] = fx_forward_values_on_grid(trade, sim["time"], sim["rates"], sim["fx"], CFG.r_usd, *PARAMS)
    return out


@pytest.mark.parametrize("t_years", [0.5, 1.0, 2.0, 3.0, 4.0, 10.0])
def test_martingale_discounted_value(sim, all_trade_values, t_years):
    """E[D(0,t) V(t)] equals the closed-form expectation, within 4 Monte Carlo standard errors.

    (For swaps this is NOT V(0): coupons paid before t have left the trade, so the expectation is V(0)
    minus their PV, which `expected_discounted_value` computes from today's curve.)
    """
    k = int(round(t_years / CFG.dt))
    disc = stochastic_discount(sim["rates"], sim["time"])[:, k]
    for name, trade in (dict(config.TRADES) | OFF_MARKET).items():
        x = disc * all_trade_values[name][:, k]
        stderr = x.std() / np.sqrt(len(x))
        target = expected_discounted_value(trade, t_years)
        assert abs(x.mean() - target) <= 4 * stderr + 1e-6, (
            f"{name} @ {t_years}y: mean {x.mean() / CRORE:.4f} cr vs expected {target / CRORE:.4f} cr "
            f"(stderr {stderr / CRORE:.4f} cr)")


def test_runtime_under_30_seconds(sim):
    start = time.perf_counter()
    values, _ = revalue_portfolio(sim, CFG)
    elapsed = time.perf_counter() - start
    print(f"\nrevalue_portfolio for {CFG.n_paths:,} paths x {CFG.n_steps + 1} dates x {values.shape[2]} trades: {elapsed:.2f} s")
    assert elapsed < 30
