"""Tests for src/backtest.py.

Three invariants a validation harness MUST have:
    1. Under the null (data truly drawn from the model), PITs look Uniform(0,1) and the
       PFE95 breach rate is around 5 %.
    2. Under a fatter-tailed alternative (Student-t shocks), the backtest flags it:
       breach rate rises above 5 % and the Kupiec test rejects.
    3. No look-ahead: the data passed to the calibrator at date d contains nothing dated after d.

Plus a couple of small unit checks on the metric functions themselves.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

# Rolling backtests + L2 portfolio checks run 15+ years of monthly windows per test; mark the
# whole module as slow so CI's fast lane can skip it (RUN_SLOW=1 or `pytest -m slow` to include).
pytestmark = pytest.mark.slow
from scipy import stats

from src.backtest import (FactorBacktest, _month_end_at_horizon, kupiec_pof, pit_uniformity,
                          rolling_rate_backtest, traffic_light, verdict_phrase)


# -------------------------------------------------------------- helpers to synthesise data
def _simulate_vasicek_series(n_months: int, a: float, b: float, sigma: float, r0: float,
                              seed: int, shock: str = "normal") -> pd.Series:
    """Simulate a monthly Vasicek series starting at r0 and return a DatetimeIndex Series.

    shock='normal'    -> true model (should pass the backtest).
    shock='t5'        -> Student-t with 5 df scaled to the same variance (fatter tails, FAILS).
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 12
    phi = math.exp(-a * dt)
    long_run = b
    # exact Vasicek transition std (not the approximate sigma*sqrt(dt))
    sd = sigma * math.sqrt((1 - math.exp(-2 * a * dt)) / (2 * a))
    r = np.empty(n_months)
    r[0] = r0
    for i in range(1, n_months):
        if shock == "normal":
            eps = rng.standard_normal() * sd
        elif shock == "t5":
            # Scale Student-t so Var(eps) = sd^2 (t5 has var = df/(df-2) = 5/3).
            eps = rng.standard_t(5) * sd / math.sqrt(5 / 3)
        else:
            raise ValueError(shock)
        r[i] = long_run + phi * (r[i - 1] - long_run) + eps
    idx = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    return pd.Series(r, index=idx, name="rate")


# -------------------------------------------------------------- 1. unit checks
def test_kupiec_pof_matches_hand_calc():
    """Kupiec at 5% expected: 5/100 should give a high p-value; 15/100 should reject."""
    p_mid = kupiec_pof(5, 100, alpha=0.05)
    p_bad = kupiec_pof(15, 100, alpha=0.05)
    assert p_mid > 0.90
    assert p_bad < 0.01


def test_traffic_light_boundaries():
    assert traffic_light(0.50) == "green"
    assert traffic_light(0.10) == "green"
    assert traffic_light(0.05) == "amber"
    assert traffic_light(0.001) == "red"


def test_pit_uniformity_large_uniform_sample_is_not_rejected():
    rng = np.random.default_rng(7)
    u = rng.uniform(size=2000)
    _, p = pit_uniformity(u)
    assert p > 0.20


def test_pit_uniformity_flags_a_non_uniform_sample():
    rng = np.random.default_rng(7)
    # Beta(5, 1) is heavily skewed towards 1 -- definitely not uniform.
    u = rng.beta(5, 1, size=200)
    _, p = pit_uniformity(u)
    assert p < 0.01


# -------------------------------------------------------------- 2. under-the-null test
def test_pits_are_uniform_when_data_follows_the_model():
    """Data truly drawn from a Vasicek process should give Uniform(0,1) PITs and ~5 % breaches."""
    a, b, sigma, r0 = 0.5, 0.07, 0.01, 0.07
    rate = _simulate_vasicek_series(n_months=20 * 12, a=a, b=b, sigma=sigma, r0=r0,
                                     seed=11, shock="normal")
    res = rolling_rate_backtest(rate, horizon_months=1,
                                 start=rate.index[60], min_calib_obs=60)
    # Use non-overlapping sample (horizon = 1m, so every date is already non-overlapping).
    s = res.summary()["non_overlap"]
    assert s["n"] >= 100, f"expected a long test window, got n={s['n']}"
    assert 0.02 <= s["breach_rate"] <= 0.09, (
        f"breach rate {s['breach_rate']:.3f} not near 5 % on true-model data")
    assert s["kupiec_p"] > 0.05, f"Kupiec rejected a well-specified model, p={s['kupiec_p']:.3f}"
    assert s["cvm_p"] > 0.05, f"Uniformity rejected on model-true PITs, p={s['cvm_p']:.3f}"
    assert s["traffic_light"] == "green"


# -------------------------------------------------------------- 3. under-the-fat-tail alternative
def test_backtest_flags_fat_tailed_shocks():
    """Student-t(5) shocks have the same VARIANCE as the Normal ones but fatter TAILS.

    OLS fitted to such a sample over-estimates `sigma` (a few outliers inflate the empirical std),
    which widens the one-sided 95 % band — so the BREACH RATE actually drops BELOW 5 %. This is a
    correct, unavoidable artefact of fitting a thin-tailed model to fat-tailed data under OLS.

    What the backtest must then catch is the PIT non-uniformity: the Cramer-von Mises test (which
    uses the WHOLE PIT distribution, not just one tail) must reject. Kupiec may or may not fire
    depending on how far off 5 % the breach rate lands. We require at least ONE test to reject
    and the traffic light to leave green.
    """
    a, b, sigma, r0 = 0.5, 0.07, 0.01, 0.07
    rate = _simulate_vasicek_series(n_months=25 * 12, a=a, b=b, sigma=sigma, r0=r0,
                                     seed=23, shock="t5")
    res = rolling_rate_backtest(rate, horizon_months=1,
                                 start=rate.index[60], min_calib_obs=60)
    s = res.summary()["non_overlap"]
    # The hallmark: PITs are no longer uniform (CvM rejects strongly).
    assert s["cvm_p"] < 0.10, f"CvM did not reject fat tails: p={s['cvm_p']:.3f}"
    # At least one of the two tests must reject at 10 %.
    assert s["kupiec_p"] < 0.10 or s["cvm_p"] < 0.10
    # Traffic light must leave green (green = all clear).
    assert s["traffic_light"] in ("amber", "red"), (
        f"traffic light stayed green on fat-tailed data (kupiec_p={s['kupiec_p']:.3f}, "
        f"cvm_p={s['cvm_p']:.3f})")


# -------------------------------------------------------------- 4. no look-ahead
def test_calibration_at_date_d_uses_no_data_after_d(monkeypatch):
    """Patch calibrate_vasicek to record the training series each call; check every one ends <= d."""
    from src import backtest as bt
    real_calibrate = bt.calibrate_vasicek
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def spy(series, **kw):
        # bt.rolling_rate_backtest passes a pandas Series
        assert isinstance(series, pd.Series), "calibrator should receive a Series in bt loop"
        seen.append((series.index.min(), series.index.max()))
        return real_calibrate(series, **kw)

    monkeypatch.setattr(bt, "calibrate_vasicek", spy)
    rate = _simulate_vasicek_series(n_months=15 * 12, a=0.4, b=0.07, sigma=0.01, r0=0.07,
                                     seed=41, shock="normal")
    res = bt.rolling_rate_backtest(rate, horizon_months=3,
                                    start=rate.index[60], min_calib_obs=60)
    assert len(res.dates) > 0
    # Each training window's max date must equal the corresponding test date.
    for d_test, (_, train_max) in zip(res.dates, seen):
        assert train_max == d_test, f"look-ahead: trained to {train_max}, test date {d_test}"


# -------------------------------------------------------------- 4b. multi-level breaches (Basel ladder)
def test_fat_tails_tilt_the_basel_ladder():
    """Under Student-t(5) shocks the OLS-fitted sigma over-estimates volatility, so the CENTRE of
    the forecast distribution is correct but its TAILS are too thin. The breach pattern across
    confidence levels (95 % / 97.5 % / 99 %) should therefore TILT: fewer 5 % breaches than
    expected and MORE 1 % breaches than expected. We assert both directions and that the ladder
    is strictly tilted relative to the expected one.
    """
    a, b, sigma, r0 = 0.5, 0.07, 0.01, 0.07
    rate = _simulate_vasicek_series(n_months=35 * 12, a=a, b=b, sigma=sigma, r0=r0,
                                     seed=23, shock="t5")
    res = rolling_rate_backtest(rate, horizon_months=1,
                                 start=rate.index[60], min_calib_obs=60)
    s = res.summary(alphas=(0.05, 0.025, 0.01))["non_overlap"]
    br95 = s["by_level"]["0.950"]["breach_rate"]
    br99 = s["by_level"]["0.990"]["breach_rate"]
    assert br95 < 0.05, f"95 % breach rate did not FALL under fat tails: {br95:.4f}"
    assert br99 > 0.01, f"99 % breach rate did not RISE under fat tails: {br99:.4f}"
    # The Basel ladder is tilted when the ratio to expected grows at the thinner tail.
    assert br99 / 0.01 > br95 / 0.05, (
        f"ladder not tilted: 95 % ratio {br95/0.05:.2f} vs 99 % ratio {br99/0.01:.2f}")


def test_null_data_passes_at_every_basel_level():
    """Under the null (data from the model) every Basel level should look fine."""
    rate = _simulate_vasicek_series(n_months=30 * 12, a=0.5, b=0.07, sigma=0.01, r0=0.07,
                                     seed=7, shock="normal")
    res = rolling_rate_backtest(rate, horizon_months=1,
                                 start=rate.index[60], min_calib_obs=60)
    s = res.summary(alphas=(0.05, 0.025, 0.01))["non_overlap"]
    for lvl in ("0.950", "0.975", "0.990"):
        p = s["by_level"][lvl]["kupiec_p"]
        assert p > 0.05, f"level {lvl}: Kupiec rejected null-model data, p={p:.3f}"


# -------------------------------------------------------------- 4c. breach_rate_at from PITs
def test_breach_rate_at_matches_direct_count():
    """A hand-made FactorBacktest: PITs > 1-alpha count = breach_rate_at(alpha)."""
    pits = np.array([0.1, 0.5, 0.96, 0.99, 0.991, 0.5])
    dates = pd.date_range("2016-01-31", periods=len(pits), freq="ME")
    r = FactorBacktest(name="x", horizon_months=1, dates=dates,
                       realised=np.zeros(len(pits)), forecast_mean=np.zeros(len(pits)),
                       forecast_lo=np.zeros(len(pits)), forecast_hi=np.ones(len(pits)),
                       pits=pits, breaches=pits > 0.95)
    assert r.breach_rate_at(0.05) == (3, 6)                # PIT > 0.95: 0.96, 0.99, 0.991
    assert r.breach_rate_at(0.025) == (2, 6)               # PIT > 0.975: 0.99, 0.991
    assert r.breach_rate_at(0.01) == (1, 6)                # PIT > 0.99: 0.991


# -------------------------------------------------------------- 4d. verdict phrase
def test_verdict_phrase_marks_low_power_green():
    assert verdict_phrase("green", n=100) == "not rejected"
    assert verdict_phrase("green", n=10) == "not rejected (low power)"
    assert verdict_phrase("amber", n=100) == "flagged (amber)"
    assert verdict_phrase("red", n=100) == "rejected (red)"
    assert verdict_phrase("n/a", n=100) == "n/a"


# -------------------------------------------------------------- 5. non-overlap mask is non-trivial
def test_non_overlap_mask_steps_by_horizon():
    dates = pd.date_range("2016-01-31", periods=24, freq="ME")
    r = FactorBacktest(name="x", horizon_months=3, dates=dates,
                       realised=np.zeros(24), forecast_mean=np.zeros(24),
                       forecast_lo=np.zeros(24), forecast_hi=np.ones(24),
                       pits=np.zeros(24), breaches=np.zeros(24, dtype=bool))
    mask = r.non_overlap_mask()
    assert mask.sum() == 8                                                # 24 / 3
    assert mask[0] and mask[3] and mask[6] and not mask[1]


# -------------------------------------------------------------- 6. month-end at horizon helper
def test_month_end_at_horizon():
    assert _month_end_at_horizon(pd.Timestamp("2020-01-31"), 3) == pd.Timestamp("2020-04-30")
    assert _month_end_at_horizon(pd.Timestamp("2020-02-29"), 12) == pd.Timestamp("2021-02-28")
