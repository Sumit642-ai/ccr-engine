"""Tests for src/calibrate.py (loaders and estimators)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calibrate import (calibrate_all, calibrate_correlation, calibrate_fx_vol, calibrate_vasicek,
                           calibration_report, load_tbill, load_usdinr)
from src.simulate import correlated_normals, simulate_fx_gbm, simulate_vasicek


def _synthetic_vasicek_rates(n: int, a: float, b: float, sigma: float, dt: float, seed: int,
                             r0: float | None = None) -> np.ndarray:
    """Make a monthly Vasicek rate series."""
    z = np.random.default_rng(seed).standard_normal((1, n - 1))
    return simulate_vasicek(b if r0 is None else r0, a, b, sigma, dt, z)[0]


# ----------------------------------------------------------- Vasicek calibration
def test_calibration_recovers_known_parameters():
    """One long path (200 years of monthly data) should pin down a, b, sigma to within a few standard errors."""
    true_a, true_b, true_sigma = 0.15, 0.07, 0.01
    rates = _synthetic_vasicek_rates(2400, true_a, true_b, true_sigma, 1 / 12, seed=42)
    fit = calibrate_vasicek(rates)
    assert fit.mean_reverting and fit.n_obs == 2399
    assert fit.b == pytest.approx(true_b, abs=4 * fit.se_b)
    assert fit.a == pytest.approx(true_a, abs=4 * fit.se_a)
    assert fit.sigma == pytest.approx(true_sigma, abs=4 * fit.se_sigma)


def test_calibration_recovers_from_a_dated_series():
    rates = _synthetic_vasicek_rates(1200, 0.2, 0.06, 0.012, 1 / 12, seed=7)
    s = pd.Series(rates, index=pd.date_range("2000-01-31", periods=len(rates), freq="ME"))
    fit = calibrate_vasicek(s)
    assert fit.b == pytest.approx(0.06, abs=4 * fit.se_b)
    assert fit.sigma == pytest.approx(0.012, abs=4 * fit.se_sigma)


def test_calibration_skips_non_consecutive_months():
    s = pd.Series(_synthetic_vasicek_rates(120, 0.15, 0.07, 0.01, 1 / 12, seed=0),
                  index=pd.date_range("2010-01-31", periods=120, freq="ME"))
    with_gap = s.drop(s.index[60])
    fit = calibrate_vasicek(with_gap)
    assert fit.n_obs == 117                                 # 119 pairs - 2 broken by the dropped month


def test_explosive_series_warns_and_returns_nan():
    """A series where next month = 1.001 x this month + noise (phi > 1) must warn and return NaN for a, b, sigma."""
    rng = np.random.default_rng(1)
    x = np.zeros(400); x[0] = 0.07
    for k in range(399):
        x[k + 1] = 1.001 * x[k] + rng.normal(0, 0.0001)
    with pytest.warns(UserWarning, match="no mean reversion"):
        fit = calibrate_vasicek(x)
    assert not fit.mean_reverting and np.isnan(fit.a) and np.isnan(fit.b) and np.isnan(fit.sigma)


def test_rejects_too_few_observations():
    with pytest.raises(ValueError, match="at least 10"):
        calibrate_vasicek(np.array([0.07, 0.071]))


# --------------------------------------------------------------- FX vol
def test_fx_vol_recovers_sigma():
    sigma_fx = 0.08
    n, dt = 2500, 1 / 250
    rng = np.random.default_rng(3)
    log_ret = rng.normal(0, sigma_fx * np.sqrt(dt), n)
    series = pd.Series(85 * np.exp(np.cumsum(log_ret)), index=pd.date_range("2010-01-01", periods=n, freq="B"))
    fv, se, n = calibrate_fx_vol(series)
    assert fv == pytest.approx(sigma_fx, rel=0.05)
    assert se > 0 and n > 1000


def test_fx_vol_warns_on_non_daily_series():
    s = pd.Series([80.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0, 89.0, 90.0],
                  index=pd.date_range("2020-01-31", periods=11, freq="ME"))
    with pytest.warns(UserWarning, match="not look daily"):
        calibrate_fx_vol(s)
    # still returns a tuple


# --------------------------------------------------------------- correlation
def test_correlation_recovers_rho():
    """Simulate correlated rate and FX paths, then calibrate from monthly data: rho recovered within 0.05."""
    rho = 0.4
    n_months, dt = 2400, 1 / 12
    z_rate, z_fx = correlated_normals(1, n_months - 1, rho, seed=11)
    rates = simulate_vasicek(0.07, 0.15, 0.07, 0.01, dt, z_rate)[0]
    fx = simulate_fx_gbm(85.0, np.array([rates]), 0.045, 0.05, dt, z_fx)[0]
    idx = pd.date_range("1900-01-31", periods=n_months, freq="ME")
    rho_hat, se, n = calibrate_correlation(pd.Series(rates, index=idx), pd.Series(fx, index=idx))
    assert rho_hat == pytest.approx(rho, abs=0.05)
    assert 0 < se < 0.05 and n > 1000


# ----------------------------------------------------------- CSV loaders
@pytest.fixture
def csv_dir(tmp_path: Path) -> Path:
    rates = pd.Series(_synthetic_vasicek_rates(240, 0.15, 0.07, 0.01, 1 / 12, seed=1),
                      index=pd.date_range("2005-01-31", periods=240, freq="ME"))
    pd.DataFrame({"Date": rates.index.strftime("%Y-%m-%d"), "Yield (%)": (rates * 100).round(4)}).to_csv(
        tmp_path / "tbill_91d.csv", index=False)
    rng = np.random.default_rng(5)
    log_ret = rng.normal(0.00005, 0.05 * np.sqrt(1 / 250), 2600)
    daily_index = pd.bdate_range("2005-01-03", periods=2600)
    pd.DataFrame({"Date": daily_index.strftime("%Y-%m-%d"), "Close": (85 * np.exp(np.cumsum(log_ret))).round(4)}).to_csv(
        tmp_path / "usdinr_spot.csv", index=False)
    return tmp_path


def test_load_tbill_parses_percent_and_dayfirst(csv_dir):
    s = load_tbill(csv_dir / "tbill_91d.csv")
    assert isinstance(s, pd.Series) and isinstance(s.index, pd.DatetimeIndex)
    assert 0.0 < s.median() < 0.2 and len(s) == 240                 # percent stripped to decimal
    assert s.index[0] < s.index[-1]


def test_load_tbill_explicit_arguments(csv_dir):
    s = load_tbill(csv_dir / "tbill_91d.csv", date_col="Date", value_col="Yield (%)", dayfirst=True, percent=True)
    assert len(s) == 240


def test_load_tbill_ambiguous_columns_raise(tmp_path):
    (tmp_path / "x.csv").write_text("Date,Yield A,Yield B\n2020-01-31,5.0,5.1\n2020-02-29,5.1,5.2\n")
    with pytest.raises(ValueError, match="value_col"):
        load_tbill(tmp_path / "x.csv")


def test_load_usdinr_returns_monthly_and_daily(csv_dir):
    monthly, daily = load_usdinr(csv_dir / "usdinr_spot.csv")
    assert len(daily) >= 2500 and len(monthly) >= 100
    assert daily.index.is_monotonic_increasing and daily.min() > 0
    assert (monthly.index.day > 25).all()                             # month-ends


def test_calibrate_all_end_to_end(csv_dir):
    params = calibrate_all(tbill_path=csv_dir / "tbill_91d.csv", usdinr_path=csv_dir / "usdinr_spot.csv")
    for k in ("r0", "a", "b", "sigma", "spot", "sigma_fx", "rho"):
        assert k in params and np.isfinite(params[k])
    assert 0.03 < params["b"] < 0.12 and 0.001 < params["sigma"] < 0.05
    assert params["sigma_fx"] == pytest.approx(0.05, abs=0.01)
    assert 70 < params["spot"] < 120


def test_calibration_report_shape(csv_dir, monkeypatch):
    params = calibrate_all(tbill_path=csv_dir / "tbill_91d.csv", usdinr_path=csv_dir / "usdinr_spot.csv")
    table = calibration_report(params)
    assert list(table.columns) == ["Placeholder", "Calibrated", "Std error", "Note"]
    assert set(table.index) >= {"r0", "a", "b", "sigma", "sigma_fx", "rho", "spot"}
