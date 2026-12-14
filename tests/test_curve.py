"""Tests for the market curve fit (NSS + cubic spline fallback)."""
from __future__ import annotations

import numpy as np
import pytest

from src.curve import MarketCurve, build_curve, nss_forward, nss_yield


TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
# A smooth, strictly positive curve NSS can fit to below 3 bp
YIELDS = np.array([5.60, 5.70, 5.80, 5.95, 6.05, 6.20, 6.30, 6.40]) / 100.0


def test_nss_fit_hits_every_tenor_within_3_bp():
    curve = MarketCurve(TENORS, YIELDS, method="nss")
    assert curve.max_error_bp() < 3.0


def test_P_at_zero_is_one():
    curve = MarketCurve(TENORS, YIELDS, method="nss")
    assert curve.P(0.0) == pytest.approx(1.0, abs=1e-12)


def test_P_matches_yield_exp_formula():
    curve = MarketCurve(TENORS, YIELDS, method="nss")
    for T in [0.5, 2.0, 7.0]:
        y = float(curve.yield_at(T))
        assert float(curve.P(T)) == pytest.approx(np.exp(-y * T), rel=1e-12)


def test_forward_equals_yield_plus_T_times_dyield_dT():
    curve = MarketCurve(TENORS, YIELDS, method="nss")
    T = 5.0
    h = 1e-5
    dy = (float(curve.yield_at(T + h)) - float(curve.yield_at(T - h))) / (2 * h)
    expected = float(curve.yield_at(T)) + T * dy
    assert float(curve.forward(T)) == pytest.approx(expected, rel=1e-6, abs=1e-8)


def test_cubic_fallback_passes_exactly_through_knots():
    # inject a kink NSS can't fit precisely; cubic spline will be exact at the knots
    curve = MarketCurve(TENORS, YIELDS, method="cubic")
    for t, y in zip(TENORS, YIELDS):
        assert float(curve.yield_at(t)) == pytest.approx(y, abs=1e-10)


def test_build_curve_falls_back_when_tolerance_is_tiny(tmp_path):
    import pandas as pd
    p = tmp_path / "c.csv"
    pd.DataFrame({"tenor_years": TENORS, "yield_pct": YIELDS * 100}).to_csv(p, index=False)
    # Impossibly tight tolerance forces the cubic fallback
    curve = build_curve(p, tolerance_bp=1e-9)
    assert curve.method == "cubic"


def test_json_round_trip(tmp_path):
    from src.curve import load_curve_json, save_curve_json
    curve = MarketCurve(TENORS, YIELDS, method="nss")
    out = save_curve_json(curve, tmp_path / "c.json")
    loaded = load_curve_json(out)
    for T in [0.5, 3.0, 10.0]:
        assert float(loaded.P(T)) == pytest.approx(float(curve.P(T)), rel=1e-10)
