"""Tests for the CCIL ZCYC NSS parameter loader."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.curve import load_ccil_nss, nss_yield


SAMPLE = {
    "date": "2026-12-15",
    "beta0": 6.40, "beta1": -0.80, "beta2": 1.20, "beta3": 0.50,
    "tau1": 1.0, "tau2": 5.0,
    "source": "test",
    "units": "percent",
    "compounding": "continuous",
}


def _write(path, payload=None):
    (path).write_text(json.dumps({**SAMPLE, **(payload or {})}))
    return path


def test_load_ccil_nss_matches_formula(tmp_path):
    p = _write(tmp_path / "ccil_nss_20261215.json")
    curve = load_ccil_nss(p)
    # yield_at should match the NSS formula with the file's betas (scaled to decimal)
    for T in [0.5, 1.0, 3.0, 7.0]:
        y_from_curve = float(curve.yield_at(T))
        y_expected = float(nss_yield(T, curve.nss_params))
        assert y_from_curve == pytest.approx(y_expected, abs=1e-15)
    # zero fit error since there are no input points
    assert curve.max_error_bp() == 0.0


def test_percent_vs_decimal_units(tmp_path):
    p1 = _write(tmp_path / "pct.json", {"units": "percent"})
    p2 = _write(tmp_path / "dec.json",
                {"units": "decimal", "beta0": 0.064, "beta1": -0.008, "beta2": 0.012, "beta3": 0.005})
    c1 = load_ccil_nss(p1)
    c2 = load_ccil_nss(p2)
    for T in [1.0, 5.0]:
        assert float(c1.yield_at(T)) == pytest.approx(float(c2.yield_at(T)), rel=1e-12)


def test_missing_fields_raises(tmp_path):
    bad = {"beta0": 6.0, "beta1": -0.5, "tau1": 1.0, "tau2": 5.0}        # no beta2/beta3
    p = tmp_path / "ccil_nss_bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="missing required fields"):
        load_ccil_nss(p)


def test_annual_compounding_converts_to_continuous(tmp_path):
    """y_cont = ln(1 + y_ann): bond prices must equal (1 + y_ann(T))^{-T} at any test tenor."""
    p = _write(tmp_path / "ann.json", {"compounding": "annual"})
    curve_cont = load_ccil_nss(p)
    # What the original annual NSS said y_ann is
    from src.curve import NSSParams, nss_yield
    scale = 1 / 100.0
    betas_ann = NSSParams(beta0=SAMPLE["beta0"] * scale, beta1=SAMPLE["beta1"] * scale,
                          beta2=SAMPLE["beta2"] * scale, beta3=SAMPLE["beta3"] * scale,
                          tau1=SAMPLE["tau1"], tau2=SAMPLE["tau2"])
    for T in [0.5, 1.0, 3.0, 7.0, 10.0]:
        y_ann = float(nss_yield(T, betas_ann))
        P_expected = (1.0 + y_ann) ** (-T)
        assert float(curve_cont.P(T)) == pytest.approx(P_expected, abs=1e-5)
    # Refit error at the dense grid is small (same precision as the standard build_curve path)
    assert curve_cont.max_error_bp() < 1.0


def test_default_curve_prefers_ccil_over_csv(tmp_path):
    from src.curve import default_curve
    (tmp_path / "ccil_nss_20261215.json").write_text(json.dumps(SAMPLE))
    import pandas as pd
    pd.DataFrame({"tenor_years": [1, 2, 5, 10],
                  "yield_pct": [5.5, 5.8, 6.1, 6.3]}).to_csv(tmp_path / "inr_curve_20261214.csv", index=False)
    c = default_curve(tmp_path, demo=False)
    # CCIL file wins: yield at 1y equals the NSS formula with SAMPLE's betas, not the CSV points.
    expected = float(nss_yield(1.0, load_ccil_nss(tmp_path / "ccil_nss_20261215.json").nss_params))
    assert float(c.yield_at(1.0)) == pytest.approx(expected, abs=1e-15)
