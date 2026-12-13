"""Tests for src/cva.py."""
from dataclasses import replace

import numpy as np
import pytest

from src import config
from src.config import CREDIT_SPREAD, CRORE, LGD, MPOR_YEARS, WWR_BETAS, SimulationConfig
from src.cva import (cs01, cva_by_bucket, cva_independent, cva_wrong_way, default_prob_buckets,
                     hazard_rate, pathwise_survival, survival, total_notional)
from src.exposure import exposure_cases, profile, values_on_main_and_lookback
from src.revalue import revalue_portfolio, stochastic_discount
from src.simulate import simulate_all

CFG = replace(SimulationConfig(), n_paths=3000)
LAM = hazard_rate(CREDIT_SPREAD, LGD)


@pytest.fixture(scope="module")
def data() -> dict:
    """Exposure, discount factors and rates on the monthly dates, for the three cases."""
    sim = simulate_all(CFG, mpor=MPOR_YEARS)
    values, _ = revalue_portfolio(sim, CFG)
    v_main, v_look = values_on_main_and_lookback(values, sim)
    times = sim["time"][sim["main_idx"]]
    disc = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    cases = exposure_cases(v_main, v_look, config.CSA["threshold"], config.CSA["mta"])
    return {"times": times, "D": disc, "rates": sim["rates"][:, sim["main_idx"]], "cases": cases,
            "profiles": {k: profile(e, times, disc) for k, e in cases.items()}}


# ------------------------------------------------------------------ credit curve helpers
def test_hazard_rate_is_spread_over_lgd():
    assert hazard_rate(0.025, 0.6) == pytest.approx(0.025 / 0.6)
    assert LAM == pytest.approx(0.0416667, abs=1e-6)


def test_survival_and_default_buckets():
    t = np.arange(121) / 12
    s = survival(t, LAM)
    assert s[0] == 1.0 and np.all(np.diff(s) < 0)
    pd_ = default_prob_buckets(t, LAM)
    assert pd_.shape == (120,) and np.all(pd_ > 0)
    assert pd_.sum() == pytest.approx(1 - s[-1])               # buckets add up to total default prob
    assert survival(t, 0.0) == pytest.approx(1.0)


def test_total_notional():
    assert total_notional() / CRORE == pytest.approx(100 + 50 + 75 + 85 + 42.5)


# ---------------------------------------------------------------- independent CVA
def test_cva_non_negative_and_ordered_by_case(data):
    cva = {k: cva_independent(p["EE_disc"].to_numpy(), data["times"], LAM, LGD) for k, p in data["profiles"].items()}
    assert all(v >= 0 for v in cva.values())
    assert cva["Netted + collateral"] <= cva["Netted"] <= cva["No netting"]


def test_zero_spread_gives_zero_cva(data):
    ee = data["profiles"]["Netted"]["EE_disc"].to_numpy()
    assert cva_independent(ee, data["times"], hazard_rate(0.0, LGD), LGD) == 0.0


def test_zero_exposure_gives_zero_cva(data):
    assert cva_independent(np.zeros(121), data["times"], LAM, LGD) == 0.0


def test_cva_is_linear_in_lgd_at_fixed_default_probability(data):
    ee, t = data["profiles"]["Netted"]["EE_disc"].to_numpy(), data["times"]
    assert cva_independent(ee, t, LAM, 0.6) == pytest.approx(2 * cva_independent(ee, t, LAM, 0.3), rel=1e-12)


def test_cva_at_fixed_spread_barely_depends_on_lgd(data):
    """With the spread (not the PD) fixed, a higher LGD means a lower hazard rate: the effects nearly cancel."""
    ee, t = data["profiles"]["Netted"]["EE_disc"].to_numpy(), data["times"]
    low, high = (cva_independent(ee, t, hazard_rate(CREDIT_SPREAD, lgd), lgd) for lgd in (0.5, 0.7))
    assert high == pytest.approx(low, rel=0.10)


def test_cva_rises_with_spread_and_cs01_positive(data):
    ee, t = data["profiles"]["Netted + collateral"]["EE_disc"].to_numpy(), data["times"]
    lo, hi = (cva_independent(ee, t, hazard_rate(s, LGD), LGD) for s in (0.015, 0.035))
    assert hi > lo
    c = cs01(ee, t, CREDIT_SPREAD, LGD)
    assert c > 0
    # CS01 is about CVA / spread per basis point (a bit smaller: higher hazard also shortens the risky life)
    cva = cva_independent(ee, t, LAM, LGD)
    assert c == pytest.approx(cva / (CREDIT_SPREAD * 1e4), rel=0.15)


def test_cva_by_bucket_adds_up_to_total(data):
    ee, t = data["profiles"]["Netted + collateral"]["EE_disc"].to_numpy(), data["times"]
    table = cva_by_bucket(ee, t, LAM, LGD)
    assert list(table["year"]) == list(range(1, 11))
    assert table["cva"].sum() == pytest.approx(cva_independent(ee, t, LAM, LGD))
    assert table["share"].sum() == pytest.approx(1.0)
    assert np.all(table["cva"] >= 0)


# --------------------------------------------------------------------- wrong-way risk
def wwr(data, beta: float, case: str = "Netted + collateral") -> float:
    return cva_wrong_way(data["cases"][case], data["D"], data["rates"], data["times"], LAM, LGD, beta)


def test_beta_zero_matches_independent(data):
    for case, p in data["profiles"].items():
        indep = cva_independent(p["EE_disc"].to_numpy(), data["times"], LAM, LGD)
        assert wwr(data, 0.0, case) == pytest.approx(indep, rel=1e-6)    # same maths, differs only by rounding


def test_average_pathwise_survival_matches_market(data):
    for beta in WWR_BETAS:
        surv, c = pathwise_survival(data["rates"], data["times"], LAM, beta)
        assert surv.shape == data["rates"].shape and np.all(c > 0)
        assert np.all(surv[:, 0] == 1.0)
        assert np.all((surv > 0) & (surv <= 1)) and np.all(np.diff(surv, axis=1) <= 0)   # valid, never recovers
        np.testing.assert_allclose(surv.mean(axis=0), np.exp(-LAM * data["times"]), rtol=0, atol=1e-9)


def test_pathwise_survival_zero_spread_is_one(data):
    surv, _ = pathwise_survival(data["rates"], data["times"], 0.0, 1.0)
    assert np.all(surv == 1.0)


def test_wrong_way_ordering_in_beta(data):
    for case in ("Netted", "Netted + collateral"):
        cvas = [wwr(data, b, case) for b in WWR_BETAS]
        assert all(x < y for x, y in zip(cvas, cvas[1:])), (case, cvas)     # rises with beta: 0.5 and 1 > 0 > -0.5 and -1


def test_wrong_way_cva_non_negative_and_zero_when_no_exposure(data):
    assert wwr(data, 1.0) >= 0
    zero = cva_wrong_way(np.zeros_like(data["D"]), data["D"], data["rates"], data["times"], LAM, LGD, 1.0)
    assert zero == 0.0
