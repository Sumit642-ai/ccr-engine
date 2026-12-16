"""Tests for src/credit_model.py (CIR++ stochastic-intensity wrong-way risk)."""
from dataclasses import replace

import numpy as np
import pytest

from src import config
from src.config import CREDIT_SPREAD, LGD, MPOR_YEARS, SimulationConfig
from src.credit_model import (CIRParams, adjust_params_for_positivity, brigo_mercurio_positivity,
                               cir_phi, cir_shift, cir_survival, cva_cir, feller_condition,
                               pathwise_survival_cir, simulate_cir)
from src.cva import cva_independent, cva_wrong_way, hazard_rate
from src.exposure import exposure_cases, profile, values_on_main_and_lookback
from src.revalue import revalue_portfolio, stochastic_discount
from src.simulate import simulate_all

CFG = replace(SimulationConfig(), n_paths=3000)
LAM = hazard_rate(CREDIT_SPREAD, LGD)


@pytest.fixture(scope="module")
def data() -> dict:
    """One shared simulation + exposure cube for the whole module."""
    sim = simulate_all(CFG, mpor=MPOR_YEARS)
    values, _ = revalue_portfolio(sim, CFG)
    v_main, v_look = values_on_main_and_lookback(values, sim)
    times_main = sim["time"][sim["main_idx"]]
    disc_main = stochastic_discount(sim["rates"], sim["time"])[:, sim["main_idx"]]
    rates_main = sim["rates"][:, sim["main_idx"]]
    cases = exposure_cases(v_main, v_look, config.CSA["threshold"], config.CSA["mta"])
    return {"sim": sim, "times_full": sim["time"], "z_rate": sim["z_rate"],
            "times_main": times_main, "D": disc_main, "rates": rates_main,
            "cases": cases,
            "profiles": {k: profile(e, times_main, disc_main) for k, e in cases.items()}}


# ---------------------------------------------------------------- analytic pieces
def test_feller_condition_defaults_satisfied():
    """With the illustrative defaults (kappa=0.5, theta=lam, sigma_l=0.1) Feller holds for BBB."""
    ok, slack = feller_condition(0.5, LAM, 0.10)
    assert ok and slack > 0

    bad_ok, bad_slack = feller_condition(0.1, LAM, 0.5)
    assert not bad_ok and bad_slack < 0


def test_cir_survival_monotone_and_shift_ties_to_market():
    """P_CIR decreases in t; the Brigo-Mercurio shift matches exp(-lam t) by construction."""
    t = np.linspace(0, 10, 121)
    P = cir_survival(t, LAM, kappa=0.5, theta=LAM, sigma_l=0.1)
    assert P[0] == pytest.approx(1.0) and np.all(np.diff(P) < 0) and np.all(P > 0)
    # exp(-Phi) * P_CIR = exp(-lam t)
    phi = cir_shift(t, LAM, kappa=0.5, theta=LAM, sigma_l=0.1, lam=LAM)
    np.testing.assert_allclose(np.exp(-phi) * P, np.exp(-LAM * t), rtol=1e-12, atol=1e-14)


def test_cir_survival_zero_sigma_is_deterministic_exponential():
    """sigma_l -> 0 collapses the model to exp(-theta t) at y0 = theta."""
    t = np.linspace(0, 5, 61)
    np.testing.assert_allclose(cir_survival(t, LAM, kappa=0.5, theta=LAM, sigma_l=0.0),
                               np.exp(-LAM * t), rtol=1e-12)


# ---------------------------------------------------------------- simulation
def test_simulate_cir_is_non_negative_and_starts_at_y0(data):
    z = np.random.default_rng(1).standard_normal((500, len(data["times_full"]) - 1))
    y = simulate_cir(data["times_full"], z, CIRParams(sigma_l=0.15), LAM)
    assert np.all(y[:, 0] == LAM)
    assert np.all(y >= 0.0), "full-truncation Euler must keep y non-negative"


def test_pathwise_survival_valid_and_matches_market_on_average(data):
    """S_p(t) is in (0, 1], non-increasing in t, and its mean across paths matches exp(-lam t)
    within MC + Euler discretization error at every date."""
    S, _ = pathwise_survival_cir(data["times_full"], data["z_rate"],
                                 CIRParams(sigma_l=0.08, rho=0.0), LAM)
    assert np.all(S[:, 0] == pytest.approx(1.0))
    assert np.all((S > 0) & (S <= 1 + 1e-9))
    assert np.all(np.diff(S, axis=1) <= 1e-12), "survival must be non-increasing along a path"
    mean_S = S.mean(axis=0)
    target = np.exp(-LAM * data["times_full"])
    np.testing.assert_allclose(mean_S, target, atol=0.02)   # loose: MC + discretization


def test_intensity_never_negative_under_stress(data):
    """lambda(t) = y(t) + phi(t) stays >= 0 under stressed CIR parameters.

    Covers BOTH pieces: y >= 0 from full-truncation Euler AND phi >= 0 from the Brigo-Mercurio
    condition. Pushes Feller to fail (2*kappa*theta < sigma_l^2) so we exercise the clamp.
    """
    cir = CIRParams(kappa=0.1, sigma_l=0.5)
    ok, _ = feller_condition(cir.kappa, LAM, cir.sigma_l)
    assert not ok, "the test parameters should violate Feller"
    S, y = pathwise_survival_cir(data["times_full"], data["z_rate"], cir, LAM)
    assert np.all(y >= 0.0)
    assert np.all(S >= 0.0) and np.all(S <= 1 + 1e-9)
    # phi(t) check: with y0 = theta = lam the Brigo-Mercurio condition holds on the grid, so
    # the total intensity lambda = y + phi stays >= 0 path-by-path (y clamped at 0, phi >= 0).
    phi = cir_phi(data["times_full"], LAM, cir.kappa, LAM, cir.sigma_l, LAM)
    assert np.all(phi >= -1e-9), f"phi dipped negative; min = {phi.min():.3e}"
    lam_paths = y + phi[None, :]
    assert np.all(lam_paths >= -1e-9), "total intensity y + phi went negative"


def test_brigo_mercurio_condition_detects_violation():
    """Starting y0 > lam puts phi(0) = lam - y0 < 0: the checker must catch it, and adjust fixes it."""
    times = np.linspace(0, 10, 121)
    bad_y0 = 2.0 * LAM
    ok, min_phi, _ = brigo_mercurio_positivity(times, bad_y0, kappa=0.5, theta=LAM,
                                                sigma_l=0.08, lam=LAM)
    assert not ok and min_phi < 0
    k2, th2, sl2, y2 = adjust_params_for_positivity(bad_y0, 0.5, LAM, 0.08, LAM, times)
    assert y2 <= LAM + 1e-12
    ok2, _, _ = brigo_mercurio_positivity(times, y2, k2, th2, sl2, LAM)
    assert ok2


def test_defaults_satisfy_brigo_mercurio_on_simulation_grid(data):
    """The shipped defaults (y0 = theta = lam) keep phi >= 0 on the actual simulation grid."""
    ok, mn, _ = brigo_mercurio_positivity(data["times_full"], LAM, kappa=0.5, theta=LAM,
                                           sigma_l=0.10, lam=LAM)
    assert ok, f"phi dipped to {mn:.3e} under defaults; grid positivity failed"


# ---------------------------------------------------------------- CVA behaviour
def _cva_cir_at(data, rho: float, case: str = "Netted + collateral", sigma_l: float = 0.08) -> float:
    S, _ = pathwise_survival_cir(data["times_full"], data["z_rate"],
                                 CIRParams(sigma_l=sigma_l, rho=rho), LAM)
    main_idx = data["sim"]["main_idx"]
    S_main = S[:, main_idx]
    return cva_cir(data["cases"][case], data["D"], data["times_main"], S_main, LGD)


def test_rho_zero_matches_independent_cva(data):
    """rho = 0 (plus the CIR++ shift) reproduces the independent CVA within MC error."""
    indep = cva_independent(data["profiles"]["Netted + collateral"]["EE_disc"].to_numpy(),
                            data["times_main"], LAM, LGD)
    cir_zero = _cva_cir_at(data, rho=0.0)
    # MC tolerance: ~2% relative on CVA at 3000 paths with small sigma_l
    assert cir_zero == pytest.approx(indep, rel=0.05)


def test_rho_ordering_abc_steel(data):
    """ABC Steel is NET pay-fixed, so positive rho (more defaults when rates rise) must RAISE CVA,
    and negative rho must LOWER it. Monotone in rho across the stress range."""
    rhos = (-0.5, -0.25, 0.0, 0.25, 0.5)
    cvas = [_cva_cir_at(data, rho=r) for r in rhos]
    assert all(x < y for x, y in zip(cvas, cvas[1:])), cvas


def test_cir_cva_non_negative_and_zero_exposure_gives_zero(data):
    assert _cva_cir_at(data, rho=0.5) >= 0
    S, _ = pathwise_survival_cir(data["times_full"], data["z_rate"], CIRParams(rho=0.5), LAM)
    zero = cva_cir(np.zeros_like(data["D"]), data["D"], data["times_main"],
                   S[:, data["sim"]["main_idx"]], LGD)
    assert zero == 0.0
