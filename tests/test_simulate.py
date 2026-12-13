"""Tests for src/simulate.py (and SimulationConfig)."""
from dataclasses import replace

import numpy as np
import pytest

from src.config import SimulationConfig
from src.simulate import (correlated_normals, simulate_all, simulate_fx_gbm,
                          simulate_vasicek, vasicek_zcb)

CFG = SimulationConfig()


@pytest.fixture(scope="module")
def sim() -> dict:
    return simulate_all(CFG)


def vasicek_mean_std(cfg: SimulationConfig, T: float) -> tuple[float, float]:
    """Analytic Vasicek mean and std of r(T)."""
    mean = cfg.b + (cfg.r0 - cfg.b) * np.exp(-cfg.a * T)
    std = np.sqrt(cfg.sigma ** 2 / (2 * cfg.a) * (1 - np.exp(-2 * cfg.a * T)))
    return mean, std


def test_config_n_steps():
    assert CFG.n_steps == 120


def test_shapes_and_initial_values(sim):
    assert sim["time"].shape == (121,)
    assert sim["rates"].shape == (10_000, 121)
    assert sim["fx"].shape == (10_000, 121)
    assert sim["time"][-1] == pytest.approx(10.0)
    assert np.all(sim["rates"][:, 0] == CFG.r0)
    assert np.all(sim["fx"][:, 0] == CFG.spot)


def test_mean_rate_at_10y_matches_analytic(sim):
    # Start away from b (3% vs 7%) so mean reversion is actually tested.
    cfg = replace(CFG, r0=0.03)
    r10 = simulate_all(cfg)["rates"][:, -1]
    mean, std = vasicek_mean_std(cfg, 10.0)
    assert r10.mean() == pytest.approx(mean, abs=4 * std / np.sqrt(cfg.n_paths))
    # and the default config, where r0 = b, stays at b
    mean0, _ = vasicek_mean_std(CFG, 10.0)
    assert sim["rates"][:, -1].mean() == pytest.approx(mean0, abs=0.0007)


def test_std_rate_at_10y_matches_analytic(sim):
    _, std = vasicek_mean_std(CFG, 10.0)
    assert sim["rates"][:, -1].std() == pytest.approx(std, rel=0.03)


def test_fx_realised_vol_matches_sigma_fx(sim):
    log_ret = np.diff(np.log(sim["fx"]), axis=1)
    realised_vol = log_ret.std() / np.sqrt(CFG.dt)
    assert realised_vol == pytest.approx(CFG.sigma_fx, rel=0.03)


def test_correlated_normals_shape_mean_var_and_rho():
    z1, z2 = correlated_normals(10_000, 120, 0.2, seed=1)
    assert z1.shape == z2.shape == (10_000, 120)
    assert abs(z1.mean()) < 0.01 and z1.std() == pytest.approx(1.0, abs=0.01)
    assert np.corrcoef(z1.ravel(), z2.ravel())[0, 1] == pytest.approx(0.2, abs=0.01)


def test_correlated_normals_extreme_rho():
    z1, z2 = correlated_normals(1000, 10, 0.0, seed=1)
    assert abs(np.corrcoef(z1.ravel(), z2.ravel())[0, 1]) < 0.05


def test_simulate_vasicek_without_noise_is_deterministic():
    z = np.zeros((3, 12))
    r = simulate_vasicek(0.03, 0.15, 0.07, 0.01, 1 / 12, z)
    assert r.shape == (3, 13)
    assert np.all(r[:, 1:] > r[:, :-1])          # pulled up towards b
    assert np.all(r < 0.07)                        # but never overshoots b


def test_simulate_fx_gbm_without_noise_follows_rate_gap():
    n_steps, dt = 24, 1 / 12
    r_inr = np.full((2, n_steps + 1), 0.07)
    fx = simulate_fx_gbm(85.0, r_inr, 0.045, 0.0, dt, np.zeros((2, n_steps)))
    assert fx.shape == (2, n_steps + 1)
    assert fx[:, -1] == pytest.approx(85.0 * np.exp(0.025 * 2.0))


def test_vasicek_zcb_between_0_and_1_and_falls_with_maturity():
    maturities = [1, 2, 5, 10]
    prices = [vasicek_zcb(0.07, 0, T, 0.15, 0.07, 0.01) for T in maturities]
    assert all(0 < p < 1 for p in prices)
    assert all(p1 > p2 for p1, p2 in zip(prices, prices[1:]))


def test_vasicek_zcb_edge_cases_and_vectorisation():
    assert vasicek_zcb(0.07, 5, 5, 0.15, 0.07, 0.01) == pytest.approx(1.0)       # T = t
    assert vasicek_zcb(0.07, 0, 5, 0.15, 0.07, 0.0) == pytest.approx(np.exp(-0.35))  # no vol, r=b
    p = vasicek_zcb(np.array([0.05, 0.07, 0.09]), 0, 5, 0.15, 0.07, 0.01)
    assert p.shape == (3,) and p[0] > p[1] > p[2]                                 # higher rate, lower price


def test_same_seed_gives_identical_paths():
    a, b = simulate_all(replace(CFG, n_paths=500)), simulate_all(replace(CFG, n_paths=500))
    assert np.array_equal(a["rates"], b["rates"]) and np.array_equal(a["fx"], b["fx"])
    c = simulate_all(replace(CFG, n_paths=500, seed=7))
    assert not np.array_equal(a["rates"], c["rates"])


# ------------------------------------------------------------- lookback / union grid
from src.config import MPOR_YEARS as MPOR   # 10 / 250 years


def test_build_time_grid_without_mpor_is_monthly():
    from src.simulate import build_time_grid
    times, main_idx, look_idx = build_time_grid(10.0, 1 / 12, 0.0)
    assert len(times) == 121 and np.array_equal(main_idx, look_idx) and np.array_equal(main_idx, np.arange(121))


def test_build_time_grid_with_mpor_adds_lookback_dates():
    from src.simulate import build_time_grid
    times, main_idx, look_idx = build_time_grid(10.0, 1 / 12, MPOR)
    assert len(times) == 241                                   # 121 monthly + 120 lookbacks (t=0 has none)
    assert np.all(np.diff(times) > 0)                          # sorted, no duplicates
    assert np.allclose(times[main_idx], np.arange(121) / 12)   # monthly dates are all still there
    assert np.allclose(times[main_idx[1:]] - times[look_idx[1:]], MPOR)   # lookback = exactly one MPOR earlier
    assert look_idx[0] == main_idx[0] == 0


def test_simulate_vasicek_uneven_steps_match_even_steps_when_equal():
    z = np.random.default_rng(1).standard_normal((50, 12))
    even = simulate_vasicek(0.07, 0.15, 0.07, 0.01, 1 / 12, z)
    as_array = simulate_vasicek(0.07, 0.15, 0.07, 0.01, np.full(12, 1 / 12), z)
    assert np.array_equal(even, as_array)


def test_simulate_all_with_mpor_keeps_monthly_statistics():
    sim_u = simulate_all(replace(CFG, n_paths=20_000), mpor=MPOR)
    assert sim_u["rates"].shape == sim_u["fx"].shape == (20_000, 241)
    assert np.all(sim_u["rates"][:, 0] == CFG.r0) and np.all(sim_u["fx"][:, 0] == CFG.spot)
    r10 = sim_u["rates"][:, sim_u["main_idx"][-1]]
    mean, std = vasicek_mean_std(CFG, 10.0)
    assert r10.mean() == pytest.approx(mean, abs=4 * std / np.sqrt(20_000))
    assert r10.std() == pytest.approx(std, rel=0.03)
    again = simulate_all(replace(CFG, n_paths=20_000), mpor=MPOR)
    assert np.array_equal(sim_u["rates"], again["rates"])
