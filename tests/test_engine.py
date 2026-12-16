"""Tests for the app's compute core (src/engine.py).

Covers both book scenarios and makes sure the numbers at 10,000 paths + seed 42 match the ones
scripts/run_results.py prints to within Monte Carlo noise (exact match, actually, since the code paths
are identical and the seeds are the same).
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import config
from src.config import CRORE, LGD, CREDIT_SPREAD, MPOR_YEARS, SimulationConfig
from src.engine import compute_metrics, run_simulation, saccr_breakdown_table, trades_today_table
from src.exposure import effective_epe, epe, exposure_cases, profile, values_on_main_and_lookback
from src.cva import cva_independent, cva_wrong_way, hazard_rate
from src.revalue import build_trades, price_portfolio_vasicek, revalue_portfolio, stochastic_discount
from src.saccr import saccr_ead
from src.simulate import simulate_all


@pytest.fixture(scope="module")
def placeholder_sim() -> dict:
    """Legacy book, placeholder parameters; small-but-adequate paths for structural tests."""
    p = {**config.PLACEHOLDER}
    return run_simulation("legacy_7pct_book", p["r0"], p["a"], p["b"], p["sigma"], p["spot"],
                          p["sigma_fx"], p["r_usd"], p["rho"], n_paths=2000, seed=42)


@pytest.fixture(scope="module")
def placeholder_metrics(placeholder_sim) -> dict:
    return compute_metrics(placeholder_sim, use_collateral=True, threshold=config.CSA["threshold"],
                           mta=config.CSA["mta"], mpor_bd=10, credit_spread=CREDIT_SPREAD, lgd=LGD, beta=0.0)


# ------------------------------------------------------------ KPI structure
def test_kpis_present_for_both_scenarios():
    p = {**config.PLACEHOLDER}
    for scenario in ("at_market", "legacy_7pct_book"):
        sim = run_simulation(scenario, p["r0"], p["a"], p["b"], p["sigma"], p["spot"], p["sigma_fx"],
                             p["r_usd"], p["rho"], n_paths=1000, seed=7)
        m = compute_metrics(sim, True, config.CSA["threshold"], config.CSA["mta"], 10, CREDIT_SPREAD, LGD, 0.0)
        for key in ("v_today", "peak_ee", "peak_pfe95", "epe", "eepe", "cva", "cs01",
                    "saccr_ead_margined", "saccr_ead_unmargined", "imm_eepe", "wwr_curve",
                    "by_year", "saccr_breakdown", "trades_table"):
            assert key in m, f"{scenario}: missing {key}"
        assert set(m["cva"]) == {"No netting", "Netted", "Netted + collateral"}
        assert len(m["wwr_curve"]) == 5


def test_main_case_switches_with_collateral(placeholder_sim):
    on = compute_metrics(placeholder_sim, True, 5 * CRORE, 1 * CRORE, 10, 0.025, 0.6, 0.0)
    off = compute_metrics(placeholder_sim, False, 5 * CRORE, 1 * CRORE, 10, 0.025, 0.6, 0.0)
    assert on["main_case"] == "Netted + collateral"
    assert off["main_case"] == "Netted"
    assert on["peak_ee"][on["main_case"]] <= off["peak_ee"][off["main_case"]] + 1e-6


def test_tables_shapes(placeholder_metrics):
    br = placeholder_metrics["saccr_breakdown"]
    assert set(br.columns) == {"Unmargined", "Margined"}
    assert "EAD (margined capped at unmargined)" in br.index
    tt = placeholder_metrics["trades_table"]
    assert len(tt) == 6 and "TOTAL (netted)" in tt.index
    assert set(tt["Type"].iloc[:-1]) == {"IRS", "FXFWD"}


# ------------------------------------------------------------ match run_results.py (10k paths, seed 42)
# These numbers come from scripts/run_results.py using the same placeholder inputs. The engine must
# not introduce drift. Same seed and same code -> exact match.
# Vasicek pipeline, legacy_7pct_book, 10k paths, seed 42. Refreshed after the FX-forward strike fix:
# strikes now use the model's P_inr(0, T) rather than a flat exp(-r0 T), which shifts V today by ~0.004 cr
# on the placeholder book and nothing meaningfully elsewhere.
EXPECTED_PLACEHOLDER = {
    "v_today_cr": -0.6987,
    "peak_ee_netted_cr": 2.4286,
    "peak_ee_collat_cr": 1.6706,
    "peak_pfe95_collat_cr": 5.7839,
    "epe_collat_cr": 1.1330,
    "eepe_netted_cr": 1.1934,
    "eepe_collat_cr": 1.0529,
    "cva_no_netting_cr": 0.3194,
    "cva_netted_cr": 0.2157,
    "cva_collat_cr": 0.1772,
    "cs01_cr_bp": 0.0006,
    "cva_beta_05_cr": 0.2727,
    "cva_beta_10_cr": 0.3695,
    "saccr_unm_cr": 7.6912,
    "saccr_m_cr": 7.6912,
    "imm_eepe_collat_cr": 1.4741,
}


def test_matches_run_results_placeholder_legacy_10k_seed_42():
    """Placeholder parameters, legacy book, 10,000 paths, seed 42: the engine reproduces run_results.py."""
    p = {**config.PLACEHOLDER}
    # Pin to Vasicek: EXPECTED_PLACEHOLDER was frozen under the Vasicek pipeline. Hull-White would
    # give different (and more realistic) FX strikes via the market curve; its baseline lives in
    # the Hull-White comparison script, not in these frozen numbers.
    sim = run_simulation("legacy_7pct_book", p["r0"], p["a"], p["b"], p["sigma"], p["spot"],
                         p["sigma_fx"], p["r_usd"], p["rho"], n_paths=10000, seed=42,
                         rate_model="vasicek")
    m = compute_metrics(sim, True, config.CSA["threshold"], config.CSA["mta"], 10, CREDIT_SPREAD, LGD, 0.5)
    main = m["main_case"]

    def _cr(x: float) -> float:
        return x / CRORE

    assert _cr(m["v_today"]) == pytest.approx(EXPECTED_PLACEHOLDER["v_today_cr"], abs=1e-3)
    assert _cr(m["peak_ee"]["Netted"]) == pytest.approx(EXPECTED_PLACEHOLDER["peak_ee_netted_cr"], abs=1e-3)
    assert _cr(m["peak_ee"][main]) == pytest.approx(EXPECTED_PLACEHOLDER["peak_ee_collat_cr"], abs=1e-3)
    assert _cr(m["peak_pfe95"][main]) == pytest.approx(EXPECTED_PLACEHOLDER["peak_pfe95_collat_cr"], abs=1e-3)
    assert _cr(m["epe"][main]) == pytest.approx(EXPECTED_PLACEHOLDER["epe_collat_cr"], abs=1e-3)
    assert _cr(m["eepe"]["Netted"]) == pytest.approx(EXPECTED_PLACEHOLDER["eepe_netted_cr"], abs=1e-3)
    assert _cr(m["eepe"][main]) == pytest.approx(EXPECTED_PLACEHOLDER["eepe_collat_cr"], abs=1e-3)
    assert _cr(m["cva"]["No netting"]) == pytest.approx(EXPECTED_PLACEHOLDER["cva_no_netting_cr"], abs=1e-3)
    assert _cr(m["cva"]["Netted"]) == pytest.approx(EXPECTED_PLACEHOLDER["cva_netted_cr"], abs=1e-3)
    assert _cr(m["cva"][main]) == pytest.approx(EXPECTED_PLACEHOLDER["cva_collat_cr"], abs=1e-3)
    assert _cr(m["cs01"]) == pytest.approx(EXPECTED_PLACEHOLDER["cs01_cr_bp"], abs=1e-4)
    assert _cr(m["wwr_curve"][0.5]) == pytest.approx(EXPECTED_PLACEHOLDER["cva_beta_05_cr"], abs=1e-3)
    assert _cr(m["wwr_curve"][1.0]) == pytest.approx(EXPECTED_PLACEHOLDER["cva_beta_10_cr"], abs=1e-3)
    assert _cr(m["saccr_ead_unmargined"]) == pytest.approx(EXPECTED_PLACEHOLDER["saccr_unm_cr"], abs=1e-3)
    assert _cr(m["saccr_ead_margined"]) == pytest.approx(EXPECTED_PLACEHOLDER["saccr_m_cr"], abs=1e-3)
    assert _cr(m["imm_eepe"]) == pytest.approx(EXPECTED_PLACEHOLDER["imm_eepe_collat_cr"], abs=1e-3)


# ---------------------------------- cross-check against the underlying pricing/exposure/CVA modules
def test_engine_matches_direct_pipeline_at_market():
    """Engine output equals what you get by calling exposure/CVA/SA-CCR directly with the same trades."""
    p = {**config.PLACEHOLDER}
    scenario = "at_market"
    sim = run_simulation(scenario, p["r0"], p["a"], p["b"], p["sigma"], p["spot"], p["sigma_fx"],
                         p["r_usd"], p["rho"], n_paths=2000, seed=11)
    m = compute_metrics(sim, True, 5 * CRORE, 1 * CRORE, 10, 0.025, 0.6, 0.0)

    # Rebuild the main-case profile by hand and compare
    cases = exposure_cases(sim["v_main"], sim["v_look"], 5 * CRORE, 1 * CRORE)
    p_main = profile(cases["Netted + collateral"], sim["times"], sim["disc"])
    np.testing.assert_allclose(m["profiles"]["Netted + collateral"]["EE"], p_main["EE"])
    lam = hazard_rate(0.025, 0.6)
    assert m["cva"]["Netted + collateral"] == pytest.approx(
        cva_independent(p_main["EE_disc"].to_numpy(), sim["times"], lam, 0.6))


def test_v_today_equals_per_trade_sum_at_t0(placeholder_sim, placeholder_metrics):
    """Regression: compute_metrics['v_today'] must equal the sum of per-trade V(t=0) on the MC grid.

    This is the invariant the compare script's double-count bug violated: a portfolio-level V today
    that disagreed with the per-trade PV totals meant we were summing a column that already included
    a TOTAL row. Enforce them to match to 1e-6 cr.
    """
    v_engine = placeholder_metrics["v_today"] / CRORE
    v_sum = (placeholder_sim["values_all"][0] / CRORE).sum()
    assert v_engine == pytest.approx(v_sum, abs=1e-6)


def test_imm_eepe_equals_14_times_effective_epe(placeholder_metrics):
    main = placeholder_metrics["main_case"]
    ee = placeholder_metrics["profiles"][main]["EE"].to_numpy()
    times = placeholder_metrics["times"]
    assert placeholder_metrics["imm_eepe"] == pytest.approx(1.4 * effective_epe(ee, times))


def test_beta_zero_wwr_matches_independent_cva(placeholder_metrics):
    main = placeholder_metrics["main_case"]
    assert placeholder_metrics["wwr_curve"][0.0] == pytest.approx(placeholder_metrics["cva"][main], rel=1e-6)
