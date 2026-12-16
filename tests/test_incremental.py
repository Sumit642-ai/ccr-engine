"""Tests for incremental CVA, pre-deal pricing and trade-level CVA allocation (src/incremental.py)."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from src import config
from src.book import BOOK_DIR, csa_for, load_book, trades_dict_for
from src.config import CRORE, MPOR_YEARS, SimulationConfig
from src.cva import cva_independent, hazard_rate
from src.exposure import collateral_balance, exposure_collateralised, profile
from src.incremental import (allocate_cva_marginal, cva_charge_bp, incremental_cva,
                             pre_deal_quote, standalone_cva)
from src.rate_model import build_rate_model
from src.revalue import stochastic_discount
from src.simulate import simulate_all


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def cfg():
    """Small HW config so paths are cheap but numbers are still meaningful."""
    return replace(SimulationConfig(), rate_model=config.RATE_MODEL, n_paths=1000, seed=7)


@pytest.fixture(scope="module")
def book_on_disk():
    return load_book(BOOK_DIR)


@pytest.fixture(scope="module")
def sim(cfg):
    """One simulation shared by every test (common random numbers)."""
    return simulate_all(cfg, mpor=MPOR_YEARS)


@pytest.fixture(scope="module")
def abc_setup(cfg, book_on_disk):
    """ABC Steel's trades, CSA and credit inputs — the obvious test counterparty."""
    trades = trades_dict_for("CP01", book_on_disk["trades"])
    csa = csa_for("CP01", book_on_disk["csas"])
    meta = book_on_disk["counterparties"].set_index("cp_id").loc["CP01"]
    spread = float(meta["credit_spread_bp"]) / 10_000.0
    lgd = 1.0 - float(meta["recovery"])
    return {"trades": trades, "csa": csa, "spread": spread, "lgd": lgd}


# ------------------------------------------------------------------ 1. offsetting trade
def test_offsetting_trade_has_negative_incremental_cva(cfg, sim, abc_setup):
    """A new trade that is the exact opposite of an existing trade must REDUCE book CVA."""
    trades = abc_setup["trades"]
    # Take T1 (100 cr, 5y, pay-fixed 7.0%) and build its exact mirror image.
    t1 = trades["CP01_T1"]
    mirror = {**t1, "pay_fixed": not t1["pay_fixed"]}
    quote = incremental_cva(trades, mirror, sim, cfg, abc_setup["csa"],
                             abc_setup["spread"], abc_setup["lgd"])
    assert quote["incremental"] < 0.0, (
        f"a mirror of T1 should REDUCE CVA, got incremental = {quote['incremental']/CRORE:.4f} cr")
    # Netting benefit >= standalone (the mirror is pure hedge for this netting set).
    assert quote["netting_benefit"] >= quote["standalone"] - 1e-9


# ------------------------------------------------------------------ 2. empty netting set
def test_incremental_cva_equals_standalone_when_no_existing_trades(cfg, sim, book_on_disk):
    """For a CP with nothing on the book, incremental CVA == standalone CVA."""
    csa = csa_for("CP01", book_on_disk["csas"])
    meta = book_on_disk["counterparties"].set_index("cp_id").loc["CP01"]
    spread = float(meta["credit_spread_bp"]) / 10_000.0
    lgd = 1.0 - float(meta["recovery"])
    new = {"type": "IRS", "notional": 50 * CRORE, "fixed_rate": 0.070, "maturity": 5.0,
           "pay_fixed": True, "freq": 2}
    quote = incremental_cva({}, new, sim, cfg, csa, spread, lgd)
    assert quote["base"] == pytest.approx(0.0, abs=1e-6)
    assert quote["incremental"] == pytest.approx(quote["standalone"], rel=1e-10, abs=1e-6)
    assert quote["netting_benefit"] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ 3. allocations sum exactly
def test_marginal_allocations_sum_to_netting_set_cva(cfg, sim, abc_setup):
    """Trade-level marginal CVA must add up (1e-9 relative) to the standard netting-set CVA."""
    trades = abc_setup["trades"]
    alloc = allocate_cva_marginal(trades, sim, cfg, abc_setup["csa"],
                                   abc_setup["spread"], abc_setup["lgd"])
    total_alloc = sum(alloc.values())

    # Independent CVA of the netting set using the same paths/CSA
    model = build_rate_model(cfg)
    from src.incremental import _netted_values, _cva_from_net
    v_net = _netted_values(trades, sim, cfg, model)
    cva_set, _, _ = _cva_from_net(v_net, sim, abc_setup["csa"],
                                   abc_setup["spread"], abc_setup["lgd"])
    assert total_alloc == pytest.approx(cva_set, rel=1e-9, abs=1e-6), (
        f"allocations summed to {total_alloc:.6f}, netting-set CVA is {cva_set:.6f}")


# ------------------------------------------------------------------ 4. CRN lowers variance
def test_common_random_numbers_reduce_variance_vs_independent_seeds(cfg, book_on_disk, abc_setup):
    """The std of incremental CVA across repeated seeds must be far smaller when the SAME paths
    are used for base and with-new (common random numbers) than with INDEPENDENT seeds each run.

    We draw several seeds, compute incremental CVA two ways, and compare the empirical std.
    """
    trades = abc_setup["trades"]
    new = {"type": "IRS", "notional": 25 * CRORE, "fixed_rate": 0.072, "maturity": 5.0,
           "pay_fixed": True, "freq": 2}
    seeds = [11, 23, 37, 51, 73, 97, 113, 131]

    crn_values = []
    indep_values = []
    for s in seeds:
        c1 = replace(cfg, seed=s, n_paths=500)                          # one simulation, both CVAs on it
        sim1 = simulate_all(c1, mpor=MPOR_YEARS)
        inc_crn = incremental_cva(trades, new, sim1, c1, abc_setup["csa"],
                                   abc_setup["spread"], abc_setup["lgd"])["incremental"]
        crn_values.append(inc_crn / CRORE)
        # Independent seeds for base and with-new: no CRN.
        c_base = replace(cfg, seed=s, n_paths=500)
        c_new = replace(cfg, seed=s + 10_000, n_paths=500)
        sim_base = simulate_all(c_base, mpor=MPOR_YEARS)
        sim_new = simulate_all(c_new, mpor=MPOR_YEARS)
        base = incremental_cva(trades, new, sim_base, c_base, abc_setup["csa"],
                                abc_setup["spread"], abc_setup["lgd"])["base"]
        with_new = incremental_cva(trades, new, sim_new, c_new, abc_setup["csa"],
                                    abc_setup["spread"], abc_setup["lgd"])["with_new"]
        indep_values.append((with_new - base) / CRORE)

    std_crn = float(np.std(crn_values))
    std_ind = float(np.std(indep_values))
    print(f"\n[CRN variance] std_crn = {std_crn:.6f} cr; std_indep = {std_ind:.6f} cr "
          f"(ratio = {std_ind/max(std_crn, 1e-12):.1f}x)")
    assert std_crn < 0.3 * std_ind, (
        f"CRN should cut incremental-CVA std by >3x; got std_crn={std_crn:.6f}, "
        f"std_indep={std_ind:.6f}")


# ------------------------------------------------------------------ 5. pre-deal quote under 5s on cached paths
def test_pre_deal_quote_under_five_seconds_on_cached_paths(cfg, sim, abc_setup):
    """Given pre-simulated paths, a full pre-deal quote (standalone, incremental, bp/yr) must
    finish in under 5 seconds — this is what makes it usable by a sales desk."""
    new = {"type": "IRS", "notional": 30 * CRORE, "fixed_rate": 0.072, "maturity": 5.0,
           "pay_fixed": True, "freq": 2}
    t0 = time.perf_counter()
    quote = pre_deal_quote(abc_setup["trades"], new, sim, cfg, abc_setup["csa"],
                            abc_setup["spread"], abc_setup["lgd"])
    dt = time.perf_counter() - t0
    assert dt < 5.0, f"pre_deal_quote took {dt:.2f}s on cached paths (budget 5s)"
    # Sanity: it returned a running bp charge of plausible magnitude (<1000 bp).
    assert abs(quote["charge_bp"]) < 1000.0, f"implausible charge_bp = {quote['charge_bp']:.2f}"
    assert quote["charge_bp_kind"] == "running"


# ------------------------------------------------------------------ 6. standalone + incremental sanity
def test_standalone_cva_is_positive_for_a_new_irs(cfg, sim, abc_setup):
    """A new ordinary pay-fixed IRS with no CSA relief can't give a NEGATIVE standalone CVA."""
    new = {"type": "IRS", "notional": 50 * CRORE, "fixed_rate": 0.070, "maturity": 5.0,
           "pay_fixed": True, "freq": 2}
    stand = standalone_cva(new, sim, cfg, abc_setup["csa"], abc_setup["spread"], abc_setup["lgd"])
    assert stand >= 0.0
