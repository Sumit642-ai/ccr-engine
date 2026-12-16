"""Side-by-side table: Vasicek vs Hull-White on the SAME calibrated (a, sigma).

Fair comparison recipe:
  - Both models share the historical (a, sigma) in data/calibrated_params.json
    (what a desk calibrating once would use for either).
  - Vasicek: calibrated b, and r0 = CCIL instantaneous short rate f_M(0, 0) (so the
    two models agree on today's short rate — HW uses f_M(0, 0) by construction).
  - Hull-White: the CCIL ZCYC curve; r0 = f_M(0, 0) by construction.
  - at_market book is struck off EACH model's own par rate, which is what a desk using
    that model would do.

Prints:
  - the parameters actually used for each model, with source
  - the trade list (fixed rate, spread, strike) under each model
  - the CCIL zero curve at standard tenors
  - per-swap reconciliation PV = N * A * sign * applied_spread for both models
  - the portfolio comparison (V today, model 10y vs CCIL, peak EE, PFE95, EPE, CVA, SA-CCR EAD)

Run with CCR_ALLOW_DEMO_CURVE=1 for dev, or drop in data/ccil_nss_YYYYMMDD.json for real.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.config import CRORE, LGD, SPREAD_OVER_PAR, SimulationConfig
from src.curve import default_curve, describe_curve
from src.engine import compute_metrics, run_simulation
from src.rate_model import build_rate_model
from src.revalue import build_trades


SCENARIO = "at_market"
N_PATHS = 4000
SEED = 42


# ------------------------------------------------------------------- parameter summary
def _params_for(model_name: str, curve) -> dict:
    """Return (r0, a, b, sigma, spot, sigma_fx, r_usd, rho) for each model from calibration + CCIL.

    One source: data/calibrated_params.json for the historical params (a, b, sigma, sigma_fx, rho,
    spot) + the CCIL curve for r0 (instantaneous short f(0, 0)). Vasicek keeps its calibrated b;
    Hull-White gets the whole CCIL curve. Both use the same (a, sigma); both start at the same r0.
    """
    r0_from_curve = float(curve.forward(0.0))                # instantaneous short, matches HW
    base = SimulationConfig()                        # pulls calibrated when USE_CALIBRATED is True
    return {
        "r0":       r0_from_curve,
        "a":        base.a,
        "b":        base.b,
        "sigma":    base.sigma,
        "spot":     base.spot,
        "sigma_fx": base.sigma_fx,
        "r_usd":    base.r_usd,
        "rho":      base.rho,
        "rate_model": model_name,
    }


def _run(params: dict) -> dict:
    sim = run_simulation(SCENARIO, r0=params["r0"], a=params["a"], b=params["b"], sigma=params["sigma"],
                         spot=params["spot"], sigma_fx=params["sigma_fx"], r_usd=params["r_usd"],
                         rho=params["rho"], n_paths=N_PATHS, seed=SEED,
                         rate_model=params["rate_model"])
    metrics = compute_metrics(sim, use_collateral=True,
                              threshold=config.CSA["threshold"], mta=config.CSA["mta"],
                              mpor_bd=config.CSA["mpor_days"], credit_spread=config.CREDIT_SPREAD,
                              lgd=LGD, beta=0.0)
    return {"sim": sim, "metrics": metrics, "params": params}


# ---------------------------------------------------------------- per-swap reconciliation
def _reconcile_swaps(results: dict) -> pd.DataFrame:
    """For each at_market swap under each model: PV from the N * A * applied_spread invariant."""
    rows = []
    for name, r in results.items():
        p = r["params"]
        cfg = SimulationConfig(r0=p["r0"], a=p["a"], b=p["b"], sigma=p["sigma"], spot=p["spot"],
                               sigma_fx=p["sigma_fx"], r_usd=p["r_usd"], rho=p["rho"],
                               rate_model=p["rate_model"], n_paths=1)
        trades = build_trades(SCENARIO, cfg)
        model = build_rate_model(cfg)
        for tid in SPREAD_OVER_PAR:
            t = trades[tid]
            tau = 1.0 / int(t["freq"])
            n = int(round(t["maturity"] / tau))
            pay_times = tau * np.arange(1, n + 1)
            dfs = np.array([float(model.zcb(model.r0, 0.0, tp)) for tp in pay_times])
            annuity = tau * dfs.sum()
            par = model.par_rate(t["maturity"])
            applied_spread = t["fixed_rate"] - par                   # actually-applied, accounts for 6dp rounding
            sign = 1.0 if not t["pay_fixed"] else -1.0
            pv_cr = t["notional"] * sign * applied_spread * annuity / CRORE
            rows.append({"Model": name, "Trade": tid,
                         "Par rate (%)": par * 100,
                         "Fixed rate (%)": t["fixed_rate"] * 100,
                         "Spread (bp)": applied_spread * 1e4,
                         "Side": "pay fixed" if t["pay_fixed"] else "receive fixed",
                         "PV (cr)": pv_cr})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- banners
def _curve_banner(curve, data_dir: Path) -> None:
    ccil = sorted(data_dir.glob("ccil_nss_[0-9]*.json"))
    yc = sorted(data_dir.glob("inr_curve_[0-9]*.csv"))
    if ccil:
        payload = json.loads(ccil[-1].read_text())
        src = f"CCIL ZCYC NSS parameters: {ccil[-1].name} (date = {payload.get('date', '?')})"
    elif yc:
        src = f"Typed yield points: {yc[-1].name}"
    else:
        src = "DEMO data/demo/ccil_nss_sample.json (not real CCIL data)"
    print(f"Curve source: {src}")
    print(f"Method = {curve.method}; max fit error = {curve.max_error_bp():.2f} bp "
          "(0 when loaded directly from CCIL NSS params)")
    if curve.method == "nss" and len(curve.residuals_bp):
        for t, r in zip(curve.tenors, curve.residuals_bp):
            print(f"  T = {t:5.2f}y  residual = {r:+.2f} bp")
    print()
    print("Zero curve at standard tenors (sanity-check vs CCIL ZCYC Rates page):")
    print(describe_curve(curve))
    print()


def _parameters_banner(results: dict) -> None:
    """One table: parameters each model is using + where they came from."""
    print(f"Parameter source: {config.PARAM_SOURCE} (data/calibrated_params.json + CCIL ZCYC curve)")
    rows = {}
    for name, r in results.items():
        p = r["params"]
        rows[name] = {
            "r0 (%)":        f"{p['r0']*100:.3f} (CCIL f(0,0))",
            "a":             f"{p['a']:.4f} ({config.PARAM_SOURCE})",
            "b (%)":         (f"{p['b']*100:.3f} ({config.PARAM_SOURCE})" if name == "vasicek"
                              else "n/a (curve)"),
            "sigma":         f"{p['sigma']:.4f} ({config.PARAM_SOURCE})",
            "spot":          f"{p['spot']:.3f} ({config.PARAM_SOURCE})",
            "sigma_fx":      f"{p['sigma_fx']:.4f} ({config.PARAM_SOURCE})",
            "r_usd":         f"{p['r_usd']:.4f} (placeholder, flat)",
            "rho":           f"{p['rho']:+.4f} ({config.PARAM_SOURCE})",
            "rate_model":    name,
        }
    print(pd.DataFrame(rows).to_string())
    print()


def _par_rate_gap(results: dict, curve) -> pd.DataFrame:
    """Show the 5y and 10y par swap rate under each model, and the curve-implied par rate.

    CCIL-implied par = (1 - P_M(0, T_n)) / (tau * sum P_M(0, t_i)). Hull-White's par rate matches
    this to machine precision by construction. Vasicek's gap is the mispricing a desk using Vasicek
    would carry on a new swap.
    """
    rows = []
    for T in (5.0, 10.0):
        tau = 0.5
        n = int(round(T / tau))
        pay = tau * np.arange(1, n + 1)
        dfs_mkt = curve.P(pay)
        par_mkt = (1.0 - dfs_mkt[-1]) / (tau * dfs_mkt.sum())
        row = {"Tenor (y)": f"{T:.0f}", "CCIL par (%)": par_mkt * 100}
        for name, r in results.items():
            p = r["params"]
            cfg = SimulationConfig(r0=p["r0"], a=p["a"], b=p["b"], sigma=p["sigma"], spot=p["spot"],
                                   sigma_fx=p["sigma_fx"], r_usd=p["r_usd"], rho=p["rho"],
                                   rate_model=p["rate_model"], n_paths=1)
            par = build_rate_model(cfg).par_rate(T) * 100
            row[f"{name} par (%)"] = par
            row[f"{name} gap (bp)"] = (par - par_mkt * 100) * 100
        rows.append(row)
    return pd.DataFrame(rows)


def _trade_list_banner(results: dict) -> None:
    """Fixed rates, spreads, strikes each model actually priced."""
    for name, r in results.items():
        p = r["params"]
        cfg = SimulationConfig(r0=p["r0"], a=p["a"], b=p["b"], sigma=p["sigma"], spot=p["spot"],
                               sigma_fx=p["sigma_fx"], r_usd=p["r_usd"], rho=p["rho"],
                               rate_model=p["rate_model"], n_paths=1)
        trades = build_trades(SCENARIO, cfg)
        print(f"Trades under {name} (at_market):")
        for tid, t in trades.items():
            if t["type"] == "IRS":
                print(f"  {tid}: IRS {t['notional']/CRORE:.1f} cr, "
                      f"fixed {t['fixed_rate']*100:.4f} %, {t['maturity']}y, "
                      f"{'pay' if t['pay_fixed'] else 'receive'} fixed")
            else:
                print(f"  {tid}: FXFWD USD {t['notional_usd']/1e6:.1f} mn, "
                      f"strike {t['strike']:.4f}, {t['maturity']}y, "
                      f"{'buy' if t['buy_usd'] else 'sell'} USD")
        print()


# ---------------------------------------------------------------- main
def main() -> None:
    curve = default_curve()
    y10_market = float(curve.yield_at(10.0)) * 100
    _curve_banner(curve, config.DATA_DIR)

    results = {name: _run(_params_for(name, curve)) for name in ("vasicek", "hull_white")}

    _parameters_banner(results)
    _trade_list_banner(results)

    print("Par swap rates (5y, 10y) under each model vs the CCIL-implied par:")
    print(_par_rate_gap(results, curve).round(4).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    print("Per-swap reconciliation (at_market, PV = N * A * applied_spread, pay-fixed sign):")
    recon = _reconcile_swaps(results)
    print(recon.round(4).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    # Per-trade V today, taken from the MC pipeline (deterministic at t = 0, since all paths start equal)
    per_trade = {}
    for name, r in results.items():
        v0_cr = r["sim"]["values_all"][0] / CRORE                    # (n_trades,)
        per_trade[name] = {tid: float(v0_cr[j]) for j, tid in enumerate(r["sim"]["ids"])}
    df_trades = pd.DataFrame(per_trade).round(4)
    df_trades.loc["TOTAL (netted)"] = df_trades.sum()
    df_trades.index.name = "Trade"

    # 10y yields
    y10_models = {}
    for name, r in results.items():
        model = build_rate_model(SimulationConfig(**{k: r["params"][k] for k in (
            "r0", "a", "b", "sigma", "spot", "sigma_fx", "r_usd", "rho", "rate_model")}, n_paths=1))
        y10_models[name] = -np.log(float(model.zcb(model.r0, 0.0, 10.0))) / 10.0 * 100

    print(f"Market 10y zero yield (CCIL curve):  {y10_market:.3f}%")
    for name, y in y10_models.items():
        tag = "  (matches market exactly by fit)" if name == "hull_white" else ""
        print(f"{name:>12s} model-implied 10y yield: {y:.3f}%{tag}")
    print()

    print("Per-trade value today (crore, bank's view):")
    print(df_trades.to_string(float_format=lambda x: f"{x:.4f}"))
    print()

    # Portfolio comparison. V today comes from the ENGINE's own number (= reconciliation total),
    # not from summing df_trades (which would double-count the TOTAL row).
    portfolio = pd.DataFrame({name: {
        "V today (cr)":    r["metrics"]["v_today"] / CRORE,
        "Peak EE (cr)":    r["metrics"]["peak_ee"][r["metrics"]["main_case"]] / CRORE,
        "Peak PFE95 (cr)": r["metrics"]["peak_pfe95"][r["metrics"]["main_case"]] / CRORE,
        "EPE (cr)":        r["metrics"]["epe"][r["metrics"]["main_case"]] / CRORE,
        "CVA (cr)":        r["metrics"]["cva"][r["metrics"]["main_case"]] / CRORE,
        "CS01 (Rs/bp)":    r["metrics"]["cs01"],
        "SA-CCR EAD (cr)": r["metrics"]["saccr_ead_margined"] / CRORE,
    } for name, r in results.items()})

    # Reconciliation guard: engine V today must equal the raw per-trade sum at t=0.
    # (df_trades is rounded for display, so compare against the unrounded MC values_all[0] sum.)
    for name, r in results.items():
        v_engine_cr = r["metrics"]["v_today"] / CRORE
        v_sum_cr = float(r["sim"]["values_all"][0].sum()) / CRORE
        assert abs(v_engine_cr - v_sum_cr) < 1e-6, (
            f"{name}: engine V today ({v_engine_cr:.6f}) != per-trade sum ({v_sum_cr:.6f})")

    print("Portfolio metrics (at_market book, collateralised, beta = 0):")
    print(portfolio.round(4).to_string(float_format=lambda x: f"{x:.4f}"))

    print(
        "\nReading this: Hull-White reprices the whole CCIL curve exactly, so its model-implied 10y "
        "yield equals the market's and its at_market book is worth N * A * spread. Vasicek shares the "
        "same (a, sigma) and starts from the same instantaneous short f(0, 0), but drifts r towards its calibrated b, "
        "so long-dated discount factors differ from the curve. T3 (10y pay-fixed) is where this shows "
        "up most: HW's upward-sloping forwards mean larger expected floating payouts and a higher EE."
    )


if __name__ == "__main__":
    main()
