"""Exposure-model backtesting (model validation).

A validation team checks a bank's internal exposure model by running it FORWARDS in time on
historical data, using only information that was known at each test date (no look-ahead), and
comparing the forecast distribution with what the market actually did.

What we test
    Level 1 (risk factors):
        - INR short rate under Vasicek: r(t+h) | r(t) is Normal(mu(h), sigma(h)^2) in closed form.
        - USD/INR under GBM: log S(t+h) | log S(t) is Normal(log S(t) + (r - r_usd - 0.5 s_fx^2)h,
          s_fx^2 h).
    Level 2 (portfolio):
        - A static copy of ABC Steel's 5 trades revalued at d and d+h. The "simulated" distribution
          at d+h is built by sampling n_sims (r, S) pairs from the calibrated 1-factor models (with
          their calibrated correlation) and pricing the portfolio at each sample under a FLAT-rate
          Vasicek curve at that sample's r. Limitation: the term structure is reduced to a single
          short-rate factor (no curve twists), so IRS forward rates move in lock-step across tenors.
          This is enough to score the model's overall calibration on realised swap PnL but not
          enough to isolate curve-shape mis-specification.

What we report per factor / horizon / rolling test date
    PIT u = F_model(realised)                   (Uniform(0,1) when the model is correctly calibrated)
    PFE95 breach rate vs 5 % one-sided upper    (binomial p = 0.05 under H_0)
    Kupiec POF p-value (likelihood ratio)       (H_0 : true breach rate = 0.05)
    Cramer-von Mises uniformity test p-value    (H_0 : PITs are Uniform(0,1))
    Traffic light from the Kupiec p-value       (>= 0.10 green; 0.01-0.10 amber; < 0.01 red)

Overlapping windows
    Monthly test dates with an h-month horizon share (h - 1) months of future rates, so consecutive
    PITs are statistically dependent. We therefore ALWAYS report two numbers:
        overlap:     every test date, max data (biased p-values, correct point estimates).
        non-overlap: every h-th test date (unbiased p-values, fewer observations).
    The traffic light is derived from the NON-OVERLAP Kupiec p-value because that is the honest
    one; the overlap stats are shown alongside for context.

No look-ahead
    Every calibration at date d uses only data with index <= d. We filter the series inside the
    rolling loop before passing it to the calibrator, and a dedicated test asserts this invariant.

Known limitations
    (a) Vasicek, not Hull-White. We backtest the Vasicek calibration (a, b, sigma) because the
        historical CCIL ZCYC curve is not archived in this repo - we only have today's curve.
        Hull-White shares a and sigma with Vasicek but adds a time-dependent drift theta(t) fitted
        to today's curve. So this backtest validates the model's DISPERSION (volatility and
        mean-reversion speed) but not the curve-driven MEAN under Hull-White. A proper HW backtest
        would need daily/monthly archives of the CCIL ZCYC (G-sec yields at every tenor),
        currently unavailable.
    (b) FRED series is a monthly AVERAGE, not month-end. INDIR3TIB01STM reports the simple
        average of daily 3-month interbank rates within each calendar month, labelled with that
        month's first day. We align it to month-ends in the loop for convenience; the small
        timing mismatch adds a few basis points of noise at the 1m horizon and essentially none
        at 6m / 12m.
    (c) FX drift under GBM is r_INR - r_USD (CIP). The real-world USD/INR has shown a persistent
        INR-depreciation premium above CIP; PITs skew above 0.5 as a result.
    (d) L2 portfolio uses a FLAT-rate Vasicek curve at the sampled short rate (no term-structure
        factor). Curve-shape mis-specification gets folded into the model residual.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import math
import numpy as np
import pandas as pd
from scipy import stats

from src.calibrate import calibrate_fx_vol, calibrate_vasicek
from src.config import CRORE


# -------------------------------------------------------------------- utilities
def kupiec_pof(n_breaches: int, n: int, alpha: float = 0.05) -> float:
    """Likelihood-ratio POF test (Kupiec, 1995). Returns the two-sided p-value under H_0 that the
    breach rate equals alpha. Asymptotically LR ~ chi^2_1. Boundary cases (k = 0 or k = n) use the
    one-sided analytic form so we never take log(0).
    """
    if n == 0:
        return float("nan")
    k = int(n_breaches)
    if k == 0:
        LR = -2.0 * n * np.log(1 - alpha)
    elif k == n:
        LR = -2.0 * n * np.log(alpha)
    else:
        phat = k / n
        LR = -2.0 * (k * np.log(alpha) + (n - k) * np.log(1 - alpha)
                     - k * np.log(phat) - (n - k) * np.log(1 - phat))
    return float(1.0 - stats.chi2.cdf(LR, df=1))


def traffic_light(kupiec_p: float) -> str:
    """Three-zone Basel-style verdict: green safe, amber warning, red reject."""
    if kupiec_p is None or (isinstance(kupiec_p, float) and np.isnan(kupiec_p)):
        return "n/a"
    if kupiec_p >= 0.10:
        return "green"
    if kupiec_p >= 0.01:
        return "amber"
    return "red"


def verdict_phrase(light: str, n: int, min_power_n: int = 30) -> str:
    """Translate traffic light + sample size into validator-style wording.

    A green light on a short sample is NOT a pass; it is just "the null is not rejected" with
    low power. On `n < min_power_n`, green becomes "not rejected (low power)". This matters
    because a 10-observation Kupiec test cannot distinguish a correctly-sized band from one
    twice as wide: absence of evidence is not evidence of absence.
    """
    if light == "green":
        return "not rejected (low power)" if n < min_power_n else "not rejected"
    if light == "amber":
        return "flagged (amber)"
    if light == "red":
        return "rejected (red)"
    return "n/a"


def pit_uniformity(u: np.ndarray) -> tuple[float, float]:
    """Cramer-von Mises test that PITs are Uniform(0,1). Returns (statistic, p-value).

    Chosen over Anderson-Darling because scipy's `anderson` only ships critical values for a few
    named distributions (Uniform is not one); `cramervonmises` takes an arbitrary CDF callable.
    """
    u = np.asarray(u, dtype=float)
    u = u[np.isfinite(u)]
    if len(u) < 3:
        return float("nan"), float("nan")
    u = np.clip(u, 1e-12, 1 - 1e-12)
    res = stats.cramervonmises(u, stats.uniform.cdf)
    return float(res.statistic), float(res.pvalue)


# -------------------------------------------------------------------- data classes
@dataclass(frozen=True)
class FactorBacktest:
    """One-factor backtest at a single horizon. Arrays are aligned with `dates`."""
    name: str
    horizon_months: int
    dates: pd.DatetimeIndex
    realised: np.ndarray
    forecast_mean: np.ndarray
    forecast_lo: np.ndarray                     # one-sided lower 5 %
    forecast_hi: np.ndarray                     # one-sided upper 95 %
    pits: np.ndarray
    breaches: np.ndarray                        # True = realised > forecast_hi (one-sided upper 5 %)

    def non_overlap_mask(self) -> np.ndarray:
        """Boolean mask selecting non-overlapping samples: every horizon_months-th observation."""
        return np.arange(len(self.dates)) % self.horizon_months == 0

    def breach_rate_at(self, alpha: float, mask: np.ndarray | None = None) -> tuple[int, int]:
        """(breaches, n) at upper-tail level alpha. Uses PIT > 1 - alpha, which is identical to
        realised > F^{-1}(1 - alpha) because PIT = F(realised) is monotone. So one set of PITs
        reproduces breach counts at ANY confidence level without re-running the simulation.
        """
        if mask is None:
            mask = np.ones(len(self.dates), dtype=bool)
        pit = self.pits[mask]
        k = int(np.sum(pit > 1 - alpha))
        return k, int(len(pit))

    def summary(self, alpha: float = 0.05, alphas: tuple[float, ...] = (0.05, 0.025, 0.01)
                ) -> dict[str, Any]:
        """Breach rate, Kupiec p, CvM p, traffic light for both overlap and non-overlap samples.

        `alpha` is the primary level (kept for backwards compatibility). `alphas` is the full set
        of upper-tail levels to report; the default (5 %, 2.5 %, 1 %) covers the Basel ladder.
        A correctly specified model has breach rates ~ alpha at every level. A fat-tailed data
        generator typically pushes 1 % breaches UP and 5 % breaches DOWN under the same model
        (sigma gets inflated, the low-alpha tail stays fatter than Normal) — the three-level
        read makes that pattern visible.
        """
        def stats_row(mask: np.ndarray) -> dict[str, Any]:
            pit = self.pits[mask]
            n = int(len(pit))
            cvm_stat, cvm_p = pit_uniformity(pit)
            # Multi-level breach stats
            by_alpha: dict[str, dict[str, float]] = {}
            for a in alphas:
                k, _n = self.breach_rate_at(a, mask)
                p = kupiec_pof(k, _n, alpha=a)
                by_alpha[f"{(1 - a):.3f}"] = {
                    "alpha": a, "breaches": k, "breach_rate": k / _n if _n else float("nan"),
                    "kupiec_p": p, "traffic_light": traffic_light(p),
                    "verdict": verdict_phrase(traffic_light(p), _n),
                }
            # Primary alpha (first in alphas for backward compat; usually 5 %)
            primary = by_alpha[f"{(1 - alpha):.3f}"]
            return {"n": n, "breaches": primary["breaches"], "breach_rate": primary["breach_rate"],
                    "kupiec_p": primary["kupiec_p"], "cvm_stat": cvm_stat, "cvm_p": cvm_p,
                    "traffic_light": primary["traffic_light"],
                    "verdict": primary["verdict"], "by_level": by_alpha}
        return {"name": self.name, "horizon_m": self.horizon_months,
                "overlap":     stats_row(np.ones(len(self.dates), dtype=bool)),
                "non_overlap": stats_row(self.non_overlap_mask())}


# -------------------------------------------------------------------- rolling loop (rate factor)
def _month_end_at_horizon(start: pd.Timestamp, horizon_months: int) -> pd.Timestamp:
    """Month end exactly horizon_months after a month-end start date."""
    return (start + pd.DateOffset(months=horizon_months)).to_period("M").to_timestamp("M").normalize()


def rolling_rate_backtest(rate_monthly: pd.Series, horizon_months: int,
                          start: str | pd.Timestamp = "2015-01-01",
                          end: str | pd.Timestamp | None = None,
                          min_calib_obs: int = 36) -> FactorBacktest:
    """Roll the INR short-rate Vasicek backtest.

    At every test date d (month-end) at or after `start`:
      1. Re-calibrate (a, b, sigma) using only rates with index <= d (NO LOOK-AHEAD).
      2. Form the Vasicek h-step conditional distribution N(mu, var):
            mu = b + (r_d - b) * exp(-a h),   var = sigma^2 (1 - exp(-2 a h)) / (2 a)
      3. PIT = Phi((r_{d+h} - mu) / sqrt(var)).
      4. Breach = r_{d+h} > mu + 1.6449 * sqrt(var) (one-sided upper 95 %).
    """
    s = rate_monthly.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp("M").normalize()
    start_ts = pd.Timestamp(start).to_period("M").to_timestamp("M").normalize()
    end_ts = pd.Timestamp(end).to_period("M").to_timestamp("M").normalize() if end else s.index.max()

    dates, realised, mean, lo, hi, pits, breaches = ([] for _ in range(7))
    for d in s.index:
        if d < start_ts or d > end_ts:
            continue
        d_future = _month_end_at_horizon(d, horizon_months)
        if d_future not in s.index:
            continue
        train = s[s.index <= d]
        if len(train) < min_calib_obs:
            continue
        fit = calibrate_vasicek(train)
        if not fit.mean_reverting or fit.sigma <= 0:
            continue
        h_y = horizon_months / 12.0
        r_now = float(train.iloc[-1])
        mu = fit.b + (r_now - fit.b) * math.exp(-fit.a * h_y)
        var = fit.sigma ** 2 * (1 - math.exp(-2 * fit.a * h_y)) / (2 * fit.a)
        sd = math.sqrt(max(var, 0.0))
        r_fut = float(s.loc[d_future])
        if sd == 0:
            continue
        dates.append(d)
        realised.append(r_fut)
        mean.append(mu)
        hi.append(mu + stats.norm.ppf(0.95) * sd)
        lo.append(mu + stats.norm.ppf(0.05) * sd)
        pits.append(float(stats.norm.cdf(r_fut, loc=mu, scale=sd)))
        breaches.append(bool(r_fut > mu + stats.norm.ppf(0.95) * sd))
    return FactorBacktest(name="INR short rate (Vasicek)", horizon_months=horizon_months,
                          dates=pd.DatetimeIndex(dates), realised=np.array(realised),
                          forecast_mean=np.array(mean), forecast_lo=np.array(lo),
                          forecast_hi=np.array(hi), pits=np.array(pits),
                          breaches=np.array(breaches))


# -------------------------------------------------------------------- rolling loop (FX factor)
def rolling_fx_backtest(fx_daily: pd.Series, rate_monthly: pd.Series, horizon_months: int,
                        r_usd: float = 0.045,
                        start: str | pd.Timestamp = "2016-01-01",
                        end: str | pd.Timestamp | None = None,
                        min_calib_obs: int = 500) -> FactorBacktest:
    """Roll the USD/INR GBM backtest.

    At every test date d (month-end) where both the FX and rate series extend back `min_calib_obs`
    obs and forward by h months:
      1. Re-calibrate sigma_fx on the daily log returns up to d (NO LOOK-AHEAD).
      2. Set drift mu = r_d - r_usd (covered-interest-parity-style; r_usd fixed as given).
      3. log S(d+h) ~ Normal(log S_d + (mu - 0.5 sigma_fx^2) h, sigma_fx^2 h).
      4. PIT on log-realised; breach if realised S(d+h) > exp(mean + 1.6449 sigma_fx sqrt(h)).
    """
    fx = fx_daily.dropna().sort_index()
    rates = rate_monthly.dropna().sort_index()
    rates.index = pd.DatetimeIndex(rates.index).to_period("M").to_timestamp("M").normalize()
    # Month-end spot from daily series
    fx_monthly = fx.resample("ME").last().dropna()
    fx_monthly.index = pd.DatetimeIndex(fx_monthly.index).to_period("M").to_timestamp("M").normalize()
    start_ts = pd.Timestamp(start).to_period("M").to_timestamp("M").normalize()
    end_ts = pd.Timestamp(end).to_period("M").to_timestamp("M").normalize() if end else fx_monthly.index.max()

    dates, realised, mean, lo, hi, pits, breaches = ([] for _ in range(7))
    for d in fx_monthly.index:
        if d < start_ts or d > end_ts:
            continue
        d_future = _month_end_at_horizon(d, horizon_months)
        if d_future not in fx_monthly.index:
            continue
        # Training data (strictly up to d; daily for sigma, monthly for drift r)
        daily_up_to_d = fx[fx.index <= d]
        if len(daily_up_to_d) < min_calib_obs:
            continue
        rates_up_to_d = rates[rates.index <= d]
        if rates_up_to_d.empty:
            continue
        try:
            sigma_fx, _, _ = calibrate_fx_vol(daily_up_to_d)
        except Exception:
            continue
        if sigma_fx <= 0:
            continue
        h_y = horizon_months / 12.0
        s_now = float(fx_monthly.loc[d])
        s_fut = float(fx_monthly.loc[d_future])
        r_now = float(rates_up_to_d.iloc[-1])
        drift = r_now - r_usd
        log_mu = math.log(s_now) + (drift - 0.5 * sigma_fx ** 2) * h_y
        log_sd = sigma_fx * math.sqrt(h_y)
        dates.append(d)
        realised.append(s_fut)
        mean.append(math.exp(log_mu + 0.5 * log_sd ** 2))                # E[S_fut]
        hi.append(math.exp(log_mu + stats.norm.ppf(0.95) * log_sd))
        lo.append(math.exp(log_mu + stats.norm.ppf(0.05) * log_sd))
        pits.append(float(stats.norm.cdf(math.log(s_fut), loc=log_mu, scale=log_sd)))
        breaches.append(bool(s_fut > hi[-1]))
    return FactorBacktest(name="USD/INR (GBM)", horizon_months=horizon_months,
                          dates=pd.DatetimeIndex(dates), realised=np.array(realised),
                          forecast_mean=np.array(mean), forecast_lo=np.array(lo),
                          forecast_hi=np.array(hi), pits=np.array(pits),
                          breaches=np.array(breaches))


# -------------------------------------------------------------------- level 2 (portfolio)
def _abc_steel_frozen_trades() -> dict[str, dict[str, Any]]:
    """Static ABC Steel book (notionals, maturities, sides, fixed rates, strikes) used for L2.

    Trade economics are FROZEN (the legacy 7.0 / 7.2 / 7.3 % rates and hand-picked FX strikes from
    config.TRADES). That avoids re-striking the book at every test date, which would mix model
    calibration error with trade re-pricing noise.
    """
    from src import config
    return {k: dict(v) for k, v in config.TRADES.items()}


def _flat_vasicek_zcb(r: float, t: float, T: float, a: float, b: float, sigma: float) -> float:
    """Vasicek bond price P(t, T) as a function of the current short rate r. Standard closed form."""
    if T <= t:
        return 1.0
    dt = T - t
    B = (1 - math.exp(-a * dt)) / a
    A = math.exp((B - dt) * (a ** 2 * b - 0.5 * sigma ** 2) / (a ** 2) - (sigma ** 2) * (B ** 2) / (4 * a))
    return float(A * math.exp(-B * r))


def _price_swap_flat(trade: dict, r: float, a: float, b: float, sigma: float) -> float:
    """Value of an IRS at time 0 given short rate r under a flat Vasicek discount curve.

    Fixed leg: notional * fixed_rate * tau * sum of P(0, t_i).
    Floating leg: the standard par-floater identity 1 - P(0, T) when the previous reset is at 0.
    Values in rupees from the bank's point of view (pay fixed = floating leg - fixed leg).
    """
    tau = 1.0 / int(trade["freq"])
    n = int(round(trade["maturity"] * int(trade["freq"])))
    pay_times = tau * np.arange(1, n + 1)
    dfs = np.array([_flat_vasicek_zcb(r, 0.0, float(t), a, b, sigma) for t in pay_times])
    fixed_pv = trade["notional"] * trade["fixed_rate"] * tau * dfs.sum()
    float_pv = trade["notional"] * (1.0 - dfs[-1])                        # par-floater at reset
    return float(float_pv - fixed_pv) if trade["pay_fixed"] else float(fixed_pv - float_pv)


def _price_fxfwd_flat(trade: dict, r: float, spot: float, r_usd: float, a: float, b: float,
                      sigma: float) -> float:
    """Value of a USD/INR forward at time 0 given (r, spot). Same formula as revalue.py, flat r."""
    T = float(trade["maturity"])
    p_inr = _flat_vasicek_zcb(r, 0.0, T, a, b, sigma)
    val = trade["notional_usd"] * (spot * math.exp(-r_usd * T) - trade["strike"] * p_inr)
    return float(val if trade["buy_usd"] else -val)


def _portfolio_value(trades: dict[str, dict], r: float, spot: float, a: float, b: float,
                     sigma: float, r_usd: float) -> float:
    """Sum of trade values at (r, spot) under the flat Vasicek curve."""
    v = 0.0
    for t in trades.values():
        if t["type"] == "IRS":
            v += _price_swap_flat(t, r, a, b, sigma)
        else:
            v += _price_fxfwd_flat(t, r, spot, r_usd, a, b, sigma)
    return v


def rolling_portfolio_backtest(rate_monthly: pd.Series, fx_daily: pd.Series,
                               horizon_months: int, n_sims: int = 1000, seed: int = 42,
                               r_usd: float = 0.045,
                               start: str | pd.Timestamp = "2016-01-01",
                               end: str | pd.Timestamp | None = None,
                               min_calib_obs: int = 36,
                               trades: dict[str, dict] | None = None) -> FactorBacktest:
    """L2: at each test date d, MC-sample (r_{d+h}, S_{d+h}) from the calibrated joint model and
    price ABC Steel's static book on each sample; PIT = empirical CDF at realised value.

    Limitation (stated in the module docstring too): the discount curve at d+h is approximated as
    flat at the sampled short rate. Term-structure mis-specification is folded into the model.
    """
    trades = trades if trades is not None else _abc_steel_frozen_trades()
    s_r = rate_monthly.dropna().sort_index()
    s_r.index = pd.DatetimeIndex(s_r.index).to_period("M").to_timestamp("M").normalize()
    fx = fx_daily.dropna().sort_index()
    fx_m = fx.resample("ME").last().dropna()
    fx_m.index = pd.DatetimeIndex(fx_m.index).to_period("M").to_timestamp("M").normalize()
    start_ts = pd.Timestamp(start).to_period("M").to_timestamp("M").normalize()
    end_ts = pd.Timestamp(end).to_period("M").to_timestamp("M").normalize() if end else s_r.index.max()

    dates, realised, mean, lo, hi, pits, breaches = ([] for _ in range(7))
    rng = np.random.default_rng(seed)
    for d in s_r.index:
        if d < start_ts or d > end_ts:
            continue
        d_future = _month_end_at_horizon(d, horizon_months)
        if d_future not in s_r.index or d_future not in fx_m.index:
            continue
        rate_train = s_r[s_r.index <= d]
        fx_train = fx[fx.index <= d]
        if len(rate_train) < min_calib_obs or len(fx_train) < 250:
            continue
        fit = calibrate_vasicek(rate_train)
        if not fit.mean_reverting or fit.sigma <= 0:
            continue
        try:
            sigma_fx, _, _ = calibrate_fx_vol(fx_train)
        except Exception:
            continue
        # Simple correlation on overlapping monthly changes up to d.
        from src.calibrate import calibrate_correlation
        try:
            fx_m_train = fx_m[fx_m.index <= d]
            rho, _, _ = calibrate_correlation(rate_train, fx_m_train)
        except Exception:
            rho = 0.0
        h_y = horizon_months / 12.0
        r_now = float(rate_train.iloc[-1])
        s_now = float(fx_m.loc[d])
        # Sample terminal (r_{t+h}, S_{t+h}) under the 2-factor marginals + correlation.
        z = rng.standard_normal((n_sims, 2))
        z[:, 1] = rho * z[:, 0] + math.sqrt(max(1 - rho ** 2, 0.0)) * z[:, 1]
        r_mean = fit.b + (r_now - fit.b) * math.exp(-fit.a * h_y)
        r_var = fit.sigma ** 2 * (1 - math.exp(-2 * fit.a * h_y)) / (2 * fit.a)
        r_samples = r_mean + math.sqrt(max(r_var, 0.0)) * z[:, 0]
        log_mu = math.log(s_now) + (r_now - r_usd - 0.5 * sigma_fx ** 2) * h_y
        log_sd = sigma_fx * math.sqrt(h_y)
        s_samples = np.exp(log_mu + log_sd * z[:, 1])
        # Price portfolio on each sample
        v_samples = np.array([_portfolio_value(trades, float(r_s), float(s_s), fit.a, fit.b, fit.sigma, r_usd)
                              for r_s, s_s in zip(r_samples, s_samples)])
        # Realised value at (r_{d+h}, S_{d+h})
        v_real = _portfolio_value(trades, float(s_r.loc[d_future]), float(fx_m.loc[d_future]),
                                   fit.a, fit.b, fit.sigma, r_usd)
        pit = float((v_samples <= v_real).mean())
        hi_v = float(np.quantile(v_samples, 0.95))
        lo_v = float(np.quantile(v_samples, 0.05))
        dates.append(d)
        realised.append(v_real)
        mean.append(float(v_samples.mean()))
        hi.append(hi_v)
        lo.append(lo_v)
        pits.append(pit)
        breaches.append(v_real > hi_v)
    return FactorBacktest(name="ABC Steel portfolio (L2, flat-r Vasicek)", horizon_months=horizon_months,
                          dates=pd.DatetimeIndex(dates), realised=np.array(realised),
                          forecast_mean=np.array(mean), forecast_lo=np.array(lo),
                          forecast_hi=np.array(hi), pits=np.array(pits),
                          breaches=np.array(breaches))


# -------------------------------------------------------------------- top-level API
def run_backtests(rate_monthly: pd.Series, fx_daily: pd.Series,
                  horizons: Sequence[int] = (1, 3, 6, 12),
                  start: str | pd.Timestamp = "2015-01-01",
                  include_portfolio: bool = False,
                  n_sims: int = 500) -> dict[str, FactorBacktest]:
    """Run L1 (rate + FX) backtests at every horizon; optionally L2 portfolio too.

    Returns a dict keyed by "{factor}_{horizon}m", e.g. "rate_3m", "fx_12m", "portfolio_6m".
    """
    out: dict[str, FactorBacktest] = {}
    for h in horizons:
        out[f"rate_{h}m"] = rolling_rate_backtest(rate_monthly, horizon_months=h, start=start)
        out[f"fx_{h}m"] = rolling_fx_backtest(fx_daily, rate_monthly, horizon_months=h, start=start)
        if include_portfolio:
            out[f"portfolio_{h}m"] = rolling_portfolio_backtest(rate_monthly, fx_daily, horizon_months=h,
                                                                 n_sims=n_sims, start=start)
    return out


def summary_table(results: dict[str, FactorBacktest]) -> pd.DataFrame:
    """One row per (factor, horizon): non-overlap breach rate, Kupiec p, CvM p, traffic light."""
    rows = []
    for key, r in results.items():
        s = r.summary()
        no = s["non_overlap"]
        ov = s["overlap"]
        rows.append({"factor_horizon": key, "factor": s["name"], "horizon_m": s["horizon_m"],
                     "n_non_overlap": no["n"], "breach_rate_non_overlap": no["breach_rate"],
                     "kupiec_p_non_overlap": no["kupiec_p"], "cvm_p_non_overlap": no["cvm_p"],
                     "traffic_light": no["traffic_light"], "verdict": no["verdict"],
                     "n_overlap": ov["n"], "breach_rate_overlap": ov["breach_rate"],
                     "kupiec_p_overlap": ov["kupiec_p"]})
    return pd.DataFrame(rows).set_index("factor_horizon")


def multi_level_table(results: dict[str, FactorBacktest],
                      alphas: tuple[float, ...] = (0.05, 0.025, 0.01)) -> pd.DataFrame:
    """Wide table: one row per (factor, horizon) with breach rate and traffic light at every
    alpha level (95 %, 97.5 %, 99 % are the Basel ladder). Non-overlap sample.
    """
    rows = []
    for key, r in results.items():
        full = r.summary(alphas=alphas)
        s = full["non_overlap"]
        row: dict[str, Any] = {"factor_horizon": key, "factor": full["name"],
                                "horizon_m": full["horizon_m"], "n": s["n"]}
        for a in alphas:
            lvl = s["by_level"][f"{(1 - a):.3f}"]
            tag = f"{(1 - a) * 100:.1f}%"
            row[f"breach_{tag}"] = lvl["breach_rate"]
            row[f"expected_{tag}"] = a
            row[f"kupiec_p_{tag}"] = lvl["kupiec_p"]
            row[f"light_{tag}"] = lvl["traffic_light"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("factor_horizon")
