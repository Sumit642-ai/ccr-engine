"""Zero yield curve for pricing INR cashflows.

Input: a CSV with columns `tenor_years, yield_pct` typed from FBIL/CCIL (assumed CONTINUOUSLY
COMPOUNDED zero yields; change `compounding` below if these are instead annually compounded).
We fit a Nelson-Siegel-Svensson (NSS) curve, as RBI/CCIL-style curves use. If the max fit error at
the input tenors exceeds 3 bp, we fall back to a cubic spline on the input zero rates. Either way
we expose closed-form P_M(0, T) and the instantaneous forward f_M(0, t), which Hull-White needs.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares


Compounding = Literal["continuous", "annual"]


# -------------------------------------------------------------- Nelson-Siegel-Svensson
@dataclass(frozen=True)
class NSSParams:
    """Six-parameter Nelson-Siegel-Svensson fit of a zero yield curve."""
    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float


def _nss_level(t: np.ndarray, tau: float) -> np.ndarray:
    """(1 - exp(-t/tau)) / (t/tau), the NS "level" factor; returns 1 at t = 0 and -> 0 at t -> inf."""
    tau = max(tau, 1e-9)
    x = t / tau
    small = x < 1e-8
    out = np.where(small, 1.0 - x / 2.0, (1 - np.exp(-x)) / np.where(small, 1.0, x))
    return out


def nss_yield(t: np.ndarray | float, p: NSSParams) -> np.ndarray | float:
    """Zero yield y(T) under NSS: beta0 + beta1*L1 + beta2*(L1 - exp(-T/tau1)) + beta3*(L2 - exp(-T/tau2))."""
    t = np.asarray(t, dtype=float)
    l1 = _nss_level(t, p.tau1)
    l2 = _nss_level(t, p.tau2)
    tau1, tau2 = max(p.tau1, 1e-9), max(p.tau2, 1e-9)
    y = (p.beta0
         + p.beta1 * l1
         + p.beta2 * (l1 - np.exp(-t / tau1))
         + p.beta3 * (l2 - np.exp(-t / tau2)))
    return y


def nss_forward(t: np.ndarray | float, p: NSSParams) -> np.ndarray | float:
    """Instantaneous forward f(0, t) under NSS (analytic): used by Hull-White's alpha(t)."""
    t = np.asarray(t, dtype=float)
    tau1, tau2 = max(p.tau1, 1e-9), max(p.tau2, 1e-9)
    e1 = np.exp(-t / tau1)
    e2 = np.exp(-t / tau2)
    return (p.beta0
            + p.beta1 * e1
            + p.beta2 * (t / tau1) * e1
            + p.beta3 * (t / tau2) * e2)


def fit_nss(tenors: np.ndarray, yields: np.ndarray) -> tuple[NSSParams, np.ndarray]:
    """Least-squares fit of NSS; return (params, residuals in bp at each tenor)."""
    t = np.asarray(tenors, dtype=float)
    y = np.asarray(yields, dtype=float)

    def residual(theta: np.ndarray) -> np.ndarray:
        p = NSSParams(*theta)
        return nss_yield(t, p) - y

    # Starting guesses: beta0 ~ long rate, beta1 ~ short - long, tau1 ~ 2, tau2 ~ 5.
    theta0 = np.array([y[-1], y[0] - y[-1], 0.0, 0.0, 2.0, 5.0])
    bounds = ([0.0, -0.1, -0.2, -0.2, 0.05, 0.05], [0.25, 0.1, 0.2, 0.2, 30.0, 30.0])
    result = least_squares(residual, theta0, bounds=bounds, method="trf", max_nfev=5000)
    params = NSSParams(*result.x)
    residuals_bp = (nss_yield(t, params) - y) * 1e4
    return params, residuals_bp


# -------------------------------------------------------------------------- MarketCurve
class MarketCurve:
    """Market zero curve as either NSS or a cubic spline on zero yields.

    Methods:
      P(T)        - discount factor P_M(0, T) = exp(-y(T) * T)
      yield_at(T) - zero yield y(T), continuously compounded (decimal)
      forward(t)  - instantaneous forward f_M(0, t) = y(t) + t * y'(t)
    """

    def __init__(self, tenors: np.ndarray, yields: np.ndarray, *,
                 method: Literal["nss", "cubic"] = "nss") -> None:
        self.tenors = np.asarray(tenors, dtype=float)
        self.yields = np.asarray(yields, dtype=float)
        self.method = method
        if method == "nss":
            self.nss_params, self.residuals_bp = fit_nss(self.tenors, self.yields)
            self._spline = None
        else:
            self.nss_params, self.residuals_bp = None, None
            # Extend with flat ends so short- and long-end extrapolation is stable.
            self._spline = CubicSpline(self.tenors, self.yields, bc_type="natural", extrapolate=True)

    # ------------------- queries
    def yield_at(self, T: np.ndarray | float) -> np.ndarray | float:
        """Zero yield y(T) in decimal (continuous compounding)."""
        if self.method == "nss":
            return nss_yield(T, self.nss_params)
        return self._spline(np.asarray(T, dtype=float), extrapolate=True)

    def P(self, T: np.ndarray | float) -> np.ndarray | float:
        """Market discount factor P_M(0, T) = exp(-y(T) * T). T = 0 returns 1.0."""
        T = np.asarray(T, dtype=float)
        y = self.yield_at(T)
        return np.exp(-y * T)

    def forward(self, t: np.ndarray | float) -> np.ndarray | float:
        """Instantaneous forward f_M(0, t). Analytic for NSS, numerical for the cubic spline."""
        if self.method == "nss":
            return nss_forward(t, self.nss_params)
        t = np.asarray(t, dtype=float)
        dy = self._spline.derivative()(t)
        return self.yield_at(t) + t * dy

    def max_error_bp(self) -> float:
        """Maximum absolute fit error at the input tenors, in basis points."""
        if self.method == "nss":
            return float(np.max(np.abs(self.residuals_bp)))
        return 0.0                              # cubic spline is exact at the knots

    # ------------------- IO
    def to_dict(self) -> dict:
        return {"method": self.method,
                "tenors": self.tenors.tolist(), "yields": self.yields.tolist(),
                "nss": asdict(self.nss_params) if self.nss_params is not None else None,
                "max_error_bp": self.max_error_bp()}


def load_curve_csv(path: str | Path, compounding: Compounding = "continuous") -> tuple[np.ndarray, np.ndarray]:
    """Load (tenors, yields_decimal) from a CSV with columns tenor_years, yield_pct.

    `compounding` tells us how to interpret the yields. "continuous" (default) treats them directly
    as continuously compounded zero rates. "annual" first converts them via y_cont = ln(1 + y_ann).
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "tenor_years" not in df.columns or "yield_pct" not in df.columns:
        raise ValueError(f"CSV at {path} needs columns 'tenor_years' and 'yield_pct'; got {list(df.columns)}")
    df = df.dropna().sort_values("tenor_years").reset_index(drop=True)
    tenors = df["tenor_years"].to_numpy(dtype=float)
    yields = df["yield_pct"].to_numpy(dtype=float) / 100.0
    if compounding == "annual":
        yields = np.log1p(yields)
    return tenors, yields


def build_curve(path: str | Path | None = None, tenors: np.ndarray | None = None,
                yields: np.ndarray | None = None, *,
                compounding: Compounding = "continuous",
                tolerance_bp: float = 3.0) -> MarketCurve:
    """Load (or accept) tenors + yields, fit NSS first, fall back to cubic spline if the max error > 3 bp."""
    if path is not None:
        tenors, yields = load_curve_csv(path, compounding=compounding)
    if tenors is None or yields is None:
        raise ValueError("Pass either path or both tenors and yields")
    curve = MarketCurve(tenors, yields, method="nss")
    if curve.max_error_bp() > tolerance_bp:
        warnings.warn(f"NSS fit error {curve.max_error_bp():.2f} bp > {tolerance_bp:.0f} bp: "
                      "falling back to a cubic spline on zero yields.", UserWarning, stacklevel=2)
        curve = MarketCurve(tenors, yields, method="cubic")
    return curve


def save_curve_json(curve: MarketCurve, path: str | Path, source: str = "") -> Path:
    """Persist a MarketCurve as JSON. Commit this so the app and tests run without the raw CSV."""
    payload = curve.to_dict()
    payload["source"] = source
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_curve_json(path: str | Path) -> MarketCurve:
    """Round-trip load for a curve saved with save_curve_json."""
    payload = json.loads(Path(path).read_text())
    return MarketCurve(np.array(payload["tenors"]), np.array(payload["yields"]), method=payload["method"])


# ------------------------------- default curve loader for config / engine
def default_curve(data_dir: Path | None = None, *, demo: bool = False) -> MarketCurve:
    """Load today's INR zero curve for Hull-White.

    Expected layout:
      data/inr_curve_YYYYMMDD.csv    - real FBIL/CCIL yields the user has typed in; this is what the
                                       engine uses. We pick the latest-dated file matching this pattern.
      data/demo/inr_curve_sample.*   - plausible-shaped sample numbers I made up for development; they
                                       match the FORMAT of real FBIL/CCIL yields but are not real market
                                       data. The loader REFUSES to use them unless demo=True is passed
                                       (or the caller set the env var CCR_ALLOW_DEMO_CURVE=1), so the
                                       production engine never silently runs on synthetic numbers.

    Raises FileNotFoundError if no real curve is present and demo=False.
    """
    import os
    if data_dir is None:
        from src import config
        data_dir = config.DATA_DIR
    data_dir = Path(data_dir)

    # Real curves: data/inr_curve_YYYYMMDD.csv (latest date wins).
    real = sorted(data_dir.glob("inr_curve_[0-9]*.csv"))
    if real:
        return build_curve(real[-1])

    allow_demo = demo or os.environ.get("CCR_ALLOW_DEMO_CURVE") == "1"
    if not allow_demo:
        raise FileNotFoundError(
            "No real INR curve found. Add data/inr_curve_YYYYMMDD.csv with FBIL/CCIL zero yields "
            "(columns: tenor_years, yield_pct). To run on the development sample in data/demo/ "
            "pass demo=True or set CCR_ALLOW_DEMO_CURVE=1; those numbers are placeholders, not real."
        )
    demo_dir = data_dir / "demo"
    p_json = demo_dir / "inr_curve_sample.json"
    if p_json.exists():
        return load_curve_json(p_json)
    p_csv = demo_dir / "inr_curve_sample.csv"
    if p_csv.exists():
        return build_curve(p_csv)
    raise FileNotFoundError(
        f"No INR curve found: no data/inr_curve_YYYYMMDD.csv and no demo file in {demo_dir}"
    )
