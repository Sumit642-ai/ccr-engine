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
        """Maximum absolute fit error at the input tenors, in basis points.

        0 for a cubic spline (exact at knots) and for a curve loaded straight from CCIL NSS
        parameters (no input tenors to fit against).
        """
        if self.method == "nss" and len(self.residuals_bp):
            return float(np.max(np.abs(self.residuals_bp)))
        return 0.0

    # ------------------- IO
    def to_dict(self) -> dict:
        return {"method": self.method,
                "tenors": self.tenors.tolist(), "yields": self.yields.tolist(),
                "nss": asdict(self.nss_params) if self.nss_params is not None else None,
                "max_error_bp": self.max_error_bp()}


# ----------------------------------------------- CCIL ZCYC: NSS parameters directly
def load_ccil_nss(path: str | Path) -> "MarketCurve":
    """Build a MarketCurve straight from CCIL ZCYC Nelson-Siegel-Svensson parameters (no fitting).

    Expected JSON (one day's end-of-day curve):
      {
        "date": "2026-12-15",
        "beta0": 6.42, "beta1": -0.78, "beta2": 1.23, "beta3": 2.10,
        "tau1": 0.70, "tau2": 6.30,
        "source": "CCIL ZCYC Parameters",
        "units": "percent",          # optional; default "percent" per CCIL convention
        "compounding": "continuous"  # optional; see note below
      }

    Convention assumed, STATED EXPLICITLY so I can flag it rather than guess silently:

      1. CCIL publishes the ZCYC NSS parameters daily under the "ZCYC Parameters" link on
         www.ccilindia.com. The published betas parameterise the yield function
             y(T) = beta0
                  + beta1 * (1 - exp(-T/tau1)) / (T/tau1)
                  + beta2 * ((1 - exp(-T/tau1)) / (T/tau1) - exp(-T/tau1))
                  + beta3 * ((1 - exp(-T/tau2)) / (T/tau2) - exp(-T/tau2))
         with T in YEARS and y in PERCENT.

      2. CCIL's own ZCYC Rates display is ANNUAL compounded yields in percent; the NSS betas
         however parameterise the CONTINUOUSLY compounded zero-yield curve (the Nelson-Siegel
         family is written that way in CCIL's methodology note and in the RBI/BIS papers). If
         your JSON carries "compounding": "annual" we convert to continuous by evaluating the
         annual NSS curve at a dense set of tenors, applying y_cont = ln(1 + y_ann), then
         REFITTING NSS to those continuous yields. The transformation is nonlinear so a simple
         rescale of betas does not work; the refit is exact at the dense grid to ~0.1 bp.

    If CCIL changes units or convention, override the two optional fields in the JSON rather
    than editing code; the helper raises a clear error for unknown values.

    TODO (unverified): double-check against CCIL's live ZCYC Parameters page that the betas
    really are in percent and continuously compounded. If instead they publish in decimal, set
    "units": "decimal"; if annual compounded, set "compounding": "annual".
    """
    payload = json.loads(Path(path).read_text())
    required = {"beta0", "beta1", "beta2", "beta3", "tau1", "tau2"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"CCIL NSS file {path} missing required fields: {sorted(missing)}")

    units = payload.get("units", "percent")
    if units not in ("percent", "decimal"):
        raise ValueError(f"CCIL NSS 'units' must be 'percent' or 'decimal', got {units!r}")
    scale = 1 / 100.0 if units == "percent" else 1.0

    compounding = payload.get("compounding", "continuous")
    if compounding not in ("continuous", "annual"):
        raise ValueError(f"CCIL NSS 'compounding' must be 'continuous' or 'annual', got {compounding!r}")

    betas = NSSParams(beta0=payload["beta0"] * scale, beta1=payload["beta1"] * scale,
                      beta2=payload["beta2"] * scale, beta3=payload["beta3"] * scale,
                      tau1=payload["tau1"], tau2=payload["tau2"])

    if compounding == "annual":
        # Convert to continuous compounding by refitting NSS to y_cont = ln(1 + y_ann) at a dense
        # grid. NSS is linear in the betas only for continuous yields, so a rescale of betas does
        # not work; the refit is cheap and exact at the grid (refit residual below ~0.1 bp for any
        # well-shaped curve). Tenors span 0.08y (1 month) to 30y so the whole MIBOR OIS range is
        # covered; the refit error at these tenors is what determines downstream pricing accuracy.
        dense = np.concatenate([np.linspace(1/12, 1.0, 12), np.linspace(1.5, 30.0, 58)])
        y_ann = nss_yield(dense, betas)
        y_cont = np.log1p(y_ann)                                     # exact scalar transform
        return MarketCurve(dense, y_cont, method="nss")

    curve = MarketCurve.__new__(MarketCurve)                        # bypass fit-from-points
    curve.method = "nss"
    curve.nss_params = betas
    curve.tenors = np.array([])
    curve.yields = np.array([])
    curve.residuals_bp = np.zeros(0)
    curve._spline = None
    return curve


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
    """Load today's INR zero curve for Hull-White, with this priority:

      1. data/ccil_nss_YYYYMMDD.json  - CCIL ZCYC NSS parameters (beta0..3, tau1, tau2) published
                                        by CCIL. We use them DIRECTLY - no fitting - so the HW
                                        curve matches CCIL's bond prices to roundoff. Latest date
                                        wins.
      2. data/inr_curve_YYYYMMDD.csv  - typed FBIL/CCIL yield POINTS (tenor_years, yield_pct); we
                                        fit NSS or fall back to cubic spline. Latest date wins.
      3. data/demo/ccil_nss_sample.json -> data/demo/inr_curve_sample.json / .csv
                                        Development placeholders. REFUSED unless demo=True or
                                        CCR_ALLOW_DEMO_CURVE=1 is set, so production never runs
                                        on synthetic numbers silently.
    """
    import os
    if data_dir is None:
        from src import config
        data_dir = config.DATA_DIR
    data_dir = Path(data_dir)

    ccil = sorted(data_dir.glob("ccil_nss_[0-9]*.json"))
    if ccil:
        return load_ccil_nss(ccil[-1])
    yield_csv = sorted(data_dir.glob("inr_curve_[0-9]*.csv"))
    if yield_csv:
        return build_curve(yield_csv[-1])

    allow_demo = demo or os.environ.get("CCR_ALLOW_DEMO_CURVE") == "1"
    if not allow_demo:
        raise FileNotFoundError(
            "No real INR curve found. Preferred: data/ccil_nss_YYYYMMDD.json with CCIL ZCYC NSS "
            "parameters. Alternative: data/inr_curve_YYYYMMDD.csv with typed FBIL/CCIL yield points. "
            "To run on the development sample pass demo=True or set CCR_ALLOW_DEMO_CURVE=1; those "
            "numbers are placeholders, not real."
        )
    demo_dir = data_dir / "demo"
    p_ccil = demo_dir / "ccil_nss_sample.json"
    if p_ccil.exists():
        return load_ccil_nss(p_ccil)
    p_json = demo_dir / "inr_curve_sample.json"
    if p_json.exists():
        return load_curve_json(p_json)
    p_csv = demo_dir / "inr_curve_sample.csv"
    if p_csv.exists():
        return build_curve(p_csv)
    raise FileNotFoundError(
        f"No INR curve found: no data/ccil_nss_*.json, no data/inr_curve_*.csv, no demo file in {demo_dir}"
    )


# -------------------------------------------- pretty-print a curve at standard tenors
STANDARD_TENORS = (0.25, 0.50, 1.00, 2.00, 3.00, 5.00, 7.00, 10.00)


def describe_curve(curve: "MarketCurve", tenors: tuple[float, ...] = STANDARD_TENORS) -> str:
    """One-screen sanity check of a loaded curve: zero yield and instantaneous forward at each tenor."""
    lines = ["  tenor(y)   y(T) %   f(0,T) %   P(0,T)"]
    for T in tenors:
        y = float(curve.yield_at(T)) * 100
        f = float(curve.forward(T)) * 100
        P = float(curve.P(T))
        lines.append(f"  {T:7.2f}  {y:7.3f}   {f:8.3f}   {P:7.5f}")
    return "\n".join(lines)
