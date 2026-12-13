"""Calibrate the simulation parameters from market data (T-bill yields and USD/INR).

Vasicek rate model:  r_{t+1} = alpha + phi * r_t + eps  (an AR(1) regression on monthly rates), from which
    a = -ln(phi) / dt,   b = alpha / (1 - phi),   sigma = std(eps) * sqrt(2a / (1 - phi^2)).
FX: volatility of daily log returns. Correlation: monthly rate changes vs monthly FX log returns.
Loaders never guess silently: if a column or a date format is ambiguous they raise an error that tells you
which argument to pass. This module does not import src.config at import time (config imports it).
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

DATE_HINTS = ("date", "month", "period", "day", "time")
RATE_HINTS = ("yield", "rate", "cut", "91", "bill", "tbill", "t-bill", "close", "value")
FX_HINTS = ("close", "rate", "price", "usd", "inr", "value", "last", "rbi", "ref")
FILE_PATTERNS = {"tbill": ("bill", "tbill", "t-bill", "t_bill", "91", "india"), "usdinr": ("usd", "inr", "fx", "rupee")}


# ------------------------------------------------------------------------------------- loading
def _read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV, trying UTF-8 then Latin-1, with whitespace-padded headers cleaned."""
    try:
        df = pd.read_csv(path, skipinitialspace=True)
    except UnicodeDecodeError:
        df = pd.read_csv(path, skipinitialspace=True, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _to_numeric(col: pd.Series) -> pd.Series:
    """Numbers stored as text ('1,234.5', '7.1%', ' - ') become floats; anything unreadable becomes NaN."""
    text = col.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


def _parse_dates(col: pd.Series, dayfirst: bool | None) -> pd.Series:
    """Parse dates. If dayfirst is None, work it out from the data: a date like 25-06-2020 can only be day-first.
    If every date is ambiguous (e.g. 03-04-2020) ask the user instead of guessing."""
    def parse(first: bool) -> pd.Series:
        return pd.to_datetime(col, errors="coerce", dayfirst=first, format="mixed")
    if dayfirst is not None:
        return parse(dayfirst)
    sample = col.dropna().astype(str).head(100)
    iso = sample.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")                    # ISO: YYYY-MM-DD is unambiguous
    if iso.mean() > 0.9:
        return pd.to_datetime(col, errors="coerce", yearfirst=True, format="mixed")
    day_first, month_first = parse(True), parse(False)
    if day_first.isna().sum() != month_first.isna().sum():
        return day_first if day_first.isna().sum() < month_first.isna().sum() else month_first
    both_valid = day_first.notna() & month_first.notna()
    if (day_first[both_valid] != month_first[both_valid]).any():
        raise ValueError("Dates are ambiguous (e.g. 03-04-2020 could be 3 April or 4 March): pass dayfirst=True or False")
    return day_first


def _pick_columns(df: pd.DataFrame, date_col: str | None, value_col: str | None, value_hints: tuple[str, ...],
                  dayfirst: bool | None) -> tuple[str, str]:
    """Find the date column and the value column, or raise an error naming the argument to pass."""
    cols = list(df.columns)
    if date_col is None:
        named = [c for c in cols if any(h in c.lower() for h in DATE_HINTS)]
        parsable = [c for c in cols if df[c].notna().any() and _to_numeric(df[c]).isna().mean() > 0.5
                    and pd.to_datetime(df[c], errors="coerce", format="mixed").notna().mean() > 0.9]
        candidates = named if len(named) == 1 else parsable
        if len(candidates) != 1:
            raise ValueError(f"Cannot tell which column is the date. Columns are {cols}: pass date_col=...")
        date_col = candidates[0]
    if value_col is None:
        numeric = [c for c in cols if c != date_col and _to_numeric(df[c]).notna().mean() > 0.5]
        if len(numeric) == 1:
            value_col = numeric[0]
        else:
            named = [c for c in numeric if any(h in c.lower() for h in value_hints)]
            if len(named) != 1:
                raise ValueError(f"Cannot tell which column holds the values. Numeric columns are {numeric} "
                                 f"(all columns {cols}): pass value_col=...")
            value_col = named[0]
    for c in (date_col, value_col):
        if c not in cols:
            raise ValueError(f"Column '{c}' not found. Columns are {cols}")
    return date_col, value_col


def _clean_series(df: pd.DataFrame, date_col: str, value_col: str, dayfirst: bool | None,
                  positive_only: bool) -> pd.Series:
    """Date-indexed float series: unreadable rows dropped, sorted, one value per date (the last one)."""
    s = pd.Series(_to_numeric(df[value_col]).to_numpy(), index=_parse_dates(df[date_col], dayfirst)).dropna()
    s = s[s.index.notna()]
    if positive_only:
        s = s[s > 0]
    s = s.sort_index()
    return s[~s.index.duplicated(keep="last")]


def _month_end(s: pd.Series) -> pd.Series:
    """Last observation of each calendar month, indexed by month end."""
    return s.resample("ME").last().dropna()


def find_csv(kind: str, data_dir: str | Path | None = None) -> Path:
    """Find the T-bill ('tbill') or USD/INR ('usdinr') CSV in data_dir (top level only; subfolders such as
    data/demo/ are IGNORED, so synthetic test data never mixes with real data)."""
    if data_dir is None:
        from src import config
        data_dir = config.DATA_DIR
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.csv"))
    hits = [f for f in files if any(p in f.stem.lower() for p in FILE_PATTERNS[kind])]
    if kind == "tbill":                                    # a name like 'usdinr' must not be mistaken for T-bill data
        hits = [f for f in hits if f not in find_csv_other(files, "usdinr")]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one {kind} CSV in {data_dir} (found {[f.name for f in files]}). "
                                f"Name it with one of {FILE_PATTERNS[kind]} or pass the path explicitly.")
    return hits[0]


def find_csv_other(files: list[Path], kind: str) -> list[Path]:
    """Files whose names match the patterns of another data kind."""
    return [f for f in files if any(p in f.stem.lower() for p in FILE_PATTERNS[kind])]


def load_tbill(path: str | Path, date_col: str | None = None, value_col: str | None = None,
               dayfirst: bool | None = None, percent: bool | None = None,
               to_continuous: bool = False) -> pd.Series:
    """Load T-bill yields from a CSV; return a monthly series (last observation of the month) as decimals.

    percent=None: if the median value is above 1, values are read as percentages (7.1 -> 0.071).
    to_continuous=True converts an annually compounded yield y into a continuously compounded rate ln(1 + y),
    which is what the model's short rate is; the default keeps the yield as given.
    """
    df = _read_csv(path)
    date_col, value_col = _pick_columns(df, date_col, value_col, RATE_HINTS, dayfirst)
    s = _clean_series(df, date_col, value_col, dayfirst, positive_only=False)
    if s.empty:
        raise ValueError(f"No usable rows in {path} (date column '{date_col}', value column '{value_col}')")
    if percent is None:
        percent = bool(s.median() > 1.0)
    if percent:
        s = s / 100.0
    if to_continuous:
        s = np.log1p(s)
    return _month_end(s).rename("tbill")


def load_usdinr(path: str | Path, date_col: str | None = None, value_col: str | None = None,
                dayfirst: bool | None = None) -> tuple[pd.Series, pd.Series]:
    """Load USD/INR from a CSV; return (monthly, daily): month-end series and the cleaned daily series."""
    df = _read_csv(path)
    date_col, value_col = _pick_columns(df, date_col, value_col, FX_HINTS, dayfirst)
    daily = _clean_series(df, date_col, value_col, dayfirst, positive_only=True)
    if daily.empty:
        raise ValueError(f"No usable rows in {path} (date column '{date_col}', value column '{value_col}')")
    return _month_end(daily).rename("usdinr"), daily.rename("usdinr")


# ---------------------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class VasicekFit:
    """Result of the Vasicek AR(1) regression. a, b, sigma are NaN if the data show no mean reversion."""
    a: float
    b: float
    sigma: float
    alpha: float
    phi: float
    resid_std: float
    se_alpha: float
    se_phi: float
    se_a: float
    se_b: float
    se_sigma: float
    n_obs: int
    mean_reverting: bool

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _consecutive_pairs(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) = (this month, next month) values, only where the next observation is exactly one month later."""
    s = s.dropna()
    months = s.index.to_period("M").asi8
    ok = np.diff(months) == 1
    return s.to_numpy()[:-1][ok], s.to_numpy()[1:][ok]


def _vasicek_from_ols(alpha: float, phi: float, resid_std: float, dt: float) -> tuple[float, float, float]:
    """Map regression output (alpha, phi, std of residuals) to Vasicek (a, b, sigma)."""
    a = -np.log(phi) / dt
    return a, alpha / (1 - phi), resid_std * np.sqrt(2 * a / (1 - phi ** 2))


def _delta_method_se(theta: np.ndarray, cov: np.ndarray, dt: float) -> np.ndarray:
    """Standard errors of (a, b, sigma) from those of (alpha, phi, resid_std), by the delta method
    (numerical derivatives of the mapping). cov is the 3x3 covariance of (alpha, phi, resid_std)."""
    jac = np.zeros((3, 3))
    for j in range(3):
        h = 1e-6 * max(abs(theta[j]), 1e-3)
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        jac[:, j] = (np.array(_vasicek_from_ols(*up, dt)) - np.array(_vasicek_from_ols(*down, dt))) / (2 * h)
    return np.sqrt(np.diag(jac @ cov @ jac.T))


def calibrate_vasicek(rates_monthly: pd.Series | np.ndarray, dt: float = 1 / 12) -> VasicekFit:
    """Fit the Vasicek model to a monthly rate series by OLS on r_{t+1} = alpha + phi * r_t + eps.

    phi < 1 means rates are pulled back towards b (speed a = -ln(phi)/dt); phi >= 1 means they wander like a
    random walk and the model cannot be calibrated, so a warning is raised and a, b, sigma are NaN.
    A pandas Series with a date index uses only consecutive months; a plain array is taken as consecutive.
    Standard errors of alpha, phi come from OLS; those of a, b, sigma from the delta method. Beware: a is
    estimated imprecisely and biased upwards on short samples (ten years of data is not much).
    """
    if isinstance(rates_monthly, pd.Series):
        x, y = _consecutive_pairs(rates_monthly)
    else:
        arr = np.asarray(rates_monthly, dtype=float)
        x, y = arr[:-1], arr[1:]
    n = len(x)
    if n < 10:
        raise ValueError(f"Need at least 10 consecutive monthly pairs to calibrate, got {n}")
    design = np.column_stack([np.ones(n), x])
    (alpha, phi), *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ np.array([alpha, phi])
    s2 = float(resid @ resid) / (n - 2)
    cov_ols = s2 * np.linalg.inv(design.T @ design)
    se_alpha, se_phi = np.sqrt(np.diag(cov_ols))
    resid_std = np.sqrt(s2)
    if not 0.0 < phi < 1.0:
        warnings.warn(f"AR(1) coefficient phi = {phi:.4f} is not in (0, 1): no mean reversion in this sample, "
                      "so Vasicek a, b and sigma cannot be calibrated (returned as NaN).", UserWarning, stacklevel=2)
        nan = float("nan")
        return VasicekFit(nan, nan, nan, float(alpha), float(phi), float(resid_std), float(se_alpha), float(se_phi),
                          nan, nan, nan, n, False)
    a, b, sigma = _vasicek_from_ols(alpha, phi, resid_std, dt)
    cov = np.zeros((3, 3))
    cov[:2, :2] = cov_ols
    cov[2, 2] = s2 / (2 * (n - 2))                          # variance of the residual std (normal errors)
    se_a, se_b, se_sigma = _delta_method_se(np.array([alpha, phi, resid_std]), cov, dt)
    return VasicekFit(float(a), float(b), float(sigma), float(alpha), float(phi), float(resid_std), float(se_alpha),
                      float(se_phi), float(se_a), float(se_b), float(se_sigma), n, True)


def calibrate_fx_vol(usdinr_daily: pd.Series | np.ndarray, periods_per_year: int | None = None) -> tuple[float, float, int]:
    """Annualised FX volatility: std of daily log returns x sqrt(250 trading days).

    Also returns an approximate standard error (sigma_fx / sqrt(2 * (n - 1)), from the normal-sample
    variance of s) and the number of log-return observations.
    """
    if periods_per_year is None:
        from src import config
        periods_per_year = config.BUSINESS_DAYS_PER_YEAR
    if isinstance(usdinr_daily, pd.Series):
        gaps = np.diff(usdinr_daily.index.values).astype("timedelta64[D]").astype(float)
        if len(gaps) and np.median(gaps) > 5:
            warnings.warn("USD/INR series does not look daily (median gap above 5 days): "
                          "pass periods_per_year matching its frequency.", UserWarning, stacklevel=2)
    log_ret = np.diff(np.log(np.asarray(usdinr_daily, dtype=float)))
    n = len(log_ret)
    sigma_fx = float(np.std(log_ret, ddof=1) * np.sqrt(periods_per_year))
    se = float(sigma_fx / np.sqrt(2 * (n - 1))) if n > 1 else float("nan")
    return sigma_fx, se, n


def _monthly_changes(s: pd.Series, log: bool) -> pd.Series:
    """Change from the previous month (log return if log), only where the previous observation is one month earlier."""
    s = s.dropna()
    months = pd.Series(s.index.to_period("M").asi8, index=s.index)
    change = np.log(s).diff() if log else s.diff()
    return change.where(months.diff() == 1).dropna()


def calibrate_correlation(rates_monthly: pd.Series, usdinr_monthly: pd.Series) -> tuple[float, float, int]:
    """Correlation between monthly changes in the rate and monthly FX log returns, on overlapping months.

    Returns (rho, standard_error, n). The large-sample SE of a Pearson correlation is sqrt((1 - rho^2) / (n - 2))
    (assuming the data are roughly normal); on a 10-year sample, SE is about 0.09 at rho = 0.
    """
    d_rate = _monthly_changes(rates_monthly, log=False)
    d_fx = _monthly_changes(usdinr_monthly, log=True)
    both = pd.concat([d_rate.rename("rate"), d_fx.rename("fx")], axis=1, join="inner")
    both.index = both.index.to_period("M")
    n = len(both)
    if n < 10:
        raise ValueError(f"Only {n} overlapping months of rate and FX changes: not enough to estimate a correlation")
    rho = float(both["rate"].corr(both["fx"]))
    se = float(np.sqrt(max(1 - rho ** 2, 0.0) / (n - 2)))
    return rho, se, n


def calibrate_all(tbill_path: str | Path | None = None, usdinr_path: str | Path | None = None,
                  r0_override: float | None = None, **tbill_kwargs) -> dict[str, float]:
    """Calibrate everything from the CSVs: r0 and spot (latest observations), a, b, sigma, sigma_fx, rho.

    If r0_override is set (e.g. because the FRED series stops months ago and you want today's RBI 91-day
    T-bill yield), it replaces the last FRED observation for r0. The historical series is still used for
    a, b and sigma. Extra keyword arguments go to load_tbill. The dict also carries standard errors
    and observation counts for the report.
    """
    tbill = load_tbill(tbill_path or find_csv("tbill"), **tbill_kwargs)
    monthly_fx, daily_fx = load_usdinr(usdinr_path or find_csv("usdinr"))
    fit = calibrate_vasicek(tbill)
    if not fit.mean_reverting:
        raise ValueError("T-bill series shows no mean reversion (phi >= 1): cannot calibrate Vasicek")
    sigma_fx, se_sigma_fx, n_fx_returns = calibrate_fx_vol(daily_fx)
    rho, se_rho, n_corr = calibrate_correlation(tbill, monthly_fx)
    r0_from_series = float(tbill.iloc[-1])
    r0 = float(r0_override) if r0_override is not None else r0_from_series
    return {"r0": r0, "a": fit.a, "b": fit.b, "sigma": fit.sigma, "spot": float(daily_fx.iloc[-1]),
            "sigma_fx": sigma_fx, "rho": rho,
            "se_a": fit.se_a, "se_b": fit.se_b, "se_sigma": fit.se_sigma,
            "se_sigma_fx": se_sigma_fx, "se_rho": se_rho,
            "r0_from_series": r0_from_series, "r0_source": "override" if r0_override is not None else "series",
            "phi": fit.phi, "n_rate_obs": fit.n_obs, "n_fx_obs": int(len(daily_fx)), "n_fx_returns": n_fx_returns,
            "n_corr": n_corr, "last_rate_date": str(tbill.index[-1].date()),
            "last_fx_date": str(daily_fx.index[-1].date())}


DATA_SOURCES = {
    "rates": {"name": "India 3-month interbank rate (OECD, monthly)",
              "source": "FRED (series INDIR3TIB01STM)",
              "url": "https://fred.stlouisfed.org/series/INDIR3TIB01STM"},
    "fx":    {"name": "USD/INR daily close",
              "source": "Yahoo Finance via yfinance (ticker USDINR=X)",
              "url": "https://finance.yahoo.com/quote/USDINR%3DX/"},
}


def save_calibration_to_json(path: str | Path, params: dict[str, float] | None = None) -> Path:
    """Dump the calibrated parameters, their standard errors and provenance to a JSON file.

    Commit this file so the app and tests run even without the raw CSVs (which may be large or have
    redistribution limits). Call site: scripts/download_data.py after a successful download.
    """
    if params is None:
        params = calibrate_all()
    payload = {
        "params": {k: params[k] for k in ("r0", "a", "b", "sigma", "sigma_fx", "rho", "spot")},
        "standard_errors": {k: params.get(f"se_{k}") for k in ("a", "b", "sigma", "sigma_fx", "rho")},
        "sample_sizes": {"n_rate_obs": params.get("n_rate_obs"), "n_fx_obs": params.get("n_fx_obs"),
                         "n_fx_returns": params.get("n_fx_returns"), "n_corr": params.get("n_corr")},
        "r0_source": params.get("r0_source"), "r0_from_series": params.get("r0_from_series"),
        "last_rate_date": params.get("last_rate_date"), "last_fx_date": params.get("last_fx_date"),
        "data_sources": DATA_SOURCES, "calibration_date": date.today().isoformat(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def _load_calibration_json(path: Path) -> dict[str, float]:
    """Read a JSON written by save_calibration_to_json and flatten it into the dict calibrated_params_from_files returns."""
    payload = json.loads(path.read_text())
    out = dict(payload["params"])
    for k, v in (payload.get("standard_errors") or {}).items():
        if v is not None:
            out[f"se_{k}"] = v
    for k, v in (payload.get("sample_sizes") or {}).items():
        if v is not None:
            out[k] = v
    for k in ("r0_source", "r0_from_series", "last_rate_date", "last_fx_date"):
        if payload.get(k) is not None:
            out[k] = payload[k]
    return out


def calibrated_params_from_files(r0_override: float | None = None) -> dict[str, float]:
    """The seven model inputs (r0, a, b, sigma, spot, sigma_fx, rho).

    Tries the raw CSVs first (full calibration, with freshly estimated standard errors). Falls back
    to data/calibrated_params.json so the app runs from a clone that has no CSVs. If r0_override is
    set, it replaces the r0 that came from either source.
    """
    from src import config
    try:
        full = calibrate_all(r0_override=r0_override)
    except FileNotFoundError:
        json_path = config.DATA_DIR / "calibrated_params.json"
        if not json_path.exists():
            raise
        full = _load_calibration_json(json_path)
        if r0_override is not None:
            full["r0"] = float(r0_override)
    return {k: full[k] for k in ("r0", "a", "b", "sigma", "spot", "sigma_fx", "rho")}


def calibration_report(params: dict[str, float] | None = None) -> pd.DataFrame:
    """Table of the old placeholders against the calibrated values, with standard errors for every parameter.

    r0 and spot have no estimator standard error; they are the latest observations (or, for r0, the override).
    """
    from src import config
    params = calibrate_all() if params is None else params
    r0_note = (f"override (FRED series ends {params.get('last_rate_date', '')} at {params.get('r0_from_series', 0) * 100:.2f}%)"
               if params.get("r0_source") == "override" else f"latest T-bill ({params.get('last_rate_date', '')})")
    notes = {"r0": r0_note, "a": f"OLS AR(1), delta-method s.e. (n = {params.get('n_rate_obs', 0)})",
             "b": "long-run mean", "sigma": "absolute rate vol per sqrt(year)",
             "sigma_fx": f"daily log-return std x sqrt(250) (n = {params.get('n_fx_returns', 0)})",
             "rho": f"monthly d(rate) vs FX log return (n = {params.get('n_corr', 0)})",
             "spot": f"latest USD/INR ({params.get('last_fx_date', '')})"}
    ses = {"a": params.get("se_a"), "b": params.get("se_b"), "sigma": params.get("se_sigma"),
           "sigma_fx": params.get("se_sigma_fx"), "rho": params.get("se_rho")}
    rows = [{"Parameter": k, "Placeholder": config.PLACEHOLDER[k], "Calibrated": params[k],
             "Std error": ses.get(k) if ses.get(k) is not None else np.nan, "Note": notes[k]}
            for k in ("r0", "a", "b", "sigma", "sigma_fx", "rho", "spot")]
    return pd.DataFrame(rows).set_index("Parameter")
