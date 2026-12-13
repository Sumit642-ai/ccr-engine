"""Download real market data into data/: India 3-month rate (FRED) and USD/INR daily (Yahoo Finance).

Run from the project root with the venv active:
    .\\venv\\Scripts\\python.exe scripts\\download_data.py

Files written:
    data/india_3m_rate.csv    - monthly India 3-month interbank rate (OECD via FRED), % per year
    data/usdinr_daily.csv     - daily USD/INR close, from 2015-01-01
File names include 'india' and 'usd'/'inr' so src/calibrate.find_csv picks them up automatically.
The old synthetic files live in data/demo/ and are ignored by the loader.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src import config
from src.calibrate import calibrate_all, save_calibration_to_json

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1) India 3-month interbank rate (OECD series INDIR3TIB01STM via FRED), monthly, in % per year
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIR3TIB01STM"
    rates = pd.read_csv(url)
    rates.columns = ["date", "rate_pct"]
    rates = rates.dropna()
    rates_path = DATA_DIR / "india_3m_rate.csv"
    rates.to_csv(rates_path, index=False)
    print(f"Rates ({rates_path.name}): {rates['date'].iloc[0]} to {rates['date'].iloc[-1]} "
          f"| rows: {len(rates):,} | last: {rates['rate_pct'].iloc[-1]:.2f}%")

    # ---- 2) USD/INR daily close from Yahoo Finance
    fx = yf.download("USDINR=X", start="2015-01-01", progress=False, auto_adjust=False)["Close"]
    fx = fx.reset_index()
    fx.columns = ["date", "usdinr"]
    fx_path = DATA_DIR / "usdinr_daily.csv"
    fx.to_csv(fx_path, index=False)
    print(f"FX    ({fx_path.name}): {fx['date'].iloc[0].date()} to {fx['date'].iloc[-1].date()} "
          f"| rows: {len(fx):,} | last spot: {float(fx['usdinr'].iloc[-1]):.2f}")
    _refresh_calibration_json()


if __name__ == "__main__":
    main()


def _refresh_calibration_json() -> None:
    """After a successful download, re-calibrate and overwrite data/calibrated_params.json.

    The JSON is what the Streamlit app reads when a clone has no raw CSVs (they are git-ignored).
    """
    params = calibrate_all(r0_override=config.R0_OVERRIDE)
    json_path = save_calibration_to_json(DATA_DIR / "calibrated_params.json", params)
    print(f"Calibrated params saved: {json_path.name} | r0 = {params['r0'] * 100:.2f}%, "
          f"b = {params['b'] * 100:.2f}%, sigma_fx = {params['sigma_fx'] * 100:.2f}%")
