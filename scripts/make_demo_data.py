"""Write synthetic T-bill and USD/INR CSVs to data/ so scripts/run_results.py has something to calibrate.

Replace these with real T-bill yields and USD/INR spot when you have them: delete these files and drop
your own CSVs in data/ (any filename containing 'tbill' / 't-bill' / '91' for rates, 'usd' or 'inr'
for FX). Dates: ISO is safest. The Vasicek loader reads percent or decimal; FX is a daily spot price.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.simulate import correlated_normals, simulate_fx_gbm, simulate_vasicek


def main(dest: Path = DATA_DIR) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    # Monthly T-bill yields for 20 years: pulled around 6.8% with 1.5% vol and strong mean reversion.
    months = pd.date_range("2005-01-31", "2025-11-30", freq="ME")
    dt_month = 1 / 12
    z_rate = np.random.default_rng(12345).standard_normal((1, len(months) - 1))
    rate_path = simulate_vasicek(0.068, 0.25, 0.068, 0.012, dt_month, z_rate)[0]
    pd.DataFrame({"Date": months.strftime("%Y-%m-%d"), "Yield (%)": (rate_path * 100).round(4)}).to_csv(
        dest / "tbill_91d.csv", index=False)

    # Daily USD/INR over the same window, from a GBM correlated with the monthly rates
    bdates = pd.bdate_range("2005-01-03", "2025-12-05")
    n_steps = len(bdates) - 1
    _, z_fx = correlated_normals(1, n_steps, 0.15, seed=12346)
    monthly_rates_daily = pd.Series(rate_path, index=months).reindex(bdates, method="ffill").ffill().bfill().to_numpy()
    fx_path = simulate_fx_gbm(45.0, monthly_rates_daily[None, :], 0.025, 0.055, 1 / 250, z_fx)[0]
    pd.DataFrame({"Date": bdates.strftime("%Y-%m-%d"), "Close": fx_path.round(4)}).to_csv(
        dest / "usdinr_spot.csv", index=False)
    print(f"wrote {dest / 'tbill_91d.csv'} and {dest / 'usdinr_spot.csv'}")


if __name__ == "__main__":
    main()
