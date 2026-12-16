"""Generate the synthetic multi-counterparty book and save it to data/book/.

The book is reproducible from `seed` + today's rate model (HW + CCIL curve by default). Rerun
whenever the curve or the seed changes; commit the CSVs so the rest of the pipeline is stable.

Usage:
    venv/Scripts/python.exe -m scripts.generate_book --seed 7
"""
from __future__ import annotations

import argparse

from src import config
from src.book import BOOK_DIR, generate_book, save_book
from src.config import SimulationConfig
from src.rate_model import build_rate_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7, help="seed that fixes every synthetic draw")
    parser.add_argument("--n-cps", type=int, default=20, help="number of counterparties")
    parser.add_argument("--n-trades", type=int, default=300, help="total number of trades to generate")
    parser.add_argument("--legacy-share", type=float, default=0.20,
                        help="fraction of trades struck at legacy (off-market) rates")
    args = parser.parse_args()

    from dataclasses import replace
    cfg = replace(SimulationConfig(), rate_model=config.RATE_MODEL)   # calibrated params + default HW
    model = build_rate_model(cfg)
    print(f"Params source: {config.PARAM_SOURCE}  rate model: {cfg.rate_model}  spot: {cfg.spot:.3f}")
    book = generate_book(args.seed, model, spot=cfg.spot, r_usd=cfg.r_usd,
                         n_counterparties=args.n_cps, n_trades=args.n_trades,
                         legacy_share=args.legacy_share)
    paths = save_book(book, BOOK_DIR)
    cps, csas, tr = book["counterparties"], book["csas"], book["trades"]
    print(f"Wrote {len(cps)} counterparties, {len(csas)} CSAs, {len(tr)} trades to {BOOK_DIR}")
    for name, p in paths.items():
        print(f"  {name}: {p}")
    print("\nCounterparty mix:")
    print(cps.groupby(["sector", "rating"]).size().unstack(fill_value=0).to_string())
    print("\nCSA mix:")
    print(csas["kind"].value_counts().to_string())
    print(f"\nTrade mix: {tr['type'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
