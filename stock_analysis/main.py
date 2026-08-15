"""
Stock Analysis - P1
Beginner-friendly financial analytics project.

Run:
    python main.py

It reads the supplied CSV files, cleans/merges them, calculates:
- daily returns
- moving averages
- volatility
- top gainers/losers
- sector performance
- volume analysis
- simple price forecasting for tickers with enough observations

Charts are written to the outputs/ folder.
"""

import logging
from pathlib import Path
import sys

import pandas as pd

from src.analysis import (
    load_data,
    prepare_stock_data,
    create_summary_report,
    save_analysis_tables,
)
from src.visualization import create_all_charts
from src.forecasting import forecast_all_eligible


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "stock_analysis.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def main():
    print("=" * 70)
    print("STOCK ANALYSIS - P1 | ENHANCED")
    print("=" * 70)

    try:
        logger.info("Project started")
        raw = load_data(DATA_DIR)
        df = prepare_stock_data(raw)

        print(f"\nLoaded {len(df)} daily price records.")
        print(f"Date range: {df['TRADE_DATE'].min().date()} to {df['TRADE_DATE'].max().date()}")
        print(f"Companies in price data: {df['TICKER'].nunique()}")

        print("\n--- TOP MOVERS ---")
        report = create_summary_report(df)
        print(report["top_movers"].to_string(index=False))

        print("\n--- SECTOR PERFORMANCE ---")
        print(report["sector_performance"].to_string(index=False))

        print("\n--- VOLUME LEADERS ---")
        print(report["volume_leaders"].to_string(index=False))

        save_analysis_tables(report, OUTPUT_DIR)
        create_all_charts(df, OUTPUT_DIR)

        forecasts = forecast_all_eligible(df, OUTPUT_DIR)
        if forecasts:
            print("\n--- GRADIENT BOOSTING NEXT-DAY FORECASTS ---")
            for item in forecasts:
                print(
                    f"{item['ticker']}: predicted next close = {item['predicted_next_close']:.2f} | "
                    f"MAPE={item['mape_pct']:.2f}% | "
                    f"MAE improvement vs naive={item['mae_improvement_vs_naive_pct']:.1f}%"
                )
        else:
            print("\nNo ticker has enough observations for the demo forecast.")

        print("\nCompleted successfully.")
        print(f"Open the generated files in: {OUTPUT_DIR}")
        logger.info("Project completed successfully")

    except FileNotFoundError as exc:
        logger.exception("Required file missing")
        print(f"\nERROR: {exc}")
        sys.exit(1)
    except Exception as exc:
        logger.exception("Unexpected failure")
        print(f"\nERROR: {exc}")
        print("See logs/stock_analysis.log for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
