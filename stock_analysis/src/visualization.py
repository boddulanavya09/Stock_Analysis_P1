import logging
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

logger = logging.getLogger(__name__)


def create_all_charts(df: pd.DataFrame, output_dir: Path):
    sns.set_theme()

    # 1. Price trends for each ticker.
    for ticker, group in df.groupby("TICKER"):
        group = group.sort_values("TRADE_DATE")
        if len(group) < 2:
            continue

        plt.figure(figsize=(10, 5))
        plt.plot(group["TRADE_DATE"], group["CLOSE"], marker="o", label="Close")
        plt.plot(group["TRADE_DATE"], group["MA_5"], linestyle="--", label="MA-5")
        plt.title(f"{ticker} - Price Trend")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{ticker}_price_trend.png", dpi=150)
        plt.close()

    # 2. Volume by ticker.
    volume = df.groupby("TICKER", as_index=False)["VOLUME"].sum()
    volume = volume.sort_values("VOLUME", ascending=False)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=volume, x="TICKER", y="VOLUME", hue="TICKER", legend=False)
    plt.title("Total Trading Volume by Stock")
    plt.xlabel("Ticker")
    plt.ylabel("Volume")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "volume_by_stock.png", dpi=150)
    plt.close()

    # 3. Sector return comparison.
    sector = (
        df.groupby("SECTOR", as_index=False)["DAILY_RETURN_PCT"]
        .mean()
        .sort_values("DAILY_RETURN_PCT", ascending=False)
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(data=sector, x="SECTOR", y="DAILY_RETURN_PCT", hue="SECTOR", legend=False)
    plt.title("Average Daily Return by Sector")
    plt.xlabel("Sector")
    plt.ylabel("Average Daily Return (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "sector_returns.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap.
    corr = df[["OPEN", "HIGH", "LOW", "CLOSE", "ADJ_CLOSE", "VOLUME", "VWAP"]].corr()

    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f")
    plt.title("Stock Numeric Feature Correlation")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close()
