import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_data(data_dir: Path) -> dict:
    """Read the four supplied CSV files."""
    files = {
        "prices": data_dir / "stock_prices_daily.csv",
        "companies": data_dir / "stock_companies.csv",
        "exchanges": data_dir / "stock_exchanges.csv",
        "corporate_actions": data_dir / "stock_corporate_actions.csv",
    }

    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} file: {path}")

    data = {
        name: pd.read_csv(path)
        for name, path in files.items()
    }

    return data


def prepare_stock_data(raw: dict) -> pd.DataFrame:
    """Clean and enrich daily price data."""
    prices = raw["prices"].copy()
    companies = raw["companies"].copy()
    exchanges = raw["exchanges"].copy()

    prices["TRADE_DATE"] = pd.to_datetime(prices["TRADE_DATE"])
    companies["LISTED_SINCE"] = pd.to_datetime(companies["LISTED_SINCE"])
    exchanges["ESTABLISHED_DATE"] = pd.to_datetime(exchanges["ESTABLISHED_DATE"])

    numeric_cols = ["OPEN", "HIGH", "LOW", "CLOSE", "ADJ_CLOSE", "VOLUME", "VWAP"]
    for col in numeric_cols:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")

    # Basic data-quality checks.
    invalid_price = (
        (prices["HIGH"] < prices[["OPEN", "CLOSE"]].max(axis=1))
        | (prices["LOW"] > prices[["OPEN", "CLOSE"]].min(axis=1))
        | (prices["VOLUME"] < 0)
    )
    if invalid_price.any():
        logger.warning("%s invalid price rows found", int(invalid_price.sum()))
        prices = prices.loc[~invalid_price].copy()

    prices = prices.drop_duplicates(subset=["PRICE_ID"]).copy()
    prices = prices.sort_values(["COMPANY_ID", "TRADE_DATE"]).copy()

    # Merge company and exchange reference data.
    df = prices.merge(
        companies[
            [
                "COMPANY_ID",
                "TICKER",
                "COMPANY_NAME",
                "SECTOR",
                "INDUSTRY",
                "MARKET_CAP_BAND",
                "COUNTRY",
            ]
        ],
        on="COMPANY_ID",
        how="left",
    )

    df = df.merge(
        exchanges[["EXCHANGE_ID", "EXCHANGE_CODE", "CURRENCY", "COUNTRY"]].rename(
            columns={"COUNTRY": "EXCHANGE_COUNTRY"}
        ),
        on="EXCHANGE_ID",
        how="left",
    )

    # Financial metrics.
    df["DAILY_RETURN_PCT"] = (
        df.groupby("TICKER")["CLOSE"]
        .pct_change()
        .mul(100)
    )

    # Five-day MA is used because the supplied sample is small.
    df["MA_5"] = (
        df.groupby("TICKER")["CLOSE"]
        .transform(lambda s: s.rolling(5, min_periods=1).mean())
    )

    # Rolling volatility of returns; annualization is omitted for this small demo.
    df["VOLATILITY_5"] = (
        df.groupby("TICKER")["DAILY_RETURN_PCT"]
        .transform(lambda s: s.rolling(5, min_periods=2).std())
    )

    return df


def create_summary_report(df: pd.DataFrame) -> dict:
    """Create the main interview/demo analysis tables."""
    movers = (
        df.dropna(subset=["DAILY_RETURN_PCT"])
        .sort_values("DAILY_RETURN_PCT", ascending=False)
    )

    top_movers = pd.concat(
        [movers.head(5), movers.tail(5)]
    )[
        ["TRADE_DATE", "TICKER", "SECTOR", "CLOSE", "DAILY_RETURN_PCT", "VOLUME"]
    ].drop_duplicates()

    sector = (
        df.groupby("SECTOR", dropna=False)
        .agg(
            avg_return_pct=("DAILY_RETURN_PCT", "mean"),
            total_volume=("VOLUME", "sum"),
            latest_close=("CLOSE", "last"),
        )
        .reset_index()
        .sort_values("avg_return_pct", ascending=False)
    )

    volume = (
        df.groupby("TICKER")
        .agg(
            total_volume=("VOLUME", "sum"),
            average_volume=("VOLUME", "mean"),
            latest_close=("CLOSE", "last"),
        )
        .reset_index()
        .sort_values("total_volume", ascending=False)
        .head(10)
    )

    return {
        "top_movers": top_movers,
        "sector_performance": sector,
        "volume_leaders": volume,
    }


def save_analysis_tables(report: dict, output_dir: Path):
    report["top_movers"].to_csv(output_dir / "top_movers.csv", index=False)
    report["sector_performance"].to_csv(
        output_dir / "sector_performance.csv", index=False
    )
    report["volume_leaders"].to_csv(
        output_dir / "volume_leaders.csv", index=False
    )
