"""
Optional MySQL loader.

1. Create the database/tables using sql/schema.sql.
2. Install mysql-connector-python.
3. Set the connection values below or edit them.
4. Run:
       python src/load_to_mysql.py

This part is optional; main.py works without MySQL.
"""

import os
from pathlib import Path
import pandas as pd
import mysql.connector


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "stock_analysis"),
    )


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"


def load_table(cursor, table, df):
    columns = list(df.columns)
    placeholders = ", ".join(["%s"] * len(columns))
    col_sql = ", ".join(f"`{c}`" for c in columns)
    sql = f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders})"
    values = [
        tuple(None if pd.isna(v) else v for v in row)
        for row in df.itertuples(index=False, name=None)
    ]
    cursor.executemany(sql, values)


def main():
    conn = get_connection()
    cur = conn.cursor()

    prices = pd.read_csv(DATA_DIR / "stock_prices_daily.csv")
    companies = pd.read_csv(DATA_DIR / "stock_companies.csv")
    exchanges = pd.read_csv(DATA_DIR / "stock_exchanges.csv")
    actions = pd.read_csv(DATA_DIR / "stock_corporate_actions.csv")

    # Dates are converted to strings compatible with MySQL DATE/DATETIME.
    for frame in (prices, companies, exchanges, actions):
        for col in frame.columns:
            if "DATE" in col or col.endswith("_AT"):
                frame[col] = pd.to_datetime(frame[col], errors="coerce").astype("string")

    load_table(cur, "stock_exchanges", exchanges)
    load_table(cur, "stock_companies", companies)
    load_table(cur, "stock_prices_daily", prices)
    load_table(cur, "stock_corporate_actions", actions)

    conn.commit()
    cur.close()
    conn.close()
    print("Data loaded into MySQL successfully.")


if __name__ == "__main__":
    main()
