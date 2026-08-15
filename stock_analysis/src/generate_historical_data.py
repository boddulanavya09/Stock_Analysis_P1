"""Generate a larger educational stock-history dataset from the supplied project seed data.

The generated history is SYNTHETIC, not real market data. It is intended for
learning time-series feature engineering and model evaluation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

companies = pd.read_csv(DATA / 'stock_companies.csv')
seed = pd.read_csv(DATA / 'stock_prices_daily_sample.csv')
seed['TRADE_DATE'] = pd.to_datetime(seed['TRADE_DATE'])
last_close = seed.groupby('COMPANY_ID')['CLOSE'].last().to_dict()

dates = pd.bdate_range(end='2026-01-30', periods=520)
sector_params = {
    'IT': (0.00035, 0.018), 'Financials': (0.00030, 0.015),
    'Energy': (0.00025, 0.020), 'Healthcare': (0.00028, 0.016),
    'Consumer': (0.00022, 0.014), 'Industrials': (0.00025, 0.017),
    'Telecom': (0.00018, 0.013), 'Technology': (0.00038, 0.019),
}
rng_master = np.random.default_rng(20260812)
rows, counter = [], 900000
for _, c in companies.iterrows():
    mu, sigma = sector_params.get(c['SECTOR'], (0.00025, 0.017))
    close = float(last_close.get(c['COMPANY_ID'], rng_master.uniform(120, 2800)))
    rng = np.random.default_rng(int(c['COMPANY_ID'][1:]) * 7919 + 2026)
    prev_ret = 0.0
    for i, d in enumerate(dates):
        # Add mild momentum so lag/rolling features contain predictive signal.
        innovation = rng.normal(0, sigma * 0.72) + rng.normal(0, 0.004)
        ret = mu + 0.30 * prev_ret + innovation + 0.0005 * np.sin(i / 18)
        prev_ret = ret
        close = max(5, close * np.exp(ret))
        op = close * np.exp(rng.normal(0, 0.006))
        hi = max(op, close) * (1 + abs(rng.normal(0, 0.009)))
        lo = min(op, close) * (1 - abs(rng.normal(0, 0.009)))
        vol = int(max(10000, rng.lognormal(np.log(450000), 0.35)))
        rows.append({
            'PRICE_ID': f'PX{counter}', 'TRADE_DATE': d.date(),
            'COMPANY_ID': c['COMPANY_ID'], 'EXCHANGE_ID': c['PRIMARY_EXCHANGE_ID'],
            'OPEN': round(op, 2), 'HIGH': round(hi, 2), 'LOW': round(lo, 2),
            'CLOSE': round(close, 2), 'ADJ_CLOSE': round(close, 2),
            'VOLUME': vol, 'VWAP': round((op + hi + lo + close) / 4, 2),
            'UPDATED_AT': '2026-01-31 10:00:00'
        })
        counter += 1

df = pd.DataFrame(rows)
df.to_csv(DATA / 'stock_prices_daily_historical.csv', index=False)
print(f'Created {len(df):,} rows for {df.COMPANY_ID.nunique()} companies.')
print(f'Date range: {df.TRADE_DATE.min()} to {df.TRADE_DATE.max()}')
