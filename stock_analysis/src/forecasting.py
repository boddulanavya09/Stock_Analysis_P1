"""Stronger time-series forecasting module.

Model: RandomForestRegressor with lag, return, rolling-price, volatility,
and calendar features. The split is chronological to avoid future-data leakage.
"""
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)

FEATURES = [
    'lag_1', 'lag_2', 'lag_3', 'lag_5',
    'return_1', 'return_5',
    'ma_5', 'ma_10', 'ma_20',
    'volatility_5', 'volatility_20',
    'volume_change', 'high_low_pct', 'open_close_pct',
    'day_of_week', 'month'
]


def add_features(group: pd.DataFrame) -> pd.DataFrame:
    g = group.sort_values('TRADE_DATE').copy()
    close = g['CLOSE']
    g['lag_1'] = close.shift(1)
    g['lag_2'] = close.shift(2)
    g['lag_3'] = close.shift(3)
    g['lag_5'] = close.shift(5)
    g['return_1'] = close.pct_change(1)
    g['return_5'] = close.pct_change(5)
    g['ma_5'] = close.rolling(5).mean()
    g['ma_10'] = close.rolling(10).mean()
    g['ma_20'] = close.rolling(20).mean()
    g['volatility_5'] = g['return_1'].rolling(5).std()
    g['volatility_20'] = g['return_1'].rolling(20).std()
    g['volume_change'] = g['VOLUME'].pct_change()
    g['high_low_pct'] = (g['HIGH'] - g['LOW']) / g['CLOSE']
    g['open_close_pct'] = (g['CLOSE'] - g['OPEN']) / g['OPEN']
    g['day_of_week'] = g['TRADE_DATE'].dt.dayofweek
    g['month'] = g['TRADE_DATE'].dt.month
    # Target is next trading day's close.
    g['target_next_close'] = close.shift(-1)
    g['target_next_log_return'] = np.log(g['target_next_close'] / close)
    return g


def _mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100)


def train_one_ticker(group: pd.DataFrame, output_dir: Path):
    g = add_features(group)
    usable = g.dropna(subset=FEATURES + ['target_next_close', 'target_next_log_return']).reset_index(drop=True)
    if len(usable) < 150:
        return None

    split = int(len(usable) * 0.80)
    train = usable.iloc[:split]
    test = usable.iloc[split:]

    # Predict next-day log return rather than raw price. This is more appropriate
    # for financial time series because it makes the target scale-invariant.
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=5,
        loss='huber',
        random_state=42,
    )
    model.fit(train[FEATURES], train['target_next_log_return'])
    pred_return = model.predict(test[FEATURES])
    pred = test['CLOSE'].to_numpy() * np.exp(pred_return)

    # Naive baseline: tomorrow's return = 0, so tomorrow's close = today's close.
    baseline = test['CLOSE'].to_numpy()
    mae = mean_absolute_error(test['target_next_close'], pred)
    rmse = float(np.sqrt(mean_squared_error(test['target_next_close'], pred)))
    mape = _mape(test['target_next_close'], pred)
    base_mae = mean_absolute_error(test['target_next_close'], baseline)
    improvement = (1 - mae / base_mae) * 100 if base_mae else 0.0

    # One-step-ahead forecast using the latest known feature row.
    latest = g.dropna(subset=FEATURES).iloc[-1]
    next_return = float(model.predict(pd.DataFrame([latest[FEATURES].to_dict()]))[0])
    next_pred = float(latest['CLOSE'] * np.exp(next_return))

    ticker = group['TICKER'].iloc[0]
    dates = test['TRADE_DATE']
    plt.figure(figsize=(11, 5))
    plt.plot(dates, test['target_next_close'], label='Actual next-day close')
    plt.plot(dates, pred, linestyle='--', label='Gradient Boosting')
    plt.title(f'{ticker} - Gradient Boosting Next-Day Forecast')
    plt.xlabel('Date')
    plt.ylabel('Close price')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f'{ticker}_random_forest_forecast.png', dpi=150)
    plt.close()

    return {
        'ticker': ticker,
        'training_rows': len(train),
        'test_rows': len(test),
        'last_close': float(group.sort_values('TRADE_DATE')['CLOSE'].iloc[-1]),
        'predicted_next_close': next_pred,
        'mae': float(mae),
        'rmse': rmse,
        'mape_pct': mape,
        'baseline_mae': float(base_mae),
        'mae_improvement_vs_naive_pct': float(improvement),
    }


def forecast_all_eligible(df: pd.DataFrame, output_dir: Path):
    results = []
    for ticker, group in df.groupby('TICKER'):
        try:
            result = train_one_ticker(group, output_dir)
            if result:
                results.append(result)
        except Exception:
            logger.exception('Forecast failed for %s', ticker)

    if results:
        result_df = pd.DataFrame(results).sort_values('mape_pct')
        result_df.to_csv(output_dir / 'forecast_model_metrics.csv', index=False)
        result_df[['ticker', 'last_close', 'predicted_next_close', 'mape_pct']].to_csv(
            output_dir / 'forecast_results.csv', index=False
        )
    return results
