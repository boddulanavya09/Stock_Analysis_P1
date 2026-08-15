# Stock Analysis - P1

This is a beginner-friendly runnable version of the **Stock Analysis -
P1** project shown in the user's project screenshot.

## Technologies

-   Python
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   MySQL (optional)
-   Exception handling
-   Logging

## What this project does

1.  Reads the supplied stock CSV files.
2.  Cleans and validates daily price data.
3.  Merges price, company and exchange information.
4.  Calculates daily returns.
5.  Calculates a 5-day moving average.
6.  Calculates rolling volatility.
7.  Finds top movers and volume leaders.
8.  Creates charts.
9.  Runs a simple Linear Regression forecasting demonstration.
10. Writes errors/events to `logs/stock_analysis.log`.
11. Provides an optional MySQL schema and loader.

## Important note about the sample data

The uploaded source project contains only 25 daily price records.
Therefore the forecasting section is an **educational demonstration**,
not a reliable trading prediction system. A real forecasting project
needs a much larger historical dataset.

## How to run on Windows

### 1. Install Python

Download Python from https://www.python.org/downloads/

During installation select **Add Python to PATH**.

Check:

``` text
python --version
```

### 2. Open this project folder in VS Code

Open the folder:

``` text
Stock_Analysis_P1
```

### 3. Open Terminal

In VS Code:

``` text
Terminal -> New Terminal
```

### 4. Create a virtual environment

``` bash
python -m venv venv
```

Activate it on Windows:

``` bash
venv\Scripts\activate
```

### 5. Install packages

``` bash
python -m pip install -r requirements.txt
```

### 6. Run the project

``` bash
python main.py
```

### 7. Check results

Look inside:

``` text
outputs/
```

You will find CSV reports and PNG charts.

Look inside:

``` text
logs/
```

for the execution log.

## MySQL is optional

The Python analysis runs without MySQL.

If you want the MySQL part:

1.  Install MySQL Server and MySQL Workbench.
2.  Open `sql/schema.sql` in MySQL Workbench.
3.  Execute it.
4.  Set your MySQL password/environment variables.
5.  Run:

``` bash
python src/load_to_mysql.py
```

## Suggested interview explanation

> My project is a Stock Analysis platform that analyzes historical
> stock-market data. I used Python with Pandas for data loading and
> transformation, Matplotlib and Seaborn for visualization, MySQL for
> structured data management, exception handling and logging for
> reliability, and a simple machine-learning regression model for
> demonstrating price forecasting. The analysis includes daily returns,
> moving averages, volatility, trading volume, sector performance and
> top movers.

## Main files

-   `main.py` - project entry point
-   `src/analysis.py` - cleaning and financial metrics
-   `src/visualization.py` - charts
-   `src/forecasting.py` - ML forecasting demo
-   `src/load_to_mysql.py` - optional MySQL loader
-   `sql/schema.sql` - MySQL database/table creation
-   `data/` - supplied stock datasets
-   `outputs/` - generated reports/charts
-   `logs/` - execution logs


## Enhanced historical dataset

The original project sample had only 25 daily price rows. This enhanced version includes a larger **synthetic educational history** with:

- 10,400 daily price rows
- 20 companies
- 520 business days per company
- Date range: 2024-02-05 to 2026-01-30
- OHLC, adjusted close, volume and VWAP

The file `data/stock_prices_daily_historical.csv` contains the generated history. It is also copied to `data/stock_prices_daily.csv` so the existing project runs against the larger dataset by default. The original 25-row file is preserved as `data/stock_prices_daily_sample.csv`.

**Important:** the expanded history is synthetic, not real historical market data. It is intended for learning, testing, visualization and interview demonstrations. Do not use the forecasts for investment decisions.

## Stronger forecasting model

The original demo used a simple linear regression on date number. The enhanced version uses **Gradient Boosting Regression** to predict the next trading day's **log return**, then converts that return into a predicted close price.

Features include:

- 1, 2, 3 and 5-day lagged prices
- 1-day and 5-day returns
- 5, 10 and 20-day moving averages
- 5 and 20-day rolling volatility
- volume change
- high-low range
- open-close percentage change
- day of week and month

The model uses a chronological 80/20 train-test split, so future rows are not used to train the past. Results are written to `outputs/forecast_model_metrics.csv` and `outputs/forecast_results.csv`.

### Run the larger dataset generator again

```bash
python src/generate_historical_data.py
```

Then run:

```bash
python main.py
```


## Notebook version

`Stock_Analysis_P1_Final.ipynb` is the notebook version of the project. It uses
`data/stock_prices_daily.csv` and keeps the supplied CSV datasets in the `data/`
folder.

### Data files
- `stock_prices_daily.csv`
- `stock_prices_daily_historical.csv`
- `stock_prices_daily_sample.csv`
- `stock_companies.csv`
- `stock_corporate_actions.csv`
- `stock_exchanges.csv`
