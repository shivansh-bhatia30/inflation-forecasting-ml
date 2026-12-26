# Forecasting Indian CPI Inflation: Machine Learning vs an Econometric Benchmark

Can machine learning forecast India's headline CPI inflation better than a classic autoregressive model? This project compares Random Forest and XGBoost with an AR(p) benchmark and a naive forecast, using a **walk-forward test**: each month is forecast using only data available before it, as an RBI or bank economist would in real time.

## Data
`data/cpi.csv`: All-India CPI (Combined, base 2012 = 100) monthly index levels for General, Food & beverages and Fuel & light, January 2013 to December 2025, from MOSPI's eSankhyiki portal (esankhyiki.mospi.gov.in). Any extra column added to the CSV (e.g. `brent`, `inr_usd`, `repo_rate`) is lagged and used as a feature automatically.

## Features: why each one matters (econ intuition)
| Feature | Intuition |
|---|---|
| Inflation lags 1–12 | Inflation is persistent (expectations, indexation) |
| Food inflation lags | Food is about 46% of the CPI basket and the main source of shocks (vegetables, monsoon) |
| Fuel inflation lags | Energy costs pass through to other prices |
| Month-on-month momentum | Recent price pressure not yet visible in y-o-y figures |
| **Base effect** | Last year's m-o-m change for this month. A spike a year ago mechanically lowers y-o-y inflation now |
| Calendar month | Seasonality (the vegetable-price cycle) |

## Models
- **Naive:** next month = this month
- **AR(p):** OLS on own lags, p chosen by AIC (the econometric benchmark)
- **Random Forest** and **XGBoost** on all features

## Results
**Data:** All-India CPI (Combined, base 2012 = 100), General, Food & beverages and Fuel & light indices, Jan 2013 to Dec 2025, downloaded from MOSPI's eSankhyiki portal (esankhyiki.mospi.gov.in). Year-on-year inflation computed from the indices matches MOSPI's own published inflation figures exactly, in all 142 months where both exist.

Walk-forward test over the last 36 months (**Jan 2023 to Dec 2025**), forecasting next month's y-o-y CPI inflation:

| Model | RMSE (pp) | MAE (pp) | Direction correct | RMSE vs AR |
|---|---|---|---|---|
| Naive (last month) | 0.843 | 0.632 | – | +10.3% |
| **AR(p), p chosen by AIC** | **0.764** | **0.571** | 61.1% | – |
| Random Forest | 0.855 | 0.668 | 55.6% | +11.9% |
| XGBoost | 0.804 | 0.627 | **63.9%** | +5.2% |

**Findings**
- **The simple AR benchmark wins on accuracy.** XGBoost comes within 5% of it and Random Forest does worse than the naive forecast. With about 130 monthly observations, flexible ML models don't have enough data to beat a well-specified linear model.
- **XGBoost calls the direction of change best** (64% of months vs 61% for AR), so it adds a little information even though its errors are larger.
- **What drives the forecasts:** last month's inflation (41% of XGBoost importance) and last month's **food inflation (22%)**, then the 12-month lag and the **base effect**. This is consistent with food prices being the main source of shocks to Indian CPI.
- The AIC most often picks **11 lags** for the AR model, which captures yearly seasonality and base effects.

## Charts
![Walk-forward forecasts](figures/forecasts.png)
![Feature importance](figures/feature_importance.png)

## Discussion and limitations
- **Walk-forward testing, not a random split:** a random train/test split would let models train on future months, which is look-ahead bias. Here each forecast uses only data available before that month.
- **Overfitting:** with about 130 observations, trees are kept shallow (depth 3, minimum leaf size 3). Even so, the ML models don't beat the linear AR benchmark.
- **Base effects:** a sharp price rise in a month last year mechanically lowers this year's y-o-y inflation for the same month. The `base_effect` feature captures this and ranks among the top four drivers.
- **Feature importance is not causality.** It shows what the model relies on, not what causes inflation.
- **Extensions:** forecast 3 and 12 months ahead; add monsoon rainfall deviation, crude oil and the exchange rate; forecast food and core inflation separately.

## Run
```
pip install pandas numpy statsmodels scikit-learn xgboost matplotlib
python forecast_inflation.py          # real data in data/cpi.csv
python forecast_inflation.py --demo   # synthetic data, code check only
```
