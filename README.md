# Forecasting Indian CPI Inflation: Machine Learning vs an Econometric Benchmark

Can machine learning forecast India's headline CPI inflation better than a classic autoregressive model? This project compares Random Forest and XGBoost with an AR(p) benchmark and a naive forecast, using a **walk-forward test**: each month is forecast using only data available before it, as an RBI or bank economist would in real time.

## Data (download once, about 10 minutes)
1. From MOSPI (All-India CPI, *Combined*, monthly index levels), download the **General index**, **Food & beverages** and **Fuel & light**. RBI's DBIE portal has the same series.
2. Save it as `data/cpi.csv` with columns: `date, cpi_general, cpi_food, cpi_fuel` (date = first of the month, e.g. 2014-01-01).
3. Optional: add more columns (e.g. `brent`, `inr_usd`, `repo_rate`). The code lags them and uses them automatically.
4. Use one consistent base-year series. If you combine two base years, splice them using the overlapping months.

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
- Why a walk-forward test and not a random train/test split (look-ahead bias in time series)
- Overfitting with few observations; why limit tree depth
- What base effects are, with an example from recent Indian CPI prints
- Feature importance is not causality
- Extensions: forecast 3 and 12 months ahead; add the monsoon rainfall deviation; forecast food and core inflation separately

## Run
```
pip install pandas numpy statsmodels scikit-learn xgboost matplotlib
python forecast_inflation.py          # real data in data/cpi.csv
python forecast_inflation.py --demo   # synthetic data, code check only
```
