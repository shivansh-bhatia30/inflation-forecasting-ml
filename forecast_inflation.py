"""
Forecasting Indian CPI Inflation with Machine Learning vs an AR Benchmark
-------------------------------------------------------------------------
Target  : year-on-year headline CPI inflation, 1 month ahead
Features: past inflation (lags 1-12), food and fuel inflation lags, month-on-month momentum,
          calendar month. Optional: any extra column in the CSV (e.g. brent, inr_usd, repo_rate)
          is lagged and used automatically.
Models  : AR(p) benchmark (OLS, p chosen by AIC) | Random Forest | XGBoost
Testing : walk-forward ("expanding window"): for each of the last 36 months, train only on data
          available before that month, forecast it, then move forward one month.
          This mimics real-time forecasting and avoids look-ahead bias.

Data: data/cpi.csv with columns  date, cpi_general, cpi_food, cpi_fuel  (+ optional extras)
      Monthly index levels from MOSPI (All-India CPI Combined). See README for download steps.
Run : python forecast_inflation.py          (real data)
      python forecast_inflation.py --demo   (synthetic data, ONLY to check the code runs)
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
TEST_MONTHS = 36
DEMO = "--demo" in sys.argv

# ---------------------------------------------------------------- 1. Load data
if DEMO:
    print("DEMO MODE: synthetic CPI. Do NOT report these numbers.")
    rng = np.random.default_rng(1)
    dates = pd.date_range("2012-01-01", "2025-12-01", freq="MS")
    n = len(dates)
    season = np.tile([0.2, -0.3, -0.4, 0.1, 0.5, 1.2, 1.8, 0.6, 0.2, 0.4, -0.5, -1.0], n // 12 + 1)[:n]
    food_mom = 0.45 + 0.6 * season + rng.normal(0, 0.9, n)
    fuel_mom = 0.40 + rng.normal(0, 0.7, n)
    core_mom = 0.38 + rng.normal(0, 0.2, n)
    df = pd.DataFrame({"date": dates,
                       "cpi_food": 100 * np.exp(np.cumsum(food_mom) / 100),
                       "cpi_fuel": 100 * np.exp(np.cumsum(fuel_mom) / 100)})
    df["cpi_general"] = 100 * np.exp(np.cumsum(0.46 * food_mom + 0.07 * fuel_mom + 0.47 * core_mom) / 100)
else:
    df = pd.read_csv(os.path.join(HERE, "data", "cpi.csv"), parse_dates=["date"])
df = df.sort_values("date").set_index("date")
extras = [c for c in df.columns if c not in ("cpi_general", "cpi_food", "cpi_fuel")]

# ---------------------------------------------------------------- 2. Build features
d = pd.DataFrame(index=df.index)
d["infl"] = 100 * (df["cpi_general"] / df["cpi_general"].shift(12) - 1)      # target: y-o-y %
d["food_infl"] = 100 * (df["cpi_food"] / df["cpi_food"].shift(12) - 1)
d["fuel_infl"] = 100 * (df["cpi_fuel"] / df["cpi_fuel"].shift(12) - 1)
d["mom"] = 100 * (df["cpi_general"] / df["cpi_general"].shift(1) - 1)       # momentum

X = pd.DataFrame(index=d.index)
for k in range(1, 13):
    X[f"infl_lag{k}"] = d["infl"].shift(k)
for k in (1, 2, 3):
    X[f"food_lag{k}"] = d["food_infl"].shift(k)
    X[f"fuel_lag{k}"] = d["fuel_infl"].shift(k)
    X[f"mom_lag{k}"] = d["mom"].shift(k)
# base effect: last year's month-on-month change for the month we are forecasting.
# If prices jumped in this month last year, y-o-y inflation mechanically falls now.
X["base_effect"] = d["mom"].shift(12)
for c in extras:
    X[f"{c}_chg_lag1"] = 100 * df[c].pct_change(12).shift(1)
X["month"] = d.index.month
data = pd.concat([d["infl"], X], axis=1).dropna()
y, X = data["infl"], data.drop(columns="infl")
print(f"{len(data)} usable months ({data.index[0]:%b %Y} - {data.index[-1]:%b %Y}), {X.shape[1]} features")


# ---------------------------------------------------------------- 3. Models
def ar_forecast(y_train, max_p=12):
    """AR(p) by OLS on own lags, p chosen by AIC: the classic econometric benchmark."""
    best = None
    for p in range(1, max_p + 1):
        lags = pd.concat({f"l{k}": y_train.shift(k) for k in range(1, p + 1)}, axis=1)
        dd = pd.concat([y_train, lags], axis=1).dropna()
        fit = sm.OLS(dd.iloc[:, 0], sm.add_constant(dd.iloc[:, 1:])).fit()
        if best is None or fit.aic < best[0]:
            best = (fit.aic, p, fit)
    _, p, fit = best
    x_next = np.r_[1.0, y_train.iloc[::-1].values[:p]]
    return float(fit.params.values @ x_next), p


preds = []
test_idx = y.index[-TEST_MONTHS:]
for t in test_idx:
    train_mask = y.index < t
    Xtr, ytr, Xte = X[train_mask], y[train_mask], X.loc[[t]]
    ar_pred, p = ar_forecast(ytr)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0).fit(Xtr, ytr)
    xgb = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, random_state=0).fit(Xtr, ytr)
    preds.append({"date": t, "actual": y[t], "AR": ar_pred, "Random Forest": rf.predict(Xte)[0],
                  "XGBoost": xgb.predict(Xte)[0], "naive (last month)": X.loc[t, "infl_lag1"], "ar_p": p})
P = pd.DataFrame(preds).set_index("date")
P.round(3).to_csv(os.path.join(OUT, "walk_forward_predictions.csv"))

# ---------------------------------------------------------------- 4. Evaluation
rows = []
for m in ["naive (last month)", "AR", "Random Forest", "XGBoost"]:
    err = P[m] - P["actual"]
    direction = np.mean(np.sign(P[m] - P["naive (last month)"]) == np.sign(P["actual"] - P["naive (last month)"]))
    rows.append({"model": m, "RMSE (pp)": round(np.sqrt(np.mean(err ** 2)), 3),
                 "MAE (pp)": round(np.mean(np.abs(err)), 3),
                 "direction correct %": round(100 * direction, 1) if m != "naive (last month)" else None})
res = pd.DataFrame(rows)
ar_rmse = res.loc[res.model == "AR", "RMSE (pp)"].item()
res["RMSE vs AR"] = (100 * (res["RMSE (pp)"] / ar_rmse - 1)).round(1).astype(str) + "%"
print(f"\nWalk-forward evaluation, last {TEST_MONTHS} months (1-month-ahead y-o-y CPI inflation):")
print(res.to_string(index=False))
print(f"AR lag order chosen by AIC (most common): {P['ar_p'].mode()[0]}")
res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)

# feature importance from a final XGBoost fit on all data
final = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, random_state=0).fit(X, y)
imp = pd.Series(final.feature_importances_, index=X.columns).sort_values(ascending=False)
print(f"\nTop 8 features (XGBoost importance):\n{imp.head(8).round(3).to_string()}")
imp.to_csv(os.path.join(OUT, "feature_importance.csv"), header=["importance"])

with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump({"demo_data": DEMO, "test_months": TEST_MONTHS,
               "test_period": f"{test_idx[0]:%b %Y} - {test_idx[-1]:%b %Y}",
               "results": res.to_dict(orient="records"), "top_features": imp.head(8).round(3).to_dict()},
              f, indent=2)

# ---------------------------------------------------------------- 5. Figures
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(P.index, P["actual"], "k-", lw=2, label="Actual")
for m, c in [("AR", "#dd6b20"), ("Random Forest", "#2f855a"), ("XGBoost", "#2b6cb0")]:
    ax.plot(P.index, P[m], "--", color=c, label=m)
ax.set(title="1-month-ahead CPI inflation forecasts (walk-forward)" + (" [DEMO DATA]" if DEMO else ""),
       ylabel="y-o-y inflation, %")
ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG, "forecasts.png"), dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
imp.head(12).sort_values().plot.barh(ax=ax, color="#2b6cb0")
ax.set(title="What drives the forecast? (XGBoost feature importance)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "feature_importance.png"), dpi=130); plt.close()
print("\nSaved results/ and figures/")
