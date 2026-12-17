"""
Forecasting monthly airline passengers - and checking the forecast against
the baselines that are easy to forget.

Practice project. Four approaches on the same 12-month holdout:
  A) naive            - repeat the last observed month
  B) seasonal naive   - repeat the same month one year earlier
  C) linear regression - trend + month dummies
  D) log-linear regression - the same model on log(passengers), the standard
     fix for a series whose seasonal swings grow with its level

The honest lesson: on 144 monthly points, a seasonal baseline is a serious
opponent. A model only earns its place if it beats it.

Run:  python forecast.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = "airline-passengers.csv"
TEST_MONTHS = 12


def load_series():
    df = pd.read_csv(DATA_PATH)
    df.columns = ["month", "passengers"]
    df["month"] = pd.to_datetime(df["month"])
    return df.set_index("month")["passengers"].astype(float)


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
    }


def design_matrix(index, values):
    """Trend + month dummies, built from dates only (no future values)."""
    X = pd.DataFrame({"t": np.arange(len(index))}, index=index)
    months = pd.get_dummies(index.month, prefix="m", drop_first=True).astype(float)
    months.index = index
    return pd.concat([X, months], axis=1)


def fit_regression(train, use_log=False):
    y = np.log(train.values) if use_log else train.values
    X = design_matrix(train.index, train.values)
    model = LinearRegression().fit(X, y)
    return model, use_log


def predict_regression(model, use_log, future_index, start_t):
    X = design_matrix(future_index, None)
    X["t"] = np.arange(start_t, start_t + len(future_index))
    # align month columns with the training matrix
    X = X.reindex(columns=model.feature_names_in_, fill_value=0.0)
    pred = model.predict(X)
    return np.exp(pred) if use_log else pred


def main():
    s = load_series()
    train, test = s.iloc[:-TEST_MONTHS], s.iloc[-TEST_MONTHS:]
    print(f"Series: {len(s)} months ({s.index[0]:%Y-%m} to {s.index[-1]:%Y-%m})")
    print(f"Train {len(train)} months, test {len(test)} months "
          f"({test.index[0]:%Y-%m} to {test.index[-1]:%Y-%m})")

    predictions = {}

    # A) naive: last observed value repeated
    predictions["Naive (last value)"] = np.repeat(train.iloc[-1], len(test))

    # B) seasonal naive: same month one year earlier
    predictions["Seasonal naive (lag 12)"] = s.shift(12).iloc[-TEST_MONTHS:].values

    # C) linear regression: trend + month dummies
    m, lg = fit_regression(train, use_log=False)
    predictions["Linear regression (trend + month)"] = predict_regression(
        m, lg, test.index, start_t=len(train))

    # D) log-linear: same model on log(passengers)
    m_log, lg_log = fit_regression(train, use_log=True)
    predictions["Log-linear regression"] = predict_regression(
        m_log, lg_log, test.index, start_t=len(train))

    print(f"\n{'Model':34s} {'MAE':>8s} {'RMSE':>8s} {'MAPE %':>8s}")
    scores = {}
    for name, pred in predictions.items():
        scores[name] = metrics(test.values, pred)
        print(f"{name:34s} {scores[name]['MAE']:8.1f} {scores[name]['RMSE']:8.1f} "
              f"{scores[name]['MAPE']:8.2f}")

    best = min(scores, key=lambda k: scores[k]["RMSE"])
    print(f"\nBest by RMSE: {best}")

    # --- plot ---
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(train.index, train.values, color="0.35", label="train")
    ax.plot(test.index, test.values, color="black", lw=2, label="actual")
    ax.plot(test.index, predictions["Seasonal naive (lag 12)"], "o--",
            label="seasonal naive", markersize=4)
    ax.plot(test.index, predictions[best], "s-", label=f"best: {best}", markersize=4)
    ax.set_title("Monthly airline passengers: 12-month holdout forecast")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers (thousands)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("forecast.png", dpi=140)
    print("Saved forecast.png")


if __name__ == "__main__":
    main()
