# Time-Series Forecasting (airline passengers)

Forecasting a monthly series 12 months ahead, and checking the result against the baselines that are easy to skip. A practice project on time-ordered validation, seasonal structure, and honest error reporting.

![Forecast vs actual](forecast.png)

## Overview

- **Series:** monthly airline passengers, 144 months (1949-01 to 1960-12), the classic multiplicative-seasonality dataset
- **Split:** last 12 months held out as the test set, everything before that is training. No shuffling - shuffling a time series leaks the future into the past.
- **Models:** naive, seasonal naive (lag 12), linear regression on trend + month dummies, and the same regression on log(passengers)

## Results (real run, 12-month holdout)

| Model | MAE | RMSE | MAPE % |
|---|---|---|---|
| Naive (repeat last month) | 76.0 | 103.0 | 14.25 |
| Seasonal naive (same month last year) | 47.8 | 50.7 | 9.99 |
| Linear regression (trend + month dummies) | 37.2 | 49.5 | **7.07** |
| Log-linear regression | **35.0** | **40.2** | 7.84 |

Three things worth taking from the table:

1. **The seasonal baseline is the one to beat.** Repeating last year's same month cuts RMSE from 103.0 to 50.7 versus the naive forecast. Any model that cannot beat that has not learned seasonality, and on a series this short a lot of them do not.
2. **Modelling trend and month together beats both baselines** - RMSE 49.5 and 35.0 against 50.7 - but the gain over seasonal naive is modest, which is the realistic outcome on 132 training points.
3. **The ranking depends on the metric.** Log-linear wins on RMSE (40.2 vs 49.5) because it fits the big peak months better, while plain linear regression wins on MAPE (7.07% vs 7.84%) because percentage error is dominated by the small months. Reporting one number would have hidden that.

## Approach

1. Parse the month column to dates, keep a proper `DatetimeIndex`.
2. Build the design matrix from **dates only** - a trend index plus month-of-year dummies - so nothing from the future leaks into the features.
3. Fit on the first 132 months, forecast the final 12 in one step (no recursive feedback, so no compounding error).
4. Score MAE, RMSE and MAPE on the holdout, then plot train, actual and the two most useful forecasts.

## Why log-transform

The seasonal swings grow as the level grows - the December peak is ~60 passengers above trend in the 1950s but ~150 above in 1960. That is multiplicative seasonality. Taking logs turns it into roughly constant additive seasonality, which is what a linear model assumes. It improved RMSE here by about 19% over the untransformed version, though not MAPE - see the note above.

## Run it

```bash
pip install -r requirements.txt
python forecast.py
```

Writes `forecast.png`. Runs in about 2 seconds on CPU.

## Repo structure

```
forecast.py               # baselines, both regressions, metrics, plot
forecast.png              # output of the run above
airline-passengers.csv    # dataset (144 monthly observations)
STUDY_NOTES.md            # interview questions to answer about this code
requirements.txt
```

## Honest limitations

- **One holdout window, 12 points.** A single 12-month split has high variance; proper practice is rolling-origin backtesting across many windows. The numbers here are indicative, not a ranking you should trust to two decimals.
- **No ARIMA, exponential smoothing or gradient boosting.** Seasonal ARIMA or Holt-Winters would very likely beat these models on this dataset - that comparison is the natural next step, deliberately left out to keep the scope small.
- **No uncertainty intervals.** A point forecast with no interval hides how uncertain the later months are.
- **The dataset is small and famous.** It is a teaching series; real forecasting work has missing values, irregular timestamps and structural breaks.
- **No stationarity testing or residual diagnostics.** A real workflow checks whether the residuals look like white noise before trusting the model.

## Dataset

Monthly totals of international airline passengers, 1949-1960 (Box & Jenkins). Public copy used here: [jbrownlee/Datasets](https://github.com/jbrownlee/Datasets/blob/master/airline-passengers.csv).
