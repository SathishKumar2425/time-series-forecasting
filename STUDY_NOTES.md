# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open `forecast.py` and find the line that answers it.

1. **Why can't you use a random train/test split for a time series?**
   It leaks the future into the past: the model would train on 1958 to predict 1955. The split has to be chronological - train on the earlier part, test on the latest part.

2. **What is a naive forecast and why report it at all?**
   Repeat the last observed value. It is the floor: if a model cannot beat it, the model adds nothing. Every forecasting result should sit next to it.

3. **What is seasonal naive, and why is it so strong here?**
   Repeat the value from the same month one year earlier. Passenger traffic has a stable 12-month cycle, so lag 12 already captures most of the structure - RMSE 50.7 versus 103.0 for naive.

4. **How does the design matrix avoid leaking future information?** (`design_matrix`)
   It is built from dates alone: a trend index and month-of-year dummies. No feature depends on the target's future values, so the same code works for train and forecast.

5. **Why does the log transform help, and what does it change?**
   The series has multiplicative seasonality - the seasonal swing grows with the level. Logs turn that into additive seasonality, which linear regression assumes. It improved RMSE (40.2 vs 49.5) but slightly worsened MAPE, because percentage error weights the small months differently.

6. **When would you prefer MAE or MAPE over RMSE?**
   RMSE punishes large errors, so it suits cases where big misses are disproportionately expensive. MAPE is scale-free and easy to explain to a business, but it explodes when the actual value is near zero and it over-weights small values.

7. **What is one-step versus multi-step forecasting, and why does it matter here?**
   One-step predicts a single period ahead. Multi-step predicts a horizon, and if the model uses its own predictions as inputs (recursive), errors compound. This repo forecasts all 12 months directly from date features, so there is no feedback loop.

8. **What is rolling-origin backtesting and why does it beat a single split?**
   Slide the cutoff through history and evaluate at every origin - here, forecast 1955, then 1956, and so on. It measures stability across regimes instead of one lucky or unlucky window.

9. **What would you try next, and why that order?**
   Seasonal ARIMA or Holt-Winters first, because they model seasonality and trend explicitly and usually beat regression on this series. Then residual diagnostics: if the residuals show structure, the model is missing something.

10. **How do you know your forecast is any good in production?**
    Track realised error against the offline estimate, monitor for level shifts and seasonality drift, and keep a naive baseline running alongside - if the fancy model stops beating it, that is the signal to retrain.
