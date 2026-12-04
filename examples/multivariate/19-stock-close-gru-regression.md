## Stock Closing-Price Forecasting with GRU as Target Learner

About the method
- This example keeps the same stock-closing-price scenario, but now the target `close` is forecast with `ts_gru()`.

Didactic goal: inspect how a GRU behaves as the target learner inside the target-centered multivariate workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Stock closing-price forecasting with GRU as target learner

# Installing packages (if needed)
# install.packages("tspredit")
```


``` r
library(daltoolbox)
library(daltoolboxdp)
library(tspredit)
```


``` r
data(stocks)

if (!is.null(attr(stocks, "url"))) {
  stocks <- loadfulldata(stocks)
}

ticker_name <- if ("VALE3" %in% names(stocks)) "VALE3" else names(stocks)[1]
ticker <- stocks[[ticker_name]]
ticker <- ticker[, c("date", "open", "high", "low", "close", "volume")]
ticker <- stats::na.omit(ticker)
ticker <- subset(ticker, open > 0 & high > 0 & low > 0 & volume > 0)
cutoff_date <- max(ticker$date) - 365
ticker <- ticker[ticker$date > cutoff_date, ]

mv <- ts_data_mv(
  ticker[, c("open", "high", "low", "close", "volume")],
  y = "close",
  x = c("open", "high", "low", "volume")
)

samp <- ts_sample(mv, test_size = 5)
output <- tail(samp$test$close, 5)
```


``` r
model <- ts_regsw_mv(
  model_y = ts_mv_spec(
    ts_gru(ts_norm_gminmax(), input_size = 4L, epochs = 10),
    variables = c("close", "open", "high", "low")
  ),
  models_x = list(
    open = ts_mv_spec(
      ts_gru(ts_norm_gminmax(), input_size = 3L, epochs = 10),
      variables = c("open", "close", "high")
    ),
    high = ts_mv_spec(
      ts_gru(ts_norm_gminmax(), input_size = 3L, epochs = 10),
      variables = c("high", "close", "open")
    ),
    low = ts_mv_spec(
      ts_gru(ts_norm_gminmax(), input_size = 3L, epochs = 10),
      variables = c("low", "close", "open")
    ),
    volume = ts_mv_spec(
      ts_gru(ts_norm_gminmax(), input_size = 3L, epochs = 10),
      variables = c("volume", "close", "open")
    )
  ),
  window_size = 5
)
```


``` r
set_example_seed()
model <- fit(model, samp$train)
pred_1 <- predict(model, steps_ahead = 1)
pred_1
```

```
## [1] 84.16885
## attr(,"y_name")
## [1] "close"
## attr(,"x_names")
## [1] "open"   "high"   "low"    "volume"
## attr(,"variables")
## [1] "close"  "open"   "high"   "low"    "volume"
## attr(,"steps_ahead")
## [1] 1
## attr(,"prediction_x")
## attr(,"prediction_x")$open
## [1] 83.98223
## 
## attr(,"prediction_x")$high
## [1] 85.03169
## 
## attr(,"prediction_x")$low
## [1] 81.101
## 
## attr(,"prediction_x")$volume
## [1] 24953967
## 
## attr(,"system")
##      close     open     high    low   volume
## 1 84.16885 83.98223 85.03169 81.101 24953967
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
pred_5 <- predict(model, steps_ahead = 5)
pred_5
```

```
## [1] 84.16885 83.28289 82.82988 82.57381 82.42722
## attr(,"y_name")
## [1] "close"
## attr(,"x_names")
## [1] "open"   "high"   "low"    "volume"
## attr(,"variables")
## [1] "close"  "open"   "high"   "low"    "volume"
## attr(,"steps_ahead")
## [1] 5
## attr(,"prediction_x")
## attr(,"prediction_x")$open
## [1] 83.98223 83.54768 83.31325 83.13513 82.99921
## 
## attr(,"prediction_x")$high
## [1] 85.03169 84.80062 84.55863 84.34032 84.20126
## 
## attr(,"prediction_x")$low
## [1] 81.10100 80.86436 80.64351 80.49097 80.38587
## 
## attr(,"prediction_x")$volume
## [1] 24953967 24913906 24924100 24687485 24390158
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 84.16885 83.98223 85.03169 81.10100 24953967
## 2 83.28289 83.54768 84.80062 80.86436 24913906
## 3 82.82988 83.31325 84.55863 80.64351 24924100
## 4 82.57381 83.13513 84.34032 80.49097 24687485
## 5 82.42722 82.99921 84.20126 80.38587 24390158
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
attr(pred_5, "system")
```

```
##      close     open     high      low   volume
## 1 84.16885 83.98223 85.03169 81.10100 24953967
## 2 83.28289 83.54768 84.80062 80.86436 24913906
## 3 82.82988 83.31325 84.55863 80.64351 24924100
## 4 82.57381 83.13513 84.34032 80.49097 24687485
## 5 82.42722 82.99921 84.20126 80.38587 24390158
```


``` r
ev_test <- evaluate(model, output, pred_5)
ev_test$metrics
```

```
##        mse      smape        R2
## 1 21.46349 0.05270218 -9.161391
```


``` r
plot_ts_pred_mv(samp$train, samp$test, pred_5, variable = "close")
```

![plot of chunk unnamed-chunk-9](fig/19-stock-close-gru-regression/unnamed-chunk-9-1.png)

What this example shows
- `ts_gru()` can be reused directly as the target learner inside `ts_regsw_mv()`.
- The same learner family can be reused for the target and for all endogenous auxiliaries when the goal is a cleaner didactic comparison.
