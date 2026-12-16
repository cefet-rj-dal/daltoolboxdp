## Stock Closing-Price Forecasting with N-BEATS as Target Learner

About the method
- This example keeps the same stock-closing-price scenario, but now the target `close` is forecast with `ts_nbeats()`.

Didactic goal: inspect how N-BEATS behaves as the target learner inside the target-centered multivariate workflow.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/main/examples/seed.R"))
# Stock closing-price forecasting with N-BEATS as target learner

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
    ts_nbeats(ts_norm_gminmax(), input_size = 4L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
    variables = c("close", "open", "high", "low")
  ),
  models_x = list(
    open = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
      variables = c("open", "close", "high")
    ),
    high = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
      variables = c("high", "close", "open")
    ),
    low = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
      variables = c("low", "close", "open")
    ),
    volume = ts_mv_spec(
      ts_nbeats(ts_norm_gminmax(), input_size = 3L, num_blocks = 2L, num_layers = 2L, hidden_size = 16L, epochs = 10),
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
## [1] 85.81107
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
## [1] 86.68525
## 
## attr(,"prediction_x")$high
## [1] 88.97515
## 
## attr(,"prediction_x")$low
## [1] 86.20569
## 
## attr(,"prediction_x")$volume
## [1] 30227500
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 85.81107 86.68525 88.97515 86.20569 30227500
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
pred_5 <- predict(model, steps_ahead = 5)
pred_5
```

```
## [1] 85.81107 86.13347 86.49591 86.45980 86.57726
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
## [1] 86.68525 87.28303 87.46589 87.48670 87.62656
## 
## attr(,"prediction_x")$high
## [1] 88.97515 89.50441 89.27411 89.16990 89.49844
## 
## attr(,"prediction_x")$low
## [1] 86.20569 86.48410 86.76314 86.79587 86.97254
## 
## attr(,"prediction_x")$volume
## [1] 30227500 31704323 35073195 32827425 31243487
## 
## attr(,"system")
##      close     open     high      low   volume
## 1 85.81107 86.68525 88.97515 86.20569 30227500
## 2 86.13347 87.28303 89.50441 86.48410 31704323
## 3 86.49591 87.46589 89.27411 86.76314 35073195
## 4 86.45980 87.48670 89.16990 86.79587 32827425
## 5 86.57726 87.62656 89.49844 86.97254 31243487
## attr(,"class")
## [1] "ts_mv_prediction" "numeric"
```


``` r
attr(pred_5, "system")
```

```
##      close     open     high      low   volume
## 1 85.81107 86.68525 88.97515 86.20569 30227500
## 2 86.13347 87.28303 89.50441 86.48410 31704323
## 3 86.49591 87.46589 89.27411 86.76314 35073195
## 4 86.45980 87.48670 89.16990 86.79587 32827425
## 5 86.57726 87.62656 89.49844 86.97254 31243487
```


``` r
ev_test <- evaluate(model, output, pred_5)
ev_test$metrics
```

```
##        mse      smape        R2
## 1 4.440054 0.01850565 -1.102041
```


``` r
plot_ts_pred_mv(samp$train, samp$test, pred_5, variable = "close")
```

![plot of chunk unnamed-chunk-9](fig/21-stock-close-nbeats-regression/unnamed-chunk-9-1.png)

What this example shows
- `ts_nbeats()` can be reused directly as the target learner inside `ts_regsw_mv()`.
- The same learner family can be reused for the target and for all endogenous auxiliaries when the goal is a cleaner didactic comparison.
